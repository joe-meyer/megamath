# Mersenne engine: lengths of 3 * 2^k words on the CPU twin (2026-12-18)

The CPU twin of the Mersenne engine (`arith::mersenne::Ibdwt`) now runs lengths of `3 * 2^k`
words as well as `2^k`. The GPU kernels do not: this is the reference they will be checked against,
and the proof of how many bits a word such a length takes. Nothing the engine runs changes.

## Why

A transform's length is a power of two, so an exponent just past a limit pays for a transform twice
as long as it needs. A length of `3 * 2^k` words takes 0.75 of what `2^(k+2)` words take, so it fills
in between:

| Words | Largest `p` | Next power of two it replaces |
|---|---|---|
| 3 * 2^18 | 28,311,552 | 2^20 words, from 18.9M |
| 3 * 2^19 | 55,836,672 | 2^21 words, from 37.2M |
| 3 * 2^20 | 110,100,480 | 2^22 words, from 73.4M |
| 3 * 2^21 | 217,055,232 | 2^23 words, from 144.7M |

Nothing changes from 110.1M to 144.7M, where 2^22 words are still the shortest. The ladder from
3 * 2^2 up to 3 * 2^22 words (the most one 128 MiB binding holds) is `max_exponent_with`.

## What changed

- `Ibdwt::with_rows(p, rows, log2n)` makes a transform of `rows * 2^log2n` words, `rows` 1 or 3;
  `Ibdwt::shortest(p)` takes the shorter of the two shapes. `Ibdwt::new` and `with_log2n` are as they
  were (power of two only: the GPU engine uses `new`).
- The 3 * 2^k transform is Good-Thomas. The packed transform has `m = 3 * 2^(k-1)` points; the
  points `r`, `r + R`, `r + 2 R` (`R = 2^(k-1)`) go through a 3-point DFT with the cube root of unity
  `c` of GF(M) (`Mersenne::cube_root_of_unity`), then each of the three rows through the same
  power-of-two transform as before, with the same tables.
  - `c` is in GF(M), not on the norm-1 circle (whose order is the power of two `M + 1 = 2^q`), so the
    mirror pairing cannot treat the 3-axis as it treats the power-of-two one. It does not need to: the
    conjugation `x -> x^M` sends frequency `j` to `M j mod m`, and `M` is 1 mod 3 and -1 mod `2^(k-1)`
    in both fields, so it keeps `j mod 3` and negates `j mod 2^(k-1)`. The pairing is the existing one,
    inside each of the three rows, with the twiddle `c^(j mod 3)` times the row's table entry.
  - The three points of a column have `t mod 3 = (R i + r) mod 3`, a permutation of the three that `r mod 3`
    picks, so no twiddle sits between the DFT and the rows' transforms.
  - The scale is `3 * 2^(k-1)` from the inverse transforms and 4 from the pairing: a rotation for the
    power of two, and one real multiply by `3^-1` a word for the 3.
- `max_exponent_with(3, k) = (90 - k) 3 2^(k-1)`. The proof of `max_exponent` carries over: a
  coefficient is a sum of at most `n` terms of at most `2^E`, `E = ceil(2p / n) - 1`, and the CRT
  resolves `|c| <= (2^30 - 1) M61`. For `n = 2^k` that holds up to `k + E = 90`; for `n = 3 * 2^k` up to `E = 89 - k`
  (`3 * 2^89` is under the range, `3 * 2^90` over it), so a three-row length gets half a bit a word more
  than the power of two beside it.

## Checks

All on the CPU, with `num-bigint` as the reference (`megamath/tests/mersenne_cpu.rs`):

- Squarings and products of random values, against exact arithmetic, at every three-row length from
  `3 * 2^2` to `3 * 2^12` words that fits each of `p` = 127, 521, 1279, 4423, 9689 and 86243 (12 lengths,
  4 squarings and 4 products each).
- Products of every word at the bottom or the top of its range, in both operands, at each length's
  largest exponent, `log2n` 2 to 12 (even and odd, which change the permutation): the largest
  coefficients the bound allows, up to `3 * 2^89`.
- `prp3` through a three-row transform: M607, M1279, M2203, M2281, M3217, M4253, M4423 and M9689 give 9; M1009, M2003, M4001 and
  M9691 (composite) give `3^(2^p) mod 2^p - 1`.
- The bound derived again from its definition: for each length the largest exponent fits and one more does not.
- `Ibdwt::shortest` picks the power of two where it is shorter, and a power-of-two transform has
  one row and the same `n`, `points` and `log2_points` as before.
- The words round-trip (`to_words`, `value`), `start` and `s` against exact integer arithmetic.

The engine is unchanged, and its tests agree: on an RTX 4070 Laptop GPU (NVIDIA 620.73.04, Vulkan, Linux) the whole
workspace suite passed, 473 tests with 0 failed and 7 ignored, and the ignored large-length and `M756839`
engine tests passed separately. The library tests (89) passed on a Windows desktop, CPU only.

A throwaway spike, not in the repository, checked the same maths first at `n = 48 ... 3072` words with
all three exponents `p = (89 - k) n/2`, `(90 - k) n/2` and `(91 - k) n/2`: the first two are right for
random and for all-minimum and all-maximum words, and the third gives wrong words for some lengths.

## Not done

- The GPU kernels run power-of-two lengths only. A throwaway probe, not in the repository, timed a
  `DifLoad24` patched to read three rows and run the 3-point DFT across three tiles of 512 points
  (an RTX 4070 Laptop GPU, NVIDIA 620.73.04, Vulkan, GPU timestamps; values arbitrary): 181, 378 and 803 us over
  3 * 2^18, 3 * 2^19 and 3 * 2^20 points, 0 to 4% more than the same pass without the DFT, and 0.74x and
  0.59x of the power-of-two pass the same exponent needs today (245 us over 2^20 points; 641 us over 2^21). The last pass, the middle passes
  and a whole squaring were not measured.
- The word boundaries `ceil(j p / n)` need a division by `3 * 2^k` on the GPU.
- Other vendors: nothing here depends on one.
