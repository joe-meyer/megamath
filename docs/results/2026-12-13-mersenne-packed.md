# Mersenne engine: two words a point (2026-12-13)

The weighted words of the Mersenne engine are real (they lie in GF(M31) and GF(M61), not in the
extensions), but each word filled a whole GF(M^2) point with a zero imaginary part. Now point `k`
holds words `2k` and `2k + 1` as its real and imaginary parts. A squaring of `n` words is then a
transform of `m = n / 2` points: half the points, half the bytes in every pass, one stage fewer
each way.

## How

- **Mirror pairs.** Every root of unity the transform uses has power-of-two order dividing `M + 1`,
  so its conjugate is its inverse, just as over the complex numbers. So `conj(Z_(m - j))` is the
  transform of the conjugated points at frequency `j`. The transforms of the even and the odd words
  can be recovered from `Z_j` and `Z_(m - j)`: with `e = Z_j + conj(Z_(m - j))` and `d = Z_j -
  conj(Z_(m - j))`, the packed transform of the square is `4 W_j = s + t` and `4 W_(m - j) = conj(s -
  t)`, for `s = e^2 - w^j d^2` and `t = 2 e d`. A product uses `s = e_x e_y - w^j d_x d_y` and `t =
  e_x d_y + d_x e_y`. The factor 4 and the inverse transform's `m` are undone with the weights, as
  one rotation by `log2 n + 1` bits (`arith::mersenne::{pair_square, pair_mul}`, WGSL `pairsq`,
  `pairmul`).
- **Mirror blocks in the tail.** After the forward stages, tail block `g` holds the frequencies
  `j = bitrev(g) (mod nb)`. Their mirrors lie in one other block, and element `e` pairs with
  element `2^b - 1 - e`. Blocks 0 and `nb / 2` pair with themselves. So each tail workgroup loads a
  block and its mirror block, `2^9` points each, which fill the same 16 KiB tile together. Up to
  `m = 2^10` the whole transform is one block. The head passes now stop at half-size `2^9` instead
  of `2^10`, which costs no dispatch: the count is still `2 ceil((log2 m - b) / 7) + 4`, 6 up to
  `n = 2^17` words and 8 up to `2^24`.
- **Layout.** Element `j` of each field vector is weighted word `j`, both after the load and after
  the inverse transform. So the load and the first carry pass index the vectors directly. The field
  vectors, the twiddle tables and the check's second operand are half their old size. The largest
  transform is now `2^24` words (`2^23` points, the same 128 MiB GF(M61^2) binding), so `p` goes up
  to about 5.2e8.

The coefficients are those of the same length-`n` convolution, so the word-size bound
(`max_bits`) does not change.

## Correctness

The old full-length transform stays in the CPU twin as `Ibdwt::square_unpacked` and `mul_unpacked`,
the reference the unpacked engine matched word for word.

- **CPU:** the packed twin matches it word for word at 13 lengths (4 to 2^13 words), for random
  values and for the extreme words (every word at the bottom or top of its range). It still matches
  `num-bigint` at every allowed length.
- **GPU** (`the_packed_engine_matches_the_unpacked_transform_word_for_word`): the packed engine
  matches the reference word for word, natively and in the emulated form. It covers squarings and
  products of random and extreme words at M64 and M89 (2 points), M1279, M4423, M44497 (one tile),
  M86243 (the first mirror blocks), M216091, M756839, M2976221 and M6000001 (2^17 points, two head
  passes). `large_lengths_match_the_cpu_twin` matches the reference at 2^18, 2^20, 2^23 and 2^24
  words.
- Both of those passed on the RTX 4070 Laptop and on the RX 6700 XT.
- **Full suite** on the RTX 4070 Laptop: 445 passed, 0 failed, 7 ignored, no skips.
- **Browser** (Chromium 156, Windows, WebGPU on the RX 6700 XT, emulated form): `engines.html?big=1`
  passed all 26 runs, including the checked probable-prime test up to M44497. `rust.html` passed.

## Measurements

`dispatch_probe`, `real` row, per squaring, from the `main` build (74260e8) and this change, two
rounds alternating, each the median of 5 timings of 5,000 squarings:

| | M216091 (2^13 words) | M756839 (2^15) | M2976221 (2^17) |
|---|---|---|---|
| RTX 4070 Laptop, before | 57.3, 57.7 µs | 73.8, 78.7 µs | 251.6, 251.3 µs |
| RTX 4070 Laptop, after | 57.7, 57.9 µs | 64.3, 68.8 µs | 148.5, 153.9 µs |
| RX 6700 XT, before | 77.0, 77.9 µs | 103.0, 104.1 µs | 357.4, 355.0 µs |
| RX 6700 XT, after | 74.0, 73.8 µs | 83.6, 82.7 µs | 202.1, 202.2 µs |

- RTX 4070 Laptop: NVIDIA 615.71.09, Ubuntu 26.04, Vulkan.
- RX 6700 XT: driver 32.0.21045.16010, Windows 11, Vulkan.

The gain grows with the length: at 2^13 words the squaring is mostly launches and barriers, while
at 2^17 it is mostly memory traffic, which packing halves.

Whole checked probable-prime tests on the RTX 4070 Laptop, `cargo run --release -p megamath
--example mersenne_prp -- P --engine` (`--emulated` for the emulated form). The native "before"
runs are the merged #75 code (2026-12-13); the emulated one is #75's first commit (2026-12-12),
which differs from it only outside the squaring loop:

| | before | after |
|---|---|---|
| M756839, native | 57.5, 57.7 s (76 µs a squaring) | 50.8, 51.2 s (67 to 68 µs a squaring) |
| M756839, emulated | 74.2, 73.8 s | 69.9 s |
| M1257787, native | 165.6, 165.3 s (131 µs a squaring) | 105.4, 105.8 s (84 µs a squaring) |

For reference, PRPLL (gpuowl at 4d0e759, untuned) on the same GPU ran M1257787 at 70 µs an
iteration with the same pair of fields (its `M31+M61` FFT at 256K) and at 44 µs with GF(M61^2)
alone. Those are single runs, PRPLL's own per-iteration figures.
