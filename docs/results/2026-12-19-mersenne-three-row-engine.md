# Mersenne engine: a squaring at 3 * 2^k words, unfused (2026-12-19)

The engine now runs transforms of `3 * 2^k` words (`Ibdwt::with_rows(p, 3, k)`) end to end on the
GPU: `MersenneEngine::with_ibdwt_async` takes the transform. `new_async`, `prp3_async` and the checked
run still build `Ibdwt::new(p)` (a power of two), so nothing existing changes; this adds the
capability and measures what it is worth before the 3-point DFT is folded into the first and last
passes.

## What changed

- `Stage::Dft3`: the 3-point DFT across the three rows, in place on both fields, one invocation a
  column (`Ibdwt::dft3`'s twin). The inverse one includes the `1/3` of the scale (weights `c^e / 3`),
  so the words need no further multiply. The cube roots and weights are constants of the source
  (`Mersenne::cube_root_of_unity`).
- The head passes need nothing but more workgroups: a tile's base is `hi = (g >> cols) << (lo + m)`, and
  the rows are contiguous multiples of a block, so the tiles of row `r` are the tiles `r T ..
  (r + 1) T` of the same pass and the twiddles (which depend on the position inside the block only)
  are the power-of-two transform's.
- The tail treats the workgroup index as `row * per_row + g`: the blocks are at `row * nb + block`, and
  the pointwise twiddle of the pair step is multiplied by the real constant `c^row` (`rscale`), as
  `Ibdwt::pointwise_rows` does.
- A squaring of three rows is `Load`, `Dft3`, the `Dif` passes, `Tail`, the `Dit` passes, `Dft3`
  (inverse), `Carry1`, `Carry2`: each its own dispatch. `DifLoad` and `DitCarry` (the folded first and
  last passes) are not used.

## Checks

On an RTX 4070 Laptop GPU (NVIDIA 620.73.04, Vulkan) and a Radeon RX 6700 XT (32.0.21045.16010,
Windows 11, Vulkan), both `Int64Mode` forms, word for word against the CPU twin (`Ibdwt::square`
and `Ibdwt::mul`):

- `three_row_transforms_match_the_cpu_twin`: `(p, log2n)` = (127, 2) to (4,000,037, 16), covering the
  tail alone (rows of up to 2^10 points) and one and two head passes; three squarings and three
  products (random operands, all words at the bottom, at the top) each. Below `p` = 200,000 also
  against `num-bigint`.
- `three_row_transforms_match_the_cpu_twin_at_millions_of_words` (ignored; minutes of CPU on the
  reference): (13,466,917, 19), (55,836,672, 19) and (110,100,480, 20), three head passes and wide
  words. It passed on the RTX 4070 Laptop.
- `three_row_prp3_gives_the_known_answers_on_the_gpu`: M607, M1279, M2203, M2281, M3217, M4253, M4423
  and M9689 give 9, and the composites 2^1009 - 1 and 2^9691 - 1 the CPU value, in both forms.

The whole workspace suite passed on the RTX 4070 Laptop (476 passed, 0 failed, 8 ignored), and the four
ignored engine tests (the three older ones and the three-row one at millions of words) passed
separately. On the RX 6700 XT the engine suite passed (26 passed, 0 failed, 4 ignored).

## Speed, before the DFT is folded in

`rows_bench` (a throwaway example, not committed): `MersenneEngine::with_ibdwt_async`, 200 squarings a
run, median of 5 runs, three invocations, RTX 4070 Laptop. The power-of-two engine is the one on `main`
plus #89 to #92 (fused first and last pass); the three-row one runs every pass on its own. Median of
the three, us a squaring:

| p | power of two | three rows | |
|---|---|---|---|
| 12,000,000 | 2^19 words, 318.8 | 3 * 2^17 words, 258.4 | -18.9% |
| 25,000,000 | 2^20 words, 591.8 | 3 * 2^18 words, 508.1 | -14.1% |
| 50,000,000 | 2^21 words, 1,239.4 | 3 * 2^19 words, 1,074.2 | -13.3% |
| 100,000,000 | 2^22 words, 3,027.9 | 3 * 2^20 words, 3,451.1 | +14.0% |
| 140,000,023 | 2^22 words, 3,109.8 | 3 * 2^21 words, 6,657.9 | the three-row transform is longer here |

The three-row transform is already faster than the folded power of two from 12M to 50M with two extra
DFT dispatches and no folded passes. At 100M it is slower, and that is where its words are
`100,000,000 / 3,145,728 = 31.8` bits, so wide (64-bit) words, against 23.8 bits in 2^22 narrow words:
the carry passes and the words' traffic are heavier. Folding the DFT into the first and last passes
(next) is expected to help both, and a wide-word first pass may want its own look. Not measured: the
per-stage split of the three-row squaring.

## Not done

- The DFT is not folded into `DifLoad` / `DitCarry` yet, and the engine still builds `Ibdwt::new`:
  `Ibdwt::shortest` is not what `new_async` or `prp3_async` pick, because at 100M it would be slower
  today.
- The checked PRP loop (`prp3_checked_async`, `verify_async`) has no three-row test: it builds
  `Ibdwt::new`.
