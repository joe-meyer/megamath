# Mersenne engine: the inverse 3-point DFT and carry pass 1 in one pass (2026-12-19)

A squaring of a transform of three rows (`3 * 2^k` words) ended with `Stage::Dft3` (the inverse 3-point
DFT across the rows, in place on both fields) and `Stage::Carry1` (unweight, CRT, carry pass 1, one
invocation a chunk of 16 words). Now it ends with `Stage::Dft3Carry` where the rows have 256 words or
more.

## What it does

A workgroup (256 invocations) takes 256 words of each of the three rows at the same place: every
invocation reads one word of each row in both fields (coalesced), computes the three outputs of the
inverse DFT (the weights depend on the word's place in its row, which is why this cannot go inside the
inverse head passes: see `2026-12-19-mersenne-three-row-dft.md`), and writes them to workgroup memory,
3 * 256 words of each field, 9.6 KiB (under the 16 KiB WebGPU default, so no device limit is needed).
Then 48 of the invocations each run carry pass 1 of one chunk of 16 words from there, with the code
`Carry1` has. A chunk sits in 17 slots (one spare) so that invocations a chunk apart fall in different
banks. The DFT's result never goes back to memory.

The unfused pair is kept for rows under 256 words (`Stage::Dft3`, `Stage::Carry1`); the shaders of
both are the same code as before, `Stage::Carry1`'s body now comes from one function.

## Speed

RTX 4070 Laptop GPU (NVIDIA 620.73.04, Vulkan). `sqbench`, a throwaway example (not committed):
`with_ibdwt_async`, `2^25 / n` squarings a submission, 240 squarings a run, median of 7 runs, a binary
of the previous change (#97) and one of this alternating, 4 rounds, median of the 4, us a squaring:

| p | power of two (before / after) | three rows before | three rows after | |
|---|---|---|---|---|
| 10M | 278.4 / 277.0 | 238.7 | 230.8 | -3.3% |
| 14M | 277.4 / 276.9 | 246.7 | 233.0 | -5.6% |
| 20M | 537.1 / 537.8 | 459.7 | 437.5 | -4.8% |
| 28M | 538.2 / 539.2 | 474.2 | 447.6 | -5.6% |
| 40M | 1,182.8 / 1,186.5 | 982.1 | 939.2 | -4.4% |
| 55M | 1,201.2 / 1,194.5 | 1,024.3 | 961.0 | -6.2% |
| 75M | 2,750.4 / 2,755.4 | 2,701.6 | 2,475.6 | -8.4% |
| 97M | 2,745.8 / 2,754.0 | 2,703.0 | 2,458.3 | -9.1% |
| 150M | 6,218.6 / 6,259.0 | 6,066.0 | 5,303.5 | -12.6% |
| 290M | 12,943.9 / 13,078.9 | 12,755.1 | 11,289.2 | -11.5% |

The power-of-two engine does not change (-0.6% to +1.0%). Three rows now against the power of two, same
binary: 10M -16.7%, 14M -15.9%, 20M -18.7%, 28M -17.0%, 40M -20.8%, 55M -19.5%, 75M -10.2%, 97M -10.7%,
150M -15.3%, 290M -13.7%.

With wide (64-bit) words in 3 * 2^20 words and more, which the previous change left to the power of two
(`Ibdwt::fastest` had `WIDE_THREE_ROW_MAX_LOG2N`), three rows now win too (the new binary, median of 3
invocations, power of two / three rows): 108M 2,772.9 / 2,714.3 (-2.1%), 200M 6,100.4 / 5,702.6 (-6.5%),
420M 12,932.1 / 11,919.6 (-7.8%). At 5M and 7M, under the threshold, three rows are 3.8% and 2.1% faster.

A note on measuring: the per-stage timestamps (`stage_times_async`) say the fused pass takes about half
of `Dft3` plus `Carry1` (at 150M 520 us against 1,205 us), but the whole squaring only gained 11 to 13%
there (about 750 us): sums of stage times are not the squaring time. The numbers above are squaring
times.

## Checks

- Every three-row engine test goes through the fused pass wherever the rows are 256 words or more (they
  compare words with the CPU twin, in both forms), and through the pair below that.
- `the_word_stages_match_the_cpu_twin_at_three_rows` also runs `Dft3Carry` on the same field values as
  `Dft3` then `Carry1` and requires identical words and flag, for both word widths and both forms.
- `the_dft3_carry_tile_fits_the_default_workgroup_memory` and the naga validation of every stage, both
  forms, every word width, three rows.

## Not done

- Other GPUs. Workgroup memory use and the 48 busy invocations of 256 in the carry half are the shape
  tuned here.
- The forward side: `Stage::Load` is a pass of its own at three rows (the DFT's weights do not commute
  with the first forward pass either). A layout that stores the point of row `i` and column `r` in row
  `(R i + r) mod 3` would make the weights the same for every column and let both DFTs go into the
  first and last passes; not tried.
