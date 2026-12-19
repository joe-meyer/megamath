# Mersenne engine: the 3-point DFT a word at a time (2026-12-19)

#95 ran transforms of `3 * 2^k` words with the 3-point DFT across the rows as two stages of its own,
each a read and a write of both fields' points. This does the forward one inside `Stage::Load` and
the inverse one a word at a time, with the product by the cube root of unity `c` only where it is
needed.

## What changed

- **`Stage::Load`** at three rows is one invocation a column word. It reads the word of each of the
  three rows, weighs it, and writes the three outputs of the forward DFT: the forward DFT is no
  stage of its own any more. (One row is the plain one-word-an-invocation load, behind the source
  constant `ROWS`.)
- **`Stage::Dft3`** is the inverse DFT only, and a word of a row an invocation instead of a point
  (re and im never mix: the weights are real constants).
- **Fewer products.** `c^2 = -1 - c`, and `R` is a unit mod 3, so the three rows' words at a column are
  the three roots `t = 0, 1, 2` in some order. Each output row is then `x[a] - x[b] + c (x[d] - x[b])`
  (or the plain sum): at most one product by `c` per output word, not three, and none for the forward
  row 0. The inverse's `c / 3` and `1 / 3` are the constants of `bw`.

Why not fold more? I tried, and measured, two things that look better and are not:

- **The inverse DFT in `Stage::Carry1`** (each invocation reading the three rows' words of its
  chunk): at 50,000,000 (3 * 2^19 words) the stage went from 154 to 261 us, more than the 47 us pass
  it saves; at 100,000,000 from 415 to 917 us against a 259 us pass. Each invocation reads three
  strided streams.
- **The inverse DFT in the first inverse pass's tile load** (the last in time, as `DitCarry` is): it
  is wrong, not slow. The DFT's weights depend on the point's place `r` in its row (`t = (R i + r) mod
  3`, the Good-Thomas twist), so it does not commute with the passes along the row: it has to come after
  the last of them, and before the carries. The one row's `DifLoad` and `DitCarry` stay out of three
  rows for that reason, not for lack of work. A layout in which the DFT's weights do not depend on
  `r` (rows by the point's index mod 3) would let it commute, but it also moves the points `Carry1`
  reads, three rows for a chunk, and changes the pointwise step's tables; not done.

## Checks

- The per-word `Load` and `Dft3` are tested apart (`the_word_stages_match_the_cpu_twin_at_three_rows`:
  the forward DFT of the weighted words computed on the host, field by field, for every word, 14
  shapes up to 3 * 2^22 words, both `Int64Mode` forms; and with the inverse `Dft3` after the host's rotation
  the words come back and carry exactly as `Ibdwt::carry`) and together
  (`three_row_transforms_match_the_cpu_twin`, `three_row_prp3_gives_the_known_answers_on_the_gpu`,
  and the ignored test at millions of words), on an RTX 4070 Laptop (NVIDIA 620.73.04, Vulkan) and a
  Radeon RX 6700 XT (32.0.21045.16010, Windows 11, Vulkan).

The whole workspace suite passed on the RTX 4070 Laptop (476 passed, 0 failed, 8 ignored), and the
four ignored engine tests (including the three-row one at millions of words) separately. On the
RX 6700 XT the engine suite passed (26 passed, 0 failed, 4 ignored).

## Speed

`rows_bench` (a throwaway example, not committed): `MersenneEngine::with_ibdwt_async`, 200 squarings a
run, median of 5 runs, a binary of #95 and one of this change alternating, six rounds, RTX 4070
Laptop. Median of the six, us a squaring:

| p | power of two (#95 / this) | three rows, #95 | three rows, this | vs power of two |
|---|---|---|---|---|
| 12,000,000 | 314.1 / 313.0 | 256.0 | 243.8 | -22.1% |
| 25,000,000 | 596.9 / 595.0 | 509.4 | 481.1 | -19.1% |
| 50,000,000 | 1,262.8 / 1,264.3 | 1,095.2 | 1,026.0 | -18.8% |
| 100,000,000 | 3,041.6 / 3,053.6 | 3,416.3 | 3,167.0 | +3.7% |

The power-of-two engine did not move (within 0.6%); the three-row one is 4.8 to 7.3% faster than
#95's. The words of the 100,000,000 row are 31.8 bits, so wide (64-bit); the power of two uses 23.8.

Stage times (the engine's own timestamps, one run; us), 50,000,000, 3 * 2^19 words:
`load` 61, `dif` 102 + 68, `tail` 284, `dit` 69 + 103, `dft3` 47, `carry1` 154, `carry2` 4 (#95: `load` 40,
`dft3` 57 + 57). 100,000,000, 3 * 2^20 words: `load` 240, `dif` 288 + 306, `tail` 569, `dit` 290 + 358, `dft3` 259,
`carry1` 415, `carry2` 15.

## Not done

- The inverse DFT is still a pass of its own (47 us of 1,026 at 50M). The only way past it that I
  found is the layout change above.
- Carry pass 2 runs after every squaring at three rows; with one row it is in the first pass, once a
  batch.
- `new_async`, `prp3_async` and the checked run still choose a power of two; at 100M the three-row
  transform is not yet faster.
