# Mersenne engine: three rows by default where they are faster (2026-12-19)

`MersenneEngine::new_async` (and so `prp3_async`, `prp3_checked_async`, the CLI and the browser build)
now builds the transform with `Ibdwt::fastest(p)`: the shortest of the power-of-two and `3 * 2^k` word
lengths (`Ibdwt::shortest`) where that was measured faster, the power of two otherwise. It also
submits longer batches of squarings (below).

## Rule

Three rows when `Ibdwt::shortest(p)` picks them and `p >= THREE_ROW_MIN_P` (10,000,000). (Before the
fused inverse DFT and carry pass of `2026-12-19-mersenne-three-row-fused-carry.md`, wide, 64-bit words in
3 * 2^20 or more words were left out: the table below, +3.0% at 108M, +3.5% at 200M, +0.9% at 420M; with
it three rows win there too.)

Everything else, including every exponent under 10M, runs the same transform as before. (The threshold is 4M in `2026-12-19-mersenne-three-rows-from-4m.md`.)

## Longer submissions

`square_async` submits a batch of squarings and waits for it, so the GPU idles for the wait. The batch
was `2^23 / n` squarings (`n` words a squaring). With `2^25 / n` the power-of-two engine, which the
three-row work does not touch, took 7 to 12% less a squaring on an RTX 4070 Laptop (NVIDIA 620.73.04,
Vulkan; median of 3 invocations of 7 runs of 240 squarings, us a squaring):

| p | `2^23 / n` | `2^24 / n` | `2^25 / n` | `2^26 / n` |
|---|---|---|---|---|
| 5M | 167.2 | 155.7 | 146.9 | 141.3 |
| 12M | 311.1 | 288.6 | 276.3 | 269.8 |
| 28M | 606.3 | 560.1 | 538.9 | 527.9 |
| 55M | 1,275.6 | 1,247.0 | 1,190.7 | 1,188.4 |
| 97M | 3,100.5 | 2,824.6 | 2,752.9 | 2,711.5 |
| 150M | 7,111.3 | 6,380.7 | 6,231.1 | 6,112.1 |

`2^25` (a submission of tens of milliseconds there: 25 to 50 ms) takes most of it. The cost is a
submission that runs longer on a slower device (not measured): one ten times slower than this GPU
would take a quarter to half a second.
Only the three-row engine's own benchmarks need the same budget on both sides: an earlier comparison
here (a binary of the previous change against one of this) mixed a three-row batch three times
`2^23 / n` with a power-of-two one, and overstated the three-row lead at 5M to 28M by up to 13 points.

## Three rows against the power of two

RTX 4070 Laptop GPU (NVIDIA 620.73.04, Vulkan), one binary, `with_ibdwt_async` with `Ibdwt::new(p)`
("power of two") and the shortest three-row transform ("three rows"), `2^25 / n` squarings a
submission, median of 3 invocations of 7 runs of 240 squarings, us a squaring. The last column is the
average bits a word of the three-row transform (31 is the limit of the narrow, 32-bit words).

| p | power of two | three rows | | bits a word |
|---|---|---|---|---|
| 3,000,000 | 2^17: 78.4 | 3 * 2^15: 85.3 | +8.8% | 30.5 |
| 4,000,000 | 2^17: 78.3 | 3 * 2^16: 141.4 | +80.6% | 20.3 |
| 5,000,000 | 2^18: 145.3 | 3 * 2^16: 139.6 | -3.9% | 25.4 |
| 7,000,000 | 2^18: 145.7 | 3 * 2^16: 145.4 | -0.2% | 35.6 (wide) |
| 10,000,000 | 2^19: 277.7 | 3 * 2^17: 239.5 | -13.8% | 25.4 |
| 14,000,000 | 2^19: 275.7 | 3 * 2^17: 248.5 | -9.9% | 35.6 (wide) |
| 20,000,000 | 2^20: 536.6 | 3 * 2^18: 457.2 | -14.8% | 25.4 |
| 28,000,000 | 2^20: 537.9 | 3 * 2^18: 475.0 | -11.7% | 35.6 (wide) |
| 40,000,000 | 2^21: 1,201.4 | 3 * 2^19: 980.4 | -18.4% | 25.4 |
| 55,000,000 | 2^21: 1,178.4 | 3 * 2^19: 1,025.2 | -13.0% | 35.0 (wide) |
| 75,000,000 | 2^22: 3,028.8 | 3 * 2^20: 2,692.7 | -11.1% | 23.8 |
| 90,000,000 | 2^22: 3,024.2 | 3 * 2^20: 2,731.6 | -9.7% | 28.6 |
| 97,000,000 | 2^22: 3,026.7 | 3 * 2^20: 2,718.6 | -10.2% | 30.8 |
| 108,000,000 | 2^22: 3,029.1 | 3 * 2^20: 3,120.3 | +3.0% | 34.3 (wide) |
| 150,000,000 | 2^23: 6,574.7 | 3 * 2^21: 6,140.9 | -6.6% | 23.8 |
| 200,000,000 | 2^23: 6,603.9 | 3 * 2^21: 6,835.5 | +3.5% | 31.8 (wide) |
| 290,000,000 | 2^24: 13,869.6 | 3 * 2^22: 13,016.9 | -6.1% | 23.0 |
| 360,000,000 | 2^24: 13,872.0 | 3 * 2^22: 13,023.0 | -6.1% | 28.6 |
| 420,000,000 | 2^24: 13,880.0 | 3 * 2^22: 14,009.2 | +0.9% | 33.4 (wide) |

(Three runs for each but 200M to 420M, which have two.) 3M and 4M are listed for what the threshold
leaves out: at 4M the shortest transform of three rows is longer than the power of two's. The rule keeps
the power of two where three rows are within 4% (under 10M).

## Checks

- `the_engine_runs_three_rows_where_they_are_faster` (CPU): the rule on two dozen exponents.
- `the_default_engine_runs_three_rows_where_they_are_faster` (GPU): `new_in_async` at 4,000,037 and
  6,000,001 (one row) and 10,000,001 (three), two squarings word for word against the CPU twin of the
  transform it chose, both forms.
- `three_row_runs_are_checked_like_one_row_runs`: the Gerbicz-Li verification on a three-row engine
  passes and fails as at one row, and the checked run (`prp3_checked_on_async`, the checked run on an
  engine you built) gives 9 for M607, M1279, M2203 and M4253 and recovers from one injected fault in
  the state and in the check product, in both forms.
- Browser: the Claude desktop app's built-in browser pane (Chrome 156.0.8078.129, Windows 11, emulated
  64-bit form): the existing `engines.html` (23 runs ok), and `mersenne_square_mul_hex` called from the
  console at p = 4,000,037 and 6,000,001 (one row), 10,000,001 and 28,000,001 (three rows; the last
  with 35-bit words): the squarings and the product agree with BigInt on random operands. (The first
  run of this check had 6,000,001 on three rows, before the threshold moved to 10M.)

## Not done

- Other GPUs: the thresholds are one device's. The three-row stages move more bytes than a power of two
  of the same size does (the 3-point DFT passes), so a card with less bandwidth per flop may want a
  higher threshold.
- Between 7M and 10M, and 3M to 5M: no transform shorter than the power of two by enough.
- A wide-word three-row length (3 * 2^20 and up) could be made faster; its carry and DFT stages move
  twice the bytes (see `2026-12-19-mersenne-three-row-dft.md`).
