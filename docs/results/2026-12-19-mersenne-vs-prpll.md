# Mersenne engine against PRPLL on one GPU (2026-12-19)

How far the engine is from PRPLL (the OpenCL Mersenne PRP program, trunk after gpuowl 0.15) on the same
GPU, after the radix-4 head passes, the three-row transforms, pipelined submissions and the first-pass
twiddle products (#89 to #101, landed together by #102). Only PRPLL's timings are used here, not its
code; the numbers say where we stand, not what to copy.

## What was run

RTX 4070 Laptop GPU, NVIDIA 620.73.04, Linux. PRPLL: trunk commit `4d0e759`, run with the configuration
its own tuner chose (`-tune ntt,minexp=1000000,maxexp=150000000`, 12 minutes, then `config.txt` and
`tune.txt` in the run's `-dir`, no `-fft`), `-prp P -device 0 -iters N` with N = 200,000 at 1.26M and
13.5M, 100,000 at 37.2M, 60,000 at 72M and 40,000 at 136M; the figure is the last `OK` line's
microseconds an iteration. The engine: `MersenneEngine::new_async` (what the CLI and `prp3_async` use),
`square_async` of 100 squarings a run, 7 runs, the median, from a throwaway timing program (not
committed) that sets the state to 3 and reads the words back after each run. The two programs ran one
after the other for each exponent, two rounds.

## Speed

Microseconds a squaring (or an iteration), both rounds:

| p | engine transform | engine | PRPLL (its transform) | engine / PRPLL |
|---|---|---|---|---|
| 1,257,787 | 2^16 words | 51.9, 52.1 | 46, 46 (`3:256:2:256`, 256K words) | 1.13 |
| 13,466,917 | 3 * 2^17 words | 249.1, 249.7 | 99, 101 (`2:256:4:256`, 512K words) | 2.5 |
| 37,156,667 | 2^20 words | 606.6, 634.4 | 217, 218 (`1:512:4:256`, 1M words) | 2.8 to 2.9 |
| 72,000,007 | 2^21 words | 1,419.3, 1,454.5 | 432, 433 (`1:512:4:512`, 2M words) | 3.3 to 3.4 |
| 136,279,841 | 2^22 words | 3,091.1, 3,085.1 | 1,239, 1,240 (`1:512:8:512`, 4M words) | 2.5 |

PRPLL repeats to within 2% from one round to the next. The engine does not: the laptop's clocks differ
from one run to the next, and at 72M the engine measured 1,267.6 and 1,289.9 alone (200 squarings a run)
a few minutes after the table's 1,419 to 1,455, and 1,113 in the table of #101 on another day. So read
the engine's column as +/- 15%, and the ratio at 72M as 2.6 to 3.4. The other rows agreed to within about
5% between rounds, which is also more than the gaps between them are worth over-reading.

## Reading it

- Against the previous standing (about even at 1.26M, about 3 times slower from 13M, 2.6 times at 140M),
  the small sizes and 13M moved and 72M to 140M barely did.
- The gap is the cost of a word, not the length. At 13.5M the engine's three-row transform has fewer
  words than PRPLL's (393,216 against 524,288) and is 2.5 times slower; at 72M and 136M both run the same
  number of words.
- At 1.26M the two run different transforms, PRPLL's GF(M61) one of 256K words and the engine's two-field
  one (M31 and M61) of 2^16 words, and are within 13%.

## Where the gap is at 72M

Per stage, from `dispatch_probe 72000007` on the code of #100 (before #101, which took about 28 us off
`DifLoad24`), and PRPLL's own `-time` profile of its tuned `1:512:4:512` configuration:

| engine stage | us | PRPLL kernel | us |
|---|---|---|---|
| `DifLoad24` | 241 | `kCarryFused` (inverse width FFT, carry and forward width FFT) | 156 |
| middle `dif` | 127 | tail (two kernels) | 106 + 60 |
| tail | 367 | middle in | 37 + 20 |
| middle `dit` | 117 | middle out | 35 + 19 |
| `DitCarry24` | 253 | | |
| total (plus 50 for the final carry pass, once a batch) | 1,123 | total | 433 |

The first and last passes of the engine together (494 us) cost three times PRPLL's one fused kernel, the
tail about 200 us more, the middle passes about 130 us more. The stage times sum to 1,105 us; 1,123 us is
the probe's figure for the whole squaring. A prototype that fused `DitCarry24` and the next `DifLoad24`
ran 8% faster at 72M (timing only: the carry into each chunk was not applied, so its words were wrong)
but its merged kernel cost more than the two it replaced in arithmetic, not bandwidth. The cause turned
out not to be the fusing or the occupancy but the first pass's strided twiddle reads, which
`2026-12-19-mersenne-first-pass-twiddle-products.md` records (and #101 partly fixed).

## Not measured

- PRPLL untuned, and the engine against PRPLL on any other GPU: only the RTX 4070 Laptop.
- PRPLL's `-iters` run includes its own checkpoint and verification work; the engine's figure is the
  squaring alone with the words read back once per 100.
- Exponents between those in the table, and above 136M.
