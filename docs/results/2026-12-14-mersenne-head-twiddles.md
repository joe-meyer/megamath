# Mersenne engine: dense twiddle tables for the inner head passes (2026-12-14)

After the tail and the word size, the next question was where a large squaring spends its memory
time. The per-stage GPU timestamps of `dispatch_probe` showed the head passes running within 1.1x of
their memory stand-ins, so the stand-in's own traffic is what limits them. A throwaway experiment
then took one head pass apart. It was not committed.

## Where a head pass's memory time goes

RTX 4070 Laptop (driver 620.73.04, Vulkan, Linux). The experiment ran one pass over both field
vectors (8 and 16 bytes a point), one 256-invocation workgroup per 1,024-point tile per field, timed
by GPU timestamps, median of 200 dispatches. Each column adds one thing to the one before it; µs per
pass:

| Points | Pass (row stride, stages) | Copy | Head-pass rows | + stages in the tile | + twiddles as the engine read them | + twiddles from a dense table |
|---|---|---|---|---|---|---|
| 2^18 | 2^13, 5 | 13.1 | 13.0 | 24.1 | 45.7 | 29.0 |
| 2^18 | 2^9, 4 | 13.1 | 12.4 | 20.9 | 57.4 | 25.1 |
| 2^20 | 2^14, 6 | 83.1 | 79.0 | 107.8 | 253.7 | 197.7 |
| 2^20 | 2^9, 5 | 83.1 | 89.6 | 94.0 | 250.4 | 101.2 |

- The head pass's row layout costs nothing over a plain copy. Changing row strides would not help.
- The twiddle reads doubled or tripled a pass. Stage `s` of a pass `(lo, m)` read the twiddle
  `w^(j 2^(lp - lo - s))` from the table of all powers, so neighbouring invocations, at neighbouring
  columns, read entries `2^(lp - lo - s)` apart: a cache line each. In a pass below the first that is
  hundreds of entries apart.
- From a dense table, neighbouring invocations read neighbouring entries, and the cost nearly goes
  for the pass next to the tail. In the first pass (`lo + m = lp`) the entries were only
  `2^(m - s)` apart already, and its dense table is as large as the data.

## The change

`kernel::mersenne::head_twiddles` builds each head pass's own table: stage by stage, the
`2^(lo + s - 1)` twiddles `j = jr 2^lo + c` in order, so stage `s`'s twiddle `j` is entry
`(2^(s - 1) - 1) 2^lo + j`. The engine uploads one for every head pass but the first (forward and
inverse, both fields). The first pass keeps reading the powers at the start of the tails' table.
`Stage::Dif` and `Stage::Dit`, which can run any pass, choose by `lo + m == lp`, a uniform branch;
`Stage::DifLoad`, `Stage::DitCarry` and `Stage::DitCarry24` always run the first pass, so their
index is fixed when the shader is generated. The same twiddles reach the same butterflies, so the
words are unchanged, bit for bit.

The tables hold `2^lo1 - 2^b` entries per direction and field, `lo1` the first pass's lowest stage.
That is at most 1.5 bytes a word in all, since the first of two passes has at least 4 stages. With
one head pass (up to `2^16` points) nothing changes.

A first version gave the first pass a dense table too. Its inner passes were as fast, but
`Stage::DifLoad` got slower from `2^19` points up (279 to about 300 µs at p 72,000,007, 632 to
about 685 at p 140,000,023), and it needed about 24 more bytes of device memory a word. So the first
pass reads the powers.

## Correctness

- `the_head_twiddles_are_the_powers_each_head_stage_uses`: every entry of every pass's table, at
  every length from 2 to 2^23 points, is the power its stage reads, and the tables of all passes
  hold `2^lp - 2^b` entries.
- `mersenne_engine` (both `Int64Mode` forms against the CPU twin word for word, including the
  packed-against-unpacked test at one and two head passes): 19 passed on the RTX 4070 Laptop, the
  Radeon 780M (RADV, Mesa 26.2.4, Linux) and the RX 6700 XT (driver 32.0.21045.16010, Vulkan,
  Windows 11). The ignored large test passed on the RTX 4070 Laptop at every length from 2^18 to
  2^24 words, both forms.
- RTX 4070 Laptop: full suite 456 passed, 0 failed, 7 ignored.
- `engines.html?big=1` passed every run (28) in Chromium 156 on Windows 11 (WebGPU on the
  RX 6700 XT, emulated 64-bit). Its exponents are all below the second head pass, so the browser
  ran the changed shaders but not the changed tables.

## Speed

RTX 4070 Laptop (driver 620.73.04, Vulkan, Linux), `dispatch_probe` with `PROBE_SQUARINGS=500`.
Two rounds each, the previous binary (#84) and this one interleaved; µs per squaring, and per stage
by GPU timestamps:

| p | Words | Before | After | Dif | Dit | DifLoad | DitCarry24 |
|---|---|---|---|---|---|---|---|
| 216,091 | 2^13 | 43.8 / 41.3 | 39.2 / 42.0 | | | 6.4 → 6.5 | 9.0 → 9.1 |
| 1,257,787 | 2^16 | 59.5 / 60.9 | 59.7 / 61.9 | | | 12.0 → 12.1 | 14.5 → 14.5 |
| 4,500,007 | 2^17 | 114.9 / 115.7 | 116.1 / 115.6 | | | 22.9 → 22.9 | 28.4 → 28.3 |
| 13,466,917 | 2^19 | 423.2 / 423.9 | 391.9 / 396.9 | 49.0 → 37.1 | 47.8 → 37.2 | 51.6 → 51.6 | 70.0 → 69.9 |
| 37,156,667 | 2^20 | 829.8 / 835.6 | 779.8 / 784.0 | 107.9 → 82.2 | 106.3 → 81.8 | 98.6 → 98.1 | 144.0 → 141.5 |
| 72,000,007 | 2^21 | 1773.3 / 1807.2 | 1597.7 / 1706.1 | 221.0 → 176.6 | 206.8 → 157.2 | 279.1 → 281.7 | 337.2 → 336.8 |
| 140,000,023 | 2^22 | 3879.7 / 3883.5 | 3624.8 / 3708.3 | 494.3 → 400.1 | 490.4 → 406.1 | 632.0 → 633.6 | 688.6 → 690.9 |

(Stage times are the mean of the two rounds.) With two head passes a squaring takes 5–8% less time.
The two inner passes take 17–24% less; the first pass, the tail and the gaps between dispatches are
unchanged. Up to `2^17` words there is one head pass, and the differences are noise.

## What is left

At p 72,000,007 the tail is a third of a squaring and runs at 2.3 times its memory stand-in: its
arithmetic, not memory, is the larger cost there. The first head pass still reads its twiddles at
short strides. About 11% of a squaring is between dispatches.
