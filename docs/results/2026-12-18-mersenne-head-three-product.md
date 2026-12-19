# Mersenne engine: three products a radix-4 head group (2026-12-18)

The head passes (`Dif`, `DifLoad`, `DifLoad24`, `Dit`, `DitCarry`, `DitCarry24`) run two butterfly
stages at a time in registers (#89). Each such group did four complex products, one for each
butterfly. The tail has done three since its radix-4 quads (#87). This change gives the head groups
the same three.

## What changed

Take a forward group on the rows `x0..x3`, with `a` the top stage's twiddle for the first pair of
rows. The second pair's top-stage twiddle is `a` times a quarter turn, `i` going forward (`cmuli`)
and `-i` coming back (`cmulni`), and the low stage's twiddle is `a^2`. So with `y0 = x0 + x2`,
`y1 = x1 + x3`, `d = x0 - x2` and `e = i (x1 - x3)` the group's four outputs are

    y0 + y1,   (y0 - y1) a^2,   (d + e) a,   (d - e) a^3

(three products), and coming back, with `b = a^2 x1`, `c = a x2` and `dd = a^3 x3`,

    (x0 + b) + (c + dd),   (x0 - b) - i (c - dd),   (x0 + b) - (c + dd),   (x0 - b) + i (c - dd).

The field arithmetic is exact, so the words are the ones the four-product group made, bit for bit.

- **`a^3` has no table of its own.** It is the entry at `3 J` of the same stage's table, `J` being
  the position of `a`. `J` is below half the stage's length `H`, so `3 J < 3 H / 2` wraps at most
  once; past the half turn the entry is `-a^3`, and the sign is taken by swapping the operands of
  the subtraction (`csel`), as the tail does. Both table kinds use the same trick: the first pass's
  powers table (`index` shifted by `m - st`) and the inner passes' dense tables.
- **The table reads are still three** (`a`, `a^2` and `a^3` where it was `a`, `a * quarter turn` and
  `a^2`), and nothing is added to any buffer or binding. `a^3` is read at three times `a`'s column
  instead of next to it.
- The generator writes the two-stage group in `radix4_group`; groups of one stage (and, if
  `HEAD_RADIX_LOG2` is raised, three) still come from the generic loop.

## Speed

RTX 4070 Laptop (driver 620.73.04, Vulkan, Linux), `dispatch_probe` with `PROBE_SQUARINGS=500`, µs
per squaring, #90's binary and this one interleaved.

| p | Words | #90 | This | Rounds |
|---|---|---|---|---|
| 1,257,787 | 2^16 | 50.3 / 50.9 / 50.3 / 49.2 / 50.2 | 48.4 / 45.8 / 47.3 / 48.7 / 48.2 | 5 |
| 4,500,007 | 2^17 | 93.6 / 93.6 / 94.2 / 93.1 / 93.7 | 90.8 / 90.6 / 90.7 / 89.7 / 89.3 | 5 |
| 13,466,917 | 2^19 | 321.5 / 322.9 / 324.2 / 323.0 / 323.9 | 308.3 / 309.0 / 307.9 / 309.5 / 308.3 | 5 |
| 37,156,667 | 2^20 | 627.7 / 631.2 / 632.6 / 636.2 / 636.9 | 608.8 / 610.7 / 615.3 / 614.6 / 612.3 | 5 |
| 72,000,007 | 2^21 | 1,422.1 / 1,376.0 / 1,419.6 / 1,376.2 / 1,409.8 / 1,374.1 | 1,395.0 / 1,341.6 / 1,389.6 / 1,396.2 / 1,395.5 / 1,341.2 | 6 |
| 140,000,023 | 2^22 | 3,213.0 / 3,208.3 / 3,190.6 / 3,210.5 / 3,205.4 / 3,210.5 | 3,183.7 / 3,175.8 / 3,185.9 / 3,182.5 / 3,192.0 / 3,184.4 | 6 |

That is about 3.5–4.5% less from 1.26M to 37M. At 72M and 140M the rounds are paired by position
(the order alternated from round to round): at 72M the change was faster in 5 of 6 rounds, by 1.0%
to 2.5%, and slower by 1.5% in the sixth (about 1.4% less on average); at 140M it was faster in all
6, by 0.1% to 1.0% (about 0.7% on average). At 72M the totals fall in two groups, near 1,375 and
near 1,415 µs for #90, which I did not explain (it looks like a GPU clock state), so the paired
comparison is the one to read there. An earlier run of the 140M size was spoiled by something else
using the machine (one round read 11,065 and 22,346 µs) and is not used.

Medians of the per-stage times from the same six rounds each (µs; the stage rows were far steadier
than the totals):

| p | Pass | #90 | This |
|---|---|---|---|
| 13,466,917 | first pass | 44.8 | 41.6 |
| | `Dif` | 30.2 | 27.4 |
| | tail | 107.6 | 107.6 |
| | `Dit` | 30.6 | 27.6 |
| | last pass | 60.7 | 57.6 |
| 37,156,667 | first pass | 86.9 | 82.1 |
| | `Dif` | 68.6 | 63.2 |
| | tail | 200.7 | 201.4 |
| | `Dit` | 69.1 | 64.0 |
| | last pass | 122.6 | 119.2 |
| 72,000,007 | first pass (`DifLoad24`) | 235.2 | 242.1 |
| | `Dif` | 143.2 | 134.6 |
| | tail | 389.1 | 388.9 |
| | `Dit` | 135.3 | 125.2 |
| | last pass (`DitCarry24`) | 274.5 | 257.9 |
| 140,000,023 | first pass (`DifLoad24`) | 568.0 | 560.7 |
| | `Dif` | 379.3 | 397.8 |
| | tail | 788.5 | 798.7 |
| | `Dit` | 395.6 | 396.2 |
| | last pass (`DitCarry24`) | 613.8 | 614.6 |

The first pass is 3% slower at 72M. It reads the powers table at `3 J`'s position, and at that size
it is bound by memory, so the strided read costs more than the product it saves. At 140M the `Dif`
row ranges from 364 to 402 µs in both builds, so its +4.9% is noise. At 72M the saving is in `Dif`,
`Dit` and the last pass (about 28 µs in all); at 140M, where the data no longer fits the L2, the
stage rows barely move.

### The ceiling

Before writing the real kernel I timed a build that did the three-product arithmetic but read the
third twiddle from the address the second is read from today (same memory traffic, wrong words, so
only its stage rows were used). The sum of the stage times fell 3.9% at 72M (1,177.3 to 1,131.2 µs)
and 5.1% at 37M (550.7 to 522.8 µs). The real kernel keeps a bit more than half of that at 72M (the
stage sum falls from 1,177.3 to 1,148.7 µs, 2.4%) because of the strided read.

### Not built: radix-8

A radix-8 group would need fewer products still (seven for three stages). A stand-in with the shipped
head passes' loads, stores, twiddle reads and barriers, radix-2, radix-4 and radix-8 groups, and 256
or 128 invocations, showed radix-8 with the invocations matched to the work (128) saving 0 to 6 µs
a pass over radix-4 at 37M and 72M, so it was not built. Radix-8 with 256 invocations was slower
than radix-4 in all four measurements.

## Correctness

- `mersenne_engine` compares every word with the CPU twin, in both `Int64Mode` forms, at lengths
  with two head passes (so with the first pass's powers table and the inner passes' dense tables, both
  directions, both fields). It is unchanged and passes.
- RTX 4070 Laptop (driver 620.73.04, Vulkan, Linux): the whole suite passed, 465 tests with 0 failed
  and 7 ignored; the ignored large-length test (2^18 to 2^24 words) and `M756839` as a probable prime,
  with and without the Gerbicz-Li check, passed separately.
- Desktop RX 6700 XT (Windows 11, Vulkan, driver 32.0.21045.16010): the library tests (86) and
  `mersenne_engine` (23 passed, 3 ignored) passed. Its speed was not measured (the GPU is shared).
- `engines.html` passed every run (products, squarings modulo `2^p - 1` up to `M86243`, checked
  tests up to `M9691`) in Chromium 156 on Windows 11, WebGPU on the RX 6700 XT, emulated 64-bit, with
  the wasm rebuilt from this code. The browser runs the 16 KiB single-field head passes, so this runs
  the new groups there. `?big=1` was not repeated.
- NVIDIA is the only vendor whose speed was measured. AMD, Intel, Apple and llvmpipe were not timed;
  the strided read of `a^3` may cost more or less there.
