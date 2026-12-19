# Mersenne engine: lazy reduction in the radix-4 butterflies (2026-12-18)

The head passes' two-stage groups (#89, #91) and the tail's general quads (#87) are radix-4
butterflies, and in GF(M61) every sum and difference in them was reduced at once: `add61` was an
add and a full `red61`, `sub61` an add, a compare and a select. This change keeps those sums and
differences unreduced inside a butterfly and reduces where a product or a store needs it.

## What changed

- **`dif4_{q}` and `dit4_{q}`** (`BUTTERFLY_WGSL`) are the two butterflies, one pair for each field,
  used by the four places that had them written out: the tail's general quads and the head's radix-4
  groups, each both ways. GF(M31) keeps its formulas (every value reduced), so for that field this is
  a move, not a change.
- **GF(M61) bounds.** With every input below `M = 2^61 - 1`, the forward butterfly's `y0`, `y1`, `d` and
  `e` are below `2 M` and the three operands of its products below `4 M` (below `2^63`). Its first
  output is the one `red61`. The inverse butterfly's `ab`, `amb`, `s1`, `s2` are below `2 M`, and each
  of its four outputs is one `red61` of a value below `4 M`. Every output is reduced, so what is
  stored is what it was: **the words are unchanged, bit for bit.**
- **`lcmul61`** is `cmul61` for an operand with parts below `4 M`. `mul61` is safe for `a` below `2^63`
  when `b` is below `2^61` (so for the products of the real and imaginary parts by the twiddle's), and
  the third product's operand is folded first (`(s & M) + (s >> 61)`, at most `M + 7`).
- **`add61`** is one add and one conditional subtraction, exact for reduced inputs, which every caller
  passes.
- The same text serves both `Int64Mode` forms (the 64-bit helpers have a `u64` and a `W` version).

## Speed

RTX 4070 Laptop (driver 620.73.04, Vulkan, Linux), `dispatch_probe` with `PROBE_SQUARINGS=500`, µs
per squaring, #91's binary and this one in alternating order, 6 rounds a size:

| p | Words | #91 | This |
|---|---|---|---|
| 1,257,787 | 2^16 | 54.0 / 48.1 / 47.5 / 46.8 / 47.1 / 47.8 | 47.4 / 46.6 / 47.3 / 45.8 / 47.8 / 46.8 |
| 13,466,917 | 2^19 | 309.7 / 309.8 / 306.2 / 308.0 / 306.7 / 306.1 | 301.2 / 302.1 / 292.3 / 297.4 / 299.2 / 299.0 |
| 37,156,667 | 2^20 | 617.8 / 619.1 / 615.7 / 618.7 / 618.0 / 618.3 | 596.9 / 589.6 / 589.8 / 592.5 / 592.2 / 593.2 |
| 72,000,007 | 2^21 | 1,368.3 / 1,395.5 / 1,342.1 / 1,342.3 / 1,342.8 / 1,396.7 | 1,220.0 / 1,277.3 / 1,276.2 / 1,335.3 / 1,325.6 / 1,329.8 |
| 140,000,023 | 2^22 | 3,183.9 / 3,182.0 / 3,173.2 / 3,181.4 / 3,193.0 / 3,279.3 | 3,128.8 / 3,126.1 / 3,123.3 / 3,132.5 / 3,091.0 / 3,124.9 |

Medians: 2.7% less at 13M, 4.2% at 37M, 4.0% at 72M and 1.8% at 140M, and the change was faster in
every paired round (13M: 2.3% to 4.5%; 37M: 3.4% to 4.8%; 72M: 0.5% to 10.8%; 140M: 1.5% to 4.7%).
At 1.26M the median is about 1.3% less (it was faster in 5 of 6 rounds, and the first #91 round, 54.0,
is high). The 72M totals swing between two levels from run to run (as they did for #91), so the
stage rows below are the steadier measure there: their sum falls from 1,150 to 1,112 µs (3.3%).

Medians of the per-stage times from the same rounds (µs):

| p | Pass | #91 | This |
|---|---|---|---|
| 13,466,917 | first pass | 41.6 | 40.2 |
| | `Dif` | 27.4 | 25.1 |
| | tail | 107.5 | 102.1 |
| | `Dit` | 27.6 | 26.2 |
| | last pass | 57.6 | 56.5 |
| 37,156,667 | first pass | 81.9 | 79.2 |
| | `Dif` | 63.1 | 58.8 |
| | tail | 200.8 | 190.6 |
| | `Dit` | 63.9 | 60.7 |
| | last pass | 119.0 | 117.0 |
| 72,000,007 | first pass (`DifLoad24`) | 242.3 | 241.6 |
| | `Dif` | 134.7 | 128.2 |
| | tail | 389.6 | 369.9 |
| | `Dit` | 125.4 | 117.6 |
| | last pass (`DitCarry24`) | 258.2 | 254.8 |
| 140,000,023 | first pass (`DifLoad24`) | 560.5 | 558.5 |
| | `Dif` | 364.0 | 361.8 |
| | tail | 788.8 | 746.7 |
| | `Dit` | 396.0 | 396.8 |
| | last pass (`DitCarry24`) | 614.4 | 613.1 |

The tail gains about 5% at every size, the inner passes 5 to 8% where they are not at the memory
floor, and the first and last passes (memory-bound from 2^21 words) 0 to 3%.

### The ceiling

Before writing the real version I timed variants of the unchanged #91 build with reductions removed
outright (wrong words, so only the stage rows count; medians of 5 rounds): `add61` without its
reduction, then `sub61` without its compare, then the same in GF(M31). Removing them all took 19% off
the tail and 17% off `Dif` and `Dit` at 37M, and 12% off the squaring. That is a limit, not a
target: the products need operands below `2^62` or `2^63`, and the stored values must be reduced.
This change keeps a quarter to a third of it. What is left unreduced by design are the four `red61`
of each inverse butterfly and the first output of each forward one. GF(M31) is a move, not a change,
since its adds are already one conditional subtraction on a `u32`.

## Correctness

- `the_lazy_butterflies_agree_with_the_reduced_ones` models every expression of the two GF(M61)
  butterflies and of `lcmul61` in Rust with **checked** `u64` arithmetic, so an overflow or an
  underflow panics, and compares each output with the plain reduced formulas (exact, `u128`) over
  60,000 rounds of random values and of the extremes (`0` and `M - 1`, where the sums are largest),
  both signs of `neg`. `mul61_takes_a_below_2_63_when_b_is_below_2_61` checks the operand bound on the
  largest operands.
- `mersenne_engine` compares every word with the CPU twin, in both `Int64Mode` forms, at lengths with
  two head passes, so with the first pass's powers table and the inner passes' dense tables, both
  directions, both fields. It is unchanged and passes.
- RTX 4070 Laptop (driver 620.73.04, Vulkan, Linux): the whole suite passed, 467 tests with 0 failed
  and 7 ignored; the ignored large-length test (2^18 to 2^24 words) and `M756839` as a probable prime,
  with and without the Gerbicz-Li check, passed separately.
- Desktop RX 6700 XT (Windows 11, Vulkan, driver 32.0.21045.16010): library tests and
  `mersenne_engine` (23 passed, 3 ignored) pass. Its speed was not measured (the GPU is shared).
- `engines.html` passed every run (products, squarings modulo `2^p - 1` up to `M86243`, checked
  tests up to `M9691`) in Chromium 156 on Windows 11, WebGPU on the RX 6700 XT, emulated 64-bit, with
  the wasm rebuilt from this code. `?big=1` was not repeated.
- NVIDIA is the only vendor whose speed was measured. AMD, Intel, Apple and llvmpipe were not
  timed. The emulated-64-bit form (which every browser runs) was tested for words, not timed.
