# Mersenne engine: one reduction a GF(M61) product (2026-12-19)

`mul61` multiplies two GF(M61) values from the four 32 x 32 products of their halves. It reduced `p00`,
the product of the low halves, before adding it to the rest, because the sum could pass `2^64`, and
then reduced the sum: two `red61` a product. Now the high half of `p00` is added to the middle products
instead, so

    a b = p11 2^64 + mid 2^32 + (p00 mod 2^32),   mid = a0 b1 + a1 b0 + (p00 >> 32),

and with `2^64 = 8` and `2^61 = 1` (mod M61) the sum is

    s = 8 p11 + (mid >> 29) + ((mid mod 2^29) 2^32 | p00 mod 2^32).

The last term is two 32-bit halves side by side: no add, and no reduction of `p00`. `s` stays below
`2^64` for every operand `mul61` takes (both below `2^62`, or one below `2^63` and the other below
`2^61`: then `mid < 2^63 + 2^61 + 2^32` and `s < 2^63 + 2^35 + 2^61`), so one `red61` of `s` gives the
reduced product, the same value as before. Both `Int64Mode` forms change the same way. The Rust model
of the shader arithmetic (`lazy::mul61`, checked `u64` operations) has the new form, and
`mul61_takes_a_below_2_63_when_b_is_below_2_61` runs it at the largest operands.

## How it was found

Throwaway timing variants on an RTX 4070 Laptop (wrong results on purpose) replaced one helper at a
time with a cheap stand-in. A squaring took this much less (µs, 37,156,667 / 72,000,007):

| Replaced | 37M | 72M |
|---|---|---|
| `mul61` by `(a ^ b) & M` | -20% | -19% |
| every `red61` by nothing | -12% | -13% |
| the adds' and subtractions' reductions | -7% | -8% |
| `mul61`'s final `red61` | -4% | -6% |
| `mul31` by `(a ^ b) & M` | -2% | -4% |

So the GF(M61) product is most of the passes' arithmetic. Three exact forms of it were then timed (all
passed the `mersenne_engine` suite, 28 tests): `p00` folded (`(p00 & M) + (p00 >> 61)`) instead of
reduced, -3.1% to -4.7%; operands split at 31 bits so that no `p00` reduction is needed, -1.3% to
-2.0% (the split costs shifts on every operand, where 32-bit halves are free); and this form, -5.1% to
-6.2%.

## Speed

RTX 4070 Laptop GPU (NVIDIA 620.73.04, Vulkan, Linux). `dispatch_probe`, 1,000 squarings, `main`'s
binary (with the one-access field points,
[2026-12-19-mersenne-vector-loads.md](2026-12-19-mersenne-vector-loads.md)) and this branch's
alternating, three rounds each, median, µs a squaring (every round of this branch was faster than
every round of `main`):

| p | words | before | after | |
|---|---|---|---|---|
| 4,500,007 | 2^17 | 69.4 | 65.3 | -5.9% |
| 13,466,917 | 3 * 2^17 | 201.9 | 190.1 | -5.8% |
| 37,156,667 | 2^20 | 505.6 | 479.0 | -5.3% |
| 72,000,007 | 2^21 | 1,140.4 | 1,055.7 | -7.4% |
| 140,000,023 | 2^22 | 2,532.6 | 2,437.8 | -3.7% |

The tail gains most (37M: 185.5 to 172.8 µs; 72M: 360.4 to 336.5), then the head passes (72M: `Dif`
and `Dit` 118.8 and 120.5 to 110.6 each); the carry passes, with fewer products, gain least.
(Measured before the one-access change, the squaring gained 4.3% to 6.5%.)

## Correctness

- `kernel::mersenne` unit tests (19 passed), including the bounds model at the largest operands; naga
  validates every stage in both `Int64Mode` forms.
- On the RTX 4070 Laptop (Vulkan, Linux), on `main` with the one-access change: the whole
  `mersenne_engine` suite including its 4 ignored tests (`large_lengths_match_the_cpu_twin` up to 2^24
  words, `three_row_transforms_match_the_cpu_twin_at_millions_of_words`, and the M756839 runs), 32
  passed, 0 failed. Both `Int64Mode` forms against the CPU twin, word for word. Before that change
  the full suite gave 481 passed, 0 failed, 8 ignored.
- RX 6700 XT (driver 32.0.21045.16010, Vulkan, Windows 11), before the one-access change: the whole
  `mersenne_engine` suite, 28 passed, 0 failed, 4 ignored (tests only, no benchmarks).
- `engines.html?big=1` (28 runs, none failed, emulated 64-bit, Mersenne runs up to M216091 and checked
  probable-prime tests up to M86243) and `rust.html` passed in Chromium 156 on Windows 11, before the
  one-access change. The browser
  runs the emulated form, so it ran the changed `mul61` there.

## Not tested

Only an NVIDIA GPU has run the benchmarks; an AMD GPU ran the engine's tests. Other AMD cards, Intel and
Apple GPUs and software rasterisers were not tested. The change removes work on any device, but how much
it saves depends on what a 64-bit add and compare cost there.
