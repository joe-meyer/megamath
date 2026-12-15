# Mersenne engine: less arithmetic in the tail (2026-12-15)

After the head twiddles (#85), the tail was a third of a squaring at p 72,000,007 and ran at 2.3
times its memory stand-in, so its arithmetic was the larger cost. #82 and #83 changed the tail's
layout and barriers, not its arithmetic. This change cuts the arithmetic.

## Where the tail's arithmetic goes

RTX 4070 Laptop (driver 620.73.04, Vulkan, Linux). A throwaway patcher built variants of #85's
tail and ran `dispatch_probe` with `PROBE_SQUARINGS=500`. Times are the tail stage by GPU
timestamps, in µs, mean of two rounds. In the "free" variants a field's products return an operand
unchanged, so the words are wrong; those variants only show what the products cost. None of the
variants were committed.

| Variant | Tail, p 13,466,917 | Tail, p 72,000,007 |
|---|---|---|
| #85 | 145.9 | 529.6 |
| GF(M61) products free | 106.4 | 388.0 |
| GF(M31) products free | 140.4 | 508.7 |
| both free | 101.2 | 367.3 |
| explicit `u32` casts in `mul61` | no change | no change |
| three-product GF(M61^2) multiply | 133.5 | 485.6 |

- The field products are about 30% of the tail, and nearly all of that is GF(M61). Its `mul61` is
  four 32 x 32 products and two folds, and a complex product was four of them.
- The GF(M31) products cost little: one 32 x 32 product each.

## The change

- **Three products, not four.** `cmul61` computes `re = a.re b.re - a.im b.im` and
  `im = (a.re + a.im)(b.re + b.im) - a.re b.re - a.im b.im`. Both forms change, `u64` and the
  pairs of `u32` (`Int64Mode::Emulated`). The sums are not reduced, so `mul61` must take operands
  below `2^62`. It does: then the high halves are below `2^30`, `p11 2^3 < 2^63`, `mid < 2^63`, and
  the folded sum is below `2^64`. `red61` of any `u64` gives a value below `M61`. Every helper
  returns reduced values, so the result is the same element, in the same canonical form. GF(M31)
  keeps four products: its fold assumes a product below `2^62`, and the products are cheap.
- **No products by 1 or ±i in the tail.** Stage 1's twiddle is always `w^0 = 1`. Stage 2's
  twiddles are 1 and `w^(2^(lp - 2))`. The roots are one generator squared down, so that power is
  the same fourth root at every length: `i` forward and `-i` inverse, in both fields. The tail now
  skips the product by 1, and multiplies by `±i` as a swap and a negation (`cmuli`, `cmulni`, and
  `cmulif`/`cmulnif` choosing by a flag). That is the same value `cmul` gives. The stages that pair
  stages 1 and 2 get their own loop. When stage 2 is paired with stage 3 (odd block sizes), it is
  a branch on the uniform `s`. Nothing reads those twiddles any more.

The words are unchanged, bit for bit. The head passes use `cmul61` too, so `Dif`, `Dit` and
`DifLoad` also get faster.

## Correctness

- `the_tails_trivial_twiddles_are_one_and_i` (unit test): in both fields, entry 0 of the tail's
  compact tables is 1, and entry `2^(b - 2)` is `i` forward and `-i` inverse. Checked from 4 to
  2^14 points, at 2^18 and at 2^23.
- `the_field_products_match_the_cpu_at_the_edges` (GPU, both `Int64Mode` forms): `cmul` and the
  `±i` products against `arith::gfq`. Inputs are every pair of complex values whose parts are edge
  values (0, 1, 2, 2^31 - 1, 2^32 - 1, 2^32, M - 2, M - 1), then random pairs. The largest sums
  `a.re + a.im` that `mul61` must take come from these.
- `mersenne_engine` (both forms against the CPU twin word for word): 22 passed on the RTX 4070
  Laptop, on the Radeon 780M (RADV, Mesa 26.2.4, Linux), on the RX 6700 XT (driver
  32.0.21045.16010, Vulkan, Windows 11) and on llvmpipe (LLVM 22.1.2, Mesa 26.2.4, Linux; debug
  build, as CI runs it, 97 s). The ignored large test passed on the RTX 4070 Laptop at every
  length from 2^18 to 2^24 words, both forms.
- RTX 4070 Laptop: full suite 460 passed, 0 failed, 7 ignored.
- `engines.html?big=1` passed every run (28) in Chromium 156 on Windows 11 (WebGPU on the
  RX 6700 XT, emulated 64-bit). Every result equals the BigInt oracle.

## Speed

RTX 4070 Laptop (driver 620.73.04, Vulkan, Linux), `dispatch_probe` with `PROBE_SQUARINGS=500`.
Two rounds each, #85's binary and this one interleaved. The first columns are µs per squaring. The
stage columns are µs by GPU timestamps, mean of the two rounds:

| p | Words | #85 | This | Tail | Dif | Dit | DifLoad |
|---|---|---|---|---|---|---|---|
| 216,091 | 2^13 | 44.6 / 41.1 | 36.4 / 38.1 | 21.4 → 18.5 | | | 6.5 → 6.3 |
| 1,257,787 | 2^16 | 60.5 / 61.9 | 55.5 / 57.7 | 24.1 → 21.1 | | | 12.1 → 11.6 |
| 4,500,007 | 2^17 | 114.9 / 118.6 | 105.0 / 105.2 | 48.5 → 39.7 | | | 22.8 → 21.4 |
| 13,466,917 | 2^19 | 395.4 / 397.0 | 355.6 / 358.7 | 145.9 → 120.9 | 37.0 → 34.4 | 37.1 → 34.6 | 51.4 → 48.5 |
| 37,156,667 | 2^20 | 778.3 / 780.8 | 708.7 / 720.9 | 272.8 → 225.6 | 82.3 → 76.6 | 81.8 → 75.7 | 98.1 → 92.5 |
| 72,000,007 | 2^21 | 1695.9 / 1708.4 | 1476.8 / 1564.2 | 529.5 → 437.0 | 176.5 → 166.4 | 157.1 → 145.7 | 281.6 → 276.3 |
| 140,000,023 | 2^22 | 3620.4 / 3648.6 | 3466.2 / 3507.7 | 1060.2 → 876.0 | 401.3 → 395.4 | 403.5 → 403.1 | 632.9 → 634.4 |

- The tail takes 12–13% less time up to `2^16` words and 17–18% less from `2^17`.
- With two head passes, `Dif` and `Dit` take about 7% less, and `DifLoad` about 5% less, up to
  `2^20` words. At `2^22` they are unchanged: memory limits them there.
- A squaring takes 4–13% less time (means of the two rounds): 13% at `2^13` words, where the
  rounds are noisy, 7–11% from `2^16` to `2^21`, and 4% at `2^22`, where the head passes did not
  gain. `DitCarry24` is 3% faster everywhere: it runs the first pass's inverse stages, which use
  `cmul61`.

## What is left

At p 72,000,007 the tail is still 29% of a squaring. With GF(M61) products free it would take
about 388 µs, against 437 now, so the remaining products cost little. Most of the rest is the
tail's loads, stores and adds. At `2^22` words the head passes are memory-bound: arithmetic will
not help them there.
