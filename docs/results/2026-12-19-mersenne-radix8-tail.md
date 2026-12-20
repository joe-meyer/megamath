# Mersenne engine: radix-8 tail stages (2026-12-19)

The tail (`Stage::Tail`, `TailFwd`, `TailMul`) runs the lowest stages of the transform on 1,024-point
tiles in workgroup memory: nine stages a block for every transform above 2^10 points
(`tail_log2b`). It ran them two at a time (radix 4): three twiddle products for four points over two
stages, and five passes, barriers and tile round trips for the nine. It now runs them three at a
time:

- Forward, stages `s`, `s - 1`, `s - 2` on the eight points at `i0 + m 2^(s - 3)`: with `a` the
  stage-`s` twiddle, the twiddles are `a r^m`, `a^2 i^m` and `a^4` (`r` an eighth root, `r^2 = i`).
  Factored out, that is an eight-point butterfly with only `r`, `i` and `i r` inside (`dif8`), then
  output `m` times `a^(0, 4, 2, 6, 1, 5, 3, 7)[m]`: seven products for eight points over three stages.
  `r` is `2^k (1 + i)` in both fields (`k` = 15 for GF(M31^2), 30 for GF(M61^2)), so multiplying by it
  is a rotation, not a product.
- Inverse: the mirror (`dit8`), the eight products first, then the butterfly with `-i` and `r^-1`.
- A block whose stage count 3 does not divide ends (forward) or starts (inverse) with the radix-4
  or radix-2 step the tail already had; nine stages are three passes.

Per point and stage, that is 7/24 of a product where radix 4 takes 9/24.

## Registers and the workgroup

The eight points of a butterfly take registers: on the RTX 4070 Laptop the tail went from about 60
registers to 120 with 256-invocation workgroups (`mersenne_stats`), two workgroups a core where
there were four. A 1,024-point tile also has only 128 radix-8 butterflies, so half of 256 invocations
idled in those passes. With 256 invocations the radix-8 tail was faster only at 4,500,007 (tail
30.6 to 27.5 µs), the same or slower from 13,466,917 up (72,000,007: 346.0 to 361.3 µs).

The tails now have their own workgroup, `TAIL_WORKGROUP` = 128 invocations, one a butterfly. The
driver then gives the tail 96 registers (95 for `TailFwd`), five workgroups a core. As a control,
the radix-4 tail with 128 invocations (72 registers) was no faster than with 256: 4,500,007 +1.9%,
37,156,667 -0.6%, 72,000,007 -0.7% a squaring. So the gain needs both.

## Lazy bounds

GF(M31) stays reduced. GF(M61) keeps sums unreduced, as the radix-4 butterflies do, with
`M = 2^61 - 1`:

- `dif8_61`: the first stage's sums below `2 M`, its differences reduced; the second stage's values
  below `4 M` and `2 M`; `p0` reduced, `p1` to `p3` folded (`lfold61` of values below `8 M`, at most
  `M + 7`), `p4` to `p7` below `4 M`. Every operand of `lcmul61` is below 2^63, as it needs.
- `dit8_61`: below `2 M`, then `4 M`; every output `red61` of a value below `8 M` < 2^64.

Two helpers are new in both `Int64Mode` forms: `lsub4m61` (`a + 4 M - b`) and `lneg4m61` (`4 M - a`).
The Rust models of the butterflies (`lazy::dif8`, `lazy::dit8`, checked `u64` operations) run in
`the_radix_8_butterflies_agree_with_three_radix_2_stages` against three radix-2 stages done one at a
time, each with its own twiddles, for random and extreme operands and any `a`. A first version
whose last four forward outputs could reach `6 M` (past 2^63) failed that test and was fixed before
any measurement here.

## Speed

RTX 4070 Laptop GPU (NVIDIA 620.73.04, Vulkan, Linux). `dispatch_probe`, 1,000 squarings, the parent
branch's binary (one `red61` a GF(M61) product,
[2026-12-19-mersenne-mul61-carry.md](2026-12-19-mersenne-mul61-carry.md), on `main` with the
one-access field points) and this one alternating, three rounds each, median, µs a squaring:

| p | words | before | after | | tail before | tail after |
|---|---|---|---|---|---|---|
| 4,500,007 | 2^17 | 65.3 | 64.1 | -1.8% | 29.6 | 28.2 |
| 13,466,917 | 3 * 2^17 | 190.1 | 184.5 | -2.9% | 71.2 | 65.3 |
| 37,156,667 | 2^20 | 479.0 | 461.7 | -3.6% | 172.8 | 154.2 |
| 72,000,007 | 2^21 | 1,055.7 | 1,026.8 | -2.7% | 336.5 | 303.1 |
| 140,000,023 | 2^22 | 2,437.8 | 2,397.7 | -1.6% | 740.8 | 640.5 |

Every round of this branch was faster than every round of the parent at each size. Against `main`
itself, this branch and its parent together take a squaring from 69.4 to 64.1 µs at 4,500,007 (-7.6%),
201.9 to 184.5 at 13,466,917 (-8.6%), 505.6 to 461.7 at 37,156,667 (-8.7%), 1,140.4 to 1,026.8 at
72,000,007 (-10.0%) and 2,532.6 to 2,397.7 at 140,000,023 (-5.3%). (Measured before the one-access
change, this branch alone gained 2.0% to 4.9%.) At 140,000,023 the stages this branch leaves alone
move by tens of µs between runs (`DifLoad24` 481.6 against 421.7 in this one), so the tail's 100 µs
there shows only partly in the squaring.

At 72,000,007 the tail now moves its 2^21 points of both fields, read and written (about 100 MB), in
303 µs, about 330 GB/s: above the GPU's DRAM rate, with part of it from L2. More arithmetic saved in
the tail will show less at large sizes.

## Correctness

- Library unit tests (94 passed), including the new model test; naga validates every stage in both
  `Int64Mode` forms.
- Full suite on the RTX 4070 Laptop (Vulkan, Linux), on `main` with the one-access change: 482
  passed, 0 failed, 8 ignored; the whole `mersenne_engine` suite with its 4 ignored tests
  (`large_lengths_match_the_cpu_twin`, `three_row_transforms_match_the_cpu_twin_at_millions_of_words`,
  the M756839 runs), 32 passed. The engine's words match the CPU twin in both `Int64Mode` forms.
- Before the one-access change: RX 6700 XT (driver 32.0.21045.16010, Vulkan, Windows 11),
  `mersenne_engine`, 28 passed, 0 failed, 4 ignored (tests only, no benchmarks); Chromium 156 on
  Windows 11 (emulated 64-bit), `engines.html?big=1`, 28 runs, none failed (Mersenne runs up to
  M216091, checked probable-prime tests up to M86243), and `rust.html` passed.

## Not tested

Only an NVIDIA GPU has run the benchmarks; an AMD GPU ran the engine's tests. Register counts, and so
the best tail workgroup size, depend on the compiler: on the laptop's AMD integrated GPU (RADV) the
256-invocation radix-8 tail took 128 VGPRs against the radix-4 one's 80. Other AMD cards, Intel and
Apple GPUs and software rasterisers were not tested.

Radix 16 was considered and not tried: its butterfly needs 16th roots, which are not rotations in
either field, so its inner products (four a butterfly) leave it at about the radix-8 count of products
a point and stage, with twice the points, and registers, a butterfly.
