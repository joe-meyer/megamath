# Mersenne engine: radix-4 head passes in registers (2026-12-17)

The head passes (`Dif`, `DifLoad`, `Dit`, `DitCarry` and `DitCarry24`) ran one radix-2 stage at a
time through workgroup memory: every stage loaded each pair from the tile, stored it back, and ended
at a barrier, up to seven times a pass. This change runs two stages at a time. An invocation loads
four points of the tile, runs two stages on them in registers, and stores them back, so a pass of `m`
stages takes `ceil(m / 2)` rounds of tile traffic and barriers.

## What changed

- A group of `r` stages with lowest stage `sl` works on `2^r` rows `2^(sl - 1)` apart. The tile holds
  `2^m` rows, so there are `2^(m - r) 2^lw` such sets, one work item each: with `r = 2` that is
  `2^TAIL_LOG2B / 4 = 256` items, one for each invocation of the workgroup.
- Each stage's twiddle is the one the radix-2 pass read, from the same table at the same index, so
  every product is the same field operation on the same operands. The words are unchanged, bit for
  bit. A group reads one twiddle per distinct pair of rows, not one per butterfly: two stages read
  three instead of four.
- The last group of a pass is smaller when `m` is odd (one stage).
- `HEAD_RADIX_LOG2` is the group size. The generator handles any value up to 3.

## Other sizes of group

The same kernels with a group of one stage (`HEAD_RADIX_LOG2 = 1`), two and three, and a variant of
two that ran a leftover three stages as one group of three. RTX 4070 Laptop (driver 620.73.04,
Vulkan, Linux), `dispatch_probe` with `PROBE_SQUARINGS=500`, µs per squaring, #87's binary and the
variants interleaved. Radix-8 groups (three stages) have only `2^TAIL_LOG2B / 8 = 128` work items for
256 invocations, so half the workgroup idles through the transform; they were slower than the
radix-2 passes of #87 from `p` = 13,466,917 up.

| p | #87 | 1 stage | 2 stages | 3 stages |
|---|---|---|---|---|
| 13,466,917 | 339.5 / 341.9 | 342.4 / 343.7 | 320.0 / 322.7 | 350.8 / 352.4 |
| 37,156,667 | 675.6 / 673.0 | 664.7 / 676.5 | 629.1 / 626.8 | 689.5 / 687.3 |
| 72,000,007 | 1499.8 / 1513.0 | 1415.3 / 1439.2 | 1327.3 / 1393.8 | 1526.0 / 1531.0 |

The merge variant (two stages, but a pass with three stages left runs them as one group of three)
was 1473–1505 µs at `p` = 72,000,007 and 351–354 µs at 13,466,917, slower than two stages alone.

## Speed

Same machine and method, three rounds, #87's binary and this one interleaved. µs per squaring:

| p | Words | #87 | This |
|---|---|---|---|
| 1,257,787 | 2^16 | 58.2 / 54.4 / 54.6 | 48.2 / 49.2 / 49.7 |
| 4,500,007 | 2^17 | 99.3 / 98.5 / 98.6 | 91.6 / 94.8 / 93.8 |
| 13,466,917 | 2^19 | 339.6 / 343.0 / 345.1 | 324.9 / 321.9 / 319.7 |
| 37,156,667 | 2^20 | 676.4 / 679.6 / 686.9 | 630.9 / 629.6 / 633.5 |
| 72,000,007 | 2^21 | 1496.4 / 1512.5 / 1493.1 | 1339.1 / 1340.9 / 1345.6 |
| 140,000,023 | 2^22 | 3362.4 / 3371.9 / 3375.1 | 3243.4 / 3285.3 / 3284.8 |

That is 5–7% less at 4.5M to 37M, 10% at 72M, and 3% at 140M.

## Correctness

- `mersenne_engine` (both `Int64Mode` forms against the CPU twin, word for word, and against
  `num_bigint`), including the ignored large-length test and `M756839` as a probable prime with and
  without the Gerbicz-Li check: 25 tests passed on the RTX 4070 Laptop (driver 620.73.04, Vulkan,
  Linux), in 261 s. The full suite there passed 460 tests, with 0 failed and 7 ignored. The desktop's RX 6700 XT (Windows 11, Vulkan) passed the 22 non-ignored tests.
- `engines.html` passed every run (the products, squarings modulo `2^p - 1` up to `M86243` and the
  checked tests up to `M9691`) in Chromium 156 on Windows 11 (WebGPU on the RX 6700 XT, emulated
  64-bit). Every result equals the BigInt oracle. The `?big=1` runs were not repeated.
- NVIDIA is the only vendor whose speed was measured. AMD, Intel, Apple and llvmpipe were not
  timed; the register and barrier trade may differ there.
