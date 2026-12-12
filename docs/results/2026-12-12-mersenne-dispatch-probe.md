# Where a Mersenne-engine squaring spends its time (2026-12-12)

This note measures the engine before each stage ran both fields in one dispatch; for that change and
its measurements see `2026-12-12-mersenne-fields-one-dispatch.md`.

The Mersenne engine (`executor::gpu::mersenne`) runs one squaring as `4 log2 n + 5` dispatches. On
paper the butterflies are about 93% of the field multiplies, but the measured time per squaring is far
above what those multiplies cost at the field probe's peak rates. This note splits the time with a new
example, `dispatch_probe`, and measures one change it pointed to: a larger batch per submission.

## Method

`megamath/examples/dispatch_probe.rs` replays the engine's exact schedule (the same dispatches in the
same order, the same grids, buffer sizes and binding types, the same batching and waits) with stand-in
kernels, next to the real engine:

| Variant | What each dispatch does |
|---|---|
| `real` | the engine itself (`MersenneEngine::square_async`) |
| `memory` | the same global-memory reads and writes as the real stage, values passed through, no field arithmetic |
| `empty` | the same grid and bindings, every thread returns at once (bindings kept live behind a condition that is never true) |
| `tiny` | as `empty`, but one workgroup per dispatch: launch and barrier cost only |

Each figure is the median of 5 runs of 5,000 squarings, the variants interleaved, after a warm-up.

```
cargo run --release -p megamath --example dispatch_probe -- 216091 756839 2976221
PROBE_BATCH=252 cargo run --release -p megamath --example dispatch_probe -- 756839   # stand-ins only
```

`PROBE_BATCH` sets the squarings per submission of the stand-in schedules only; the real engine keeps
its own.

Hardware: RTX 4070 Laptop (NVIDIA 615.71.09, Ubuntu 26.04, Vulkan) and RX 6700 XT (Windows driver
32.0.21045.16010, Windows 11, Vulkan). All figures except the batch sweep below are from this branch,
on top of the wgpu trunk pin of #64.

## The change: up to `2^23 / n` squarings per submission

The engine submitted at most `2^20 / n` squarings at a time: 128 at n = 2^13, 32 at 2^15 and 8 at
2^17, so mid-size transforms paid for more submit-and-wait round trips per squaring. It now submits up
to `2^23 / n`. The cap of 16,384 dispatches per submission is unchanged, so this gives 287 squarings at
2^13, 252 at 2^15, 64 at 2^17 and still one at 2^23 (2^18 to 2^22 go from 4, 2, 1, 1, 1 to 32, 16, 8,
4, 2). On the RTX 4070 Laptop a submission now takes about 25 to 60 ms at the sizes measured.

Real engine, three runs each, the original and changed builds alternating, µs per squaring:

| GPU | Exponent | Before | After | Median change |
|---|---|---|---|---|
| RTX 4070 Laptop | M216091 (n = 2^13, batch 128 to 287) | 149.3, 141.2, 150.9 | 141.9, 146.1, 144.3 | within noise |
| RTX 4070 Laptop | M756839 (n = 2^15, batch 32 to 252) | 220.0, 230.8, 223.6 | 199.3, 186.9, 186.2 | 223.6 to 186.9 (-16%) |
| RTX 4070 Laptop | M2976221 (n = 2^17, batch 8 to 64) | 526.2, 520.7, 529.5 | 433.7, 411.9, 400.0 | 526.2 to 411.9 (-22%) |
| RX 6700 XT | M216091 | 157.3, 154.2, 152.7 | 150.1, 147.9, 155.3 | within noise |
| RX 6700 XT | M756839 | 258.8, 243.1, 236.5 | 239.2, 243.8, 246.3 | within noise |
| RX 6700 XT | M2976221 | 635.1, 622.0, 640.2 | 591.1, 596.2, 591.4 | 635.1 to 591.4 (-7%) |

Where a change is given, every changed run beat every original run. The same A/B on the engine branch
before it was rebased onto #64 agreed: on the RTX 4070 Laptop M756839 230.0 to 194.0 µs and M2976221
544.5 to 442.0 µs, M216091 unchanged; on the RX 6700 XT M216091 and M756839 unchanged. Sizes from 2^18
to 2^22 points were not measured.

## Where the time goes

The stand-ins next to the changed engine (same batch for all four), median of three runs, µs per
squaring:

| GPU | Exponent | real | memory | empty | tiny |
|---|---|---|---|---|---|
| RTX 4070 Laptop | M216091 | 144.3 | 137.3 | 101.1 | 98.9 |
| RTX 4070 Laptop | M756839 | 186.9 | 184.4 | 112.8 | 109.9 |
| RTX 4070 Laptop | M2976221 | 411.9 | 478.2 | 168.6 | 136.2 |
| RX 6700 XT | M216091 | 150.1 | 144.6 | 115.2 | 125.0 |
| RX 6700 XT | M756839 | 243.8 | 228.9 | 140.9 | 130.8 |
| RX 6700 XT | M2976221 | 591.4 | 631.0 | 198.4 | 203.2 |

Read as a split on the RTX 4070 Laptop:

- **Dispatch overhead** (`tiny`): about 69% of a squaring at M216091 and 59% at M756839, about 1.7 µs a
  dispatch even when it does nothing. At M2976221 it is about a third.
- **Memory passes** (`memory` minus `empty`): about a quarter at M216091 and 38% at M756839. At
  M2976221 the memory stand-in ran slower than the real engine, so it overstates the memory cost
  there; the real squaring is then nearly all memory traffic and dispatch overhead.
- **Arithmetic** the memory traffic does not hide (`real` minus `memory`): a few percent at most, and
  smaller than the run-to-run spread; nothing at M2976221.

The RX 6700 XT is similar but noisier (it was in desktop use: `empty` and `tiny` ranged by up to 50 µs
between runs), with dispatch overhead around 2 µs a dispatch.

## Batch sweep (stand-ins, engine branch before the rebase)

This is what pointed at the batch. The `tiny` cost per dispatch on the RTX 4070 Laptop was higher at
n = 2^15 than at 2^13, which a kernel that does nothing should not show. The stand-ins at M756839 with
other batch sizes, µs per squaring:

| Squarings per submission | memory | empty | tiny |
|---|---|---|---|
| 32 (the engine's old value) | 214.4 | 142.0 | 134.5 |
| 128 | 186.8 | 121.3 | 117.2 |
| 252 (the 16,384-dispatch cap) | 182.8 | 115.5 | 113.9 |

## Conclusions

- Up to n = 2^15 most of a squaring is per-dispatch overhead on both GPUs. Fewer, fused dispatches
  (several butterfly stages per dispatch in workgroup memory, the square fused into the transform's
  tail, the load and unweighting folded into the first and last stages) are the main target.
- From about 2^17 the memory passes dominate. Real-input packing would halve them, and doing several
  stages per pass in workgroup memory cuts them as well as the dispatches.
- Cutting multiplies (radix-4 butterflies, skipping multiplies by 1) can save at most the few percent
  the arithmetic now shows, until the dispatch count and memory passes are down.
- Untested: Intel, Apple and software adapters, other drivers, DX12 and Metal, and transforms of 2^18
  to 2^22 points.
