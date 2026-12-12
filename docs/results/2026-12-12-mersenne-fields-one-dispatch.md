# Mersenne engine: both fields in one dispatch (2026-12-12)

The next change, the transform's tail in workgroup memory, is in `2026-12-12-mersenne-fused-tail.md`.

`docs/results/2026-12-12-mersenne-dispatch-probe.md` found that up to n = 2^15 most of a squaring is
per-dispatch overhead, about 1.7 µs a dispatch on the RTX 4070 Laptop even when the dispatch does
nothing. The engine ran every butterfly stage and the square twice, once in GF(M31^2) and once in
GF(M61^2), with identical grids: `4 log2 n + 5` dispatches a squaring.

## The change

Each butterfly stage and the square are now one dispatch over both fields: the first half of the
invocations works in GF(M31^2), the second half in GF(M61^2) (`Stage::{Dif, Square, Dit}` replace
the six per-field stages). The half is `n / 2` or `n` invocations, a multiple of the workgroup size
from n = 512, so every workgroup works in one field and the branch never splits a workgroup. The
field arithmetic, the memory traffic and the order of operations within each field are unchanged,
so the words after every squaring are the same as before (the engine tests compare them with the CPU
twin word for word).

A squaring is now `2 log2 n + 4` dispatches: 30 instead of 57 at n = 2^13, 34 instead of 65 at 2^15,
38 instead of 73 at 2^17. With the same cap of 16,384 dispatches per submission, the batch at 2^13
grows from 287 to 546 squarings and at 2^15 from 252 to 256 (2^17 stays at 64); the effect of the
larger batch at 2^13 was not measured separately.

## Measurements

RTX 4070 Laptop, NVIDIA 615.71.09, Ubuntu 26.04, Vulkan. `dispatch_probe` from each build (before:
the engine with the `2^23 / n` batch cap; after: this change), three runs each alternating, each run
the median of 5 timings of 5,000 squarings:

```
cargo run --release -p megamath --example dispatch_probe -- 216091 756839 2976221
```

Real engine, µs per squaring:

| Exponent | Before (3 runs) | After (3 runs) | Medians |
|---|---|---|---|
| M216091 (n = 2^13) | 146.3, 147.0, 142.1 | 89.7, 88.3, 88.3 | 146.3 to 88.3 (-40%) |
| M756839 (n = 2^15) | 187.5, 187.8, 200.6 | 133.0, 134.1, 133.0 | 187.8 to 133.0 (-29%) |
| M2976221 (n = 2^17) | 419.9, 410.6, 438.8 | 343.9, 350.5, 336.4 | 419.9 to 343.9 (-18%) |

Every run after the change beat every run before it.

The stand-ins (medians of the three runs, µs per squaring; each build's stand-ins replay its own
schedule):

| Exponent | Build | real | memory | empty | tiny |
|---|---|---|---|---|---|
| M216091 | before | 146.3 | 137.1 | 100.9 | 98.5 |
| M216091 | after | 88.3 | 79.0 | 54.9 | 54.8 |
| M756839 | before | 187.8 | 183.7 | 112.7 | 109.7 |
| M756839 | after | 133.0 | 127.1 | 68.3 | 65.8 |
| M2976221 | before | 419.9 | 479.3 | 166.7 | 135.9 |
| M2976221 | after | 343.9 | 384.0 | 120.9 | 90.9 |

Each dispatch removed saved about 1.8 µs at n = 2^15 (54.8 µs for 31 dispatches), close to the
`tiny` cost per dispatch. At n = 2^17 the saving (76 µs for 35 dispatches, about 2.2 µs each) is
larger than the `tiny` cost: the memory stand-in also got faster there (479 to 384 µs), so the
merged dispatches seem to overlap the two fields' memory traffic better.

After the change, at M756839, dispatch overhead (`tiny`) is still about half of a squaring and the
memory passes (`memory` minus `empty`) about 44%; the arithmetic the memory traffic does not hide
(`real` minus `memory`) is a few percent. Doing several butterfly stages per dispatch in workgroup
memory remains the next target, and it cuts both.

Not measured: the RX 6700 XT and every other GPU, and transforms of 2^18 to 2^23 points (correctness
at 2^18, 2^20 and 2^23 points is covered by the engine's ignored test, which passed).
