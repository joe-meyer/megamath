# Mersenne engine: the transform's tail in workgroup memory (2026-12-12)

After both fields moved into one dispatch per stage (`2026-12-12-mersenne-fields-one-dispatch.md`),
a squaring was `2 log2 n + 4` dispatches, each butterfly stage a full pass over both field vectors
in global memory. At M756839 the per-dispatch overhead was still about half of a squaring and the
memory passes about 44%.

## The change

The decimation-in-frequency stages of half-size below `2^b`, the pointwise square and the
decimation-in-time stages of half-size below `2^b` only combine points inside aligned blocks of `2^b`
consecutive points. They now run as one dispatch, `Stage::Tail`: each workgroup loads one block of
one field into workgroup memory, runs those `b` forward stages, squares, runs the `b` inverse stages
with a barrier between stages, and writes the block back once. `b = min(10, log2 n)`: 1,024
GF(M61^2) points are 16 KiB, the default workgroup memory limit, so every adapter runs it. Both
fields share one `u32` tile (the limit counts every declared workgroup array). The stages of larger
half-size stay one dispatch each. The butterflies, twiddles and order within each field are those of
the separate stages, so the words after every squaring are unchanged.

A squaring is now `2 (log2 n - b) + 4` dispatches: 10 instead of 30 at n = 2^13, 14 instead of 34 at
2^15, 18 instead of 38 at 2^17, and 4 when n <= 1024. `Stage::Tail` replaces `Stage::Square`. The
batch per submission stays `2^23 / n` squarings (the 16,384-dispatch cap no longer binds at these
sizes: 2^13 goes from 546 to 1,024 squarings, 2^15 stays 256, 2^17 stays 64; the effect of the
larger batch at 2^13 was not measured separately).

## Measurements

RTX 4070 Laptop, NVIDIA 615.71.09, Ubuntu 26.04, Vulkan. `dispatch_probe` from each build (before:
`main` with both fields per dispatch; after: this change), three runs each alternating, each run the
median of 5 timings of 5,000 squarings:

```
cargo run --release -p megamath --example dispatch_probe -- 216091 756839 2976221
```

Real engine, µs per squaring:

| Exponent | Before (3 runs) | After (3 runs) | Medians |
|---|---|---|---|
| M216091 (n = 2^13) | 89.3, 87.9, 88.3 | 59.0, 60.2, 58.8 | 88.3 to 59.0 (-33%) |
| M756839 (n = 2^15) | 136.0, 132.7, 132.7 | 90.5, 91.9, 92.2 | 132.7 to 91.9 (-31%) |
| M2976221 (n = 2^17) | 349.3, 353.2, 347.2 | 286.9, 290.2, 284.0 | 349.3 to 286.9 (-18%) |

Every run after the change beat every run before it.

The stand-ins (medians of the three runs, µs per squaring; each build replays its own schedule, the
tail's stand-in with the same tile traffic and barriers as the real tail):

| Exponent | Build | real | memory | empty | tiny |
|---|---|---|---|---|---|
| M216091 | before | 88.3 | 78.7 | 54.3 | 53.4 |
| M216091 | after | 59.0 | 50.3 | 19.8 | 19.7 |
| M756839 | before | 132.7 | 125.8 | 67.5 | 64.3 |
| M756839 | after | 91.9 | 86.1 | 37.8 | 30.2 |
| M2976221 | before | 349.3 | 348.3 | 122.0 | 90.5 |
| M2976221 | after | 286.9 | 293.5 | 63.8 | 47.4 |

After the change, at M756839, dispatch overhead (`tiny`) is about a third of a squaring and the
memory passes (`memory` minus `empty`) about half; at M2976221 the squaring is mostly memory traffic
(the memory stand-in is again slower than the real engine there). What remains is the
`log2 n - 10` large-stride stages on each side of the tail (5 at 2^15, 7 at 2^17), each still a
dispatch and a full memory pass: fusing those in groups of strided columns is the next step.

Not measured: the RX 6700 XT and every other GPU, and transforms of 2^18 to 2^23 points (correctness
at 2^18, 2^20 and 2^23 points is covered by the engine's ignored test, which passed).
