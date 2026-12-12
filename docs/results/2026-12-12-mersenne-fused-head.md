# Mersenne engine: the large-stride stages in tile passes (2026-12-12)

After the tail moved into workgroup memory (`2026-12-12-mersenne-fused-tail.md`), a squaring was
`2 (log2 n - 10) + 4` dispatches: the `log2 n - 10` butterfly stages of half-size `2^10` and up, on
each side of the tail, were still one dispatch and one full memory pass each. At M2976221 that was
18 dispatches, and the squaring was mostly memory traffic.

## Step 1: the head passes

A run of `m` consecutive stages of half-size `2^lo` to `2^(lo + m - 1)` only combines points that
agree outside index bits `lo .. lo + m`. Those stages now run as one dispatch, a head pass
(`Stage::Dif`, `Stage::Dit`, scheduled by `kernel::mersenne::head_passes`): each workgroup loads a
tile of `2^m` rows at stride `2^lo`, each row `2^(10 - m)` consecutive points, into the same 16 KiB
workgroup tile the tail uses, runs the `m` stages with a barrier between them, and writes the tile
back once. A row is at least 8 points (a whole 128-byte line of GF(M61^2)), so a pass runs at most
7 stages. The forward passes run top stages first; the inverse passes run the same tiles in reverse.
The butterflies, twiddles and order within each field are those of the separate stages, so the
words after every squaring are unchanged.

A squaring is now `2 ceil((log2 n - 10) / 7) + 4` dispatches: 6 up to n = 2^17 (instead of 10 at
2^13, 14 at 2^15, 18 at 2^17), 8 from 2^18 to 2^23 (instead of 20 at 2^18), and still 4 when
n <= 1024. `dispatch_probe`'s stand-ins follow the new schedule.

### Measurements

RTX 4070 Laptop, NVIDIA 615.71.09, Ubuntu 26.04, Vulkan. `dispatch_probe` from each build (before:
`main` with the fused tail; after: this change), three runs each alternating, each run the median of
5 timings of 5,000 squarings:

```
cargo run --release -p megamath --example dispatch_probe -- 216091 756839 2976221 6972593
```

Real engine, µs per squaring:

| Exponent | Before (3 runs) | After (3 runs) | Medians |
|---|---|---|---|
| M216091 (n = 2^13) | 57.8, 62.6, 62.5 | 58.6, 58.4, 58.0 | 62.5 to 58.4 (-7%) |
| M756839 (n = 2^15) | 91.9, 95.3, 95.2 | 74.7, 84.6, 79.0 | 95.2 to 79.0 (-17%) |
| M2976221 (n = 2^17) | 295.7, 288.0, 300.5 | 239.1, 253.6, 240.1 | 295.7 to 240.1 (-19%) |
| M6972593 (n = 2^18) | 557.8, 546.3, 547.6 | 481.2, 482.7, 481.9 | 547.6 to 481.9 (-12%) |

At M216091 the first run before the change (57.8) was as fast as every run after it; at the other
three exponents every run after the change beat every run before it.

The stand-ins (medians of the three runs, µs per squaring; each build replays its own schedule):

| Exponent | Build | real | memory | empty | tiny |
|---|---|---|---|---|---|
| M216091 | before | 62.5 | 54.0 | 22.9 | 22.9 |
| M216091 | after | 58.4 | 48.1 | 14.7 | 14.6 |
| M756839 | before | 95.2 | 91.4 | 31.9 | 29.8 |
| M756839 | after | 79.0 | 68.9 | 18.6 | 18.1 |
| M2976221 | before | 295.7 | 282.0 | 64.7 | 48.2 |
| M2976221 | after | 240.1 | 229.6 | 20.0 | 17.0 |
| M6972593 | before | 547.6 | 524.7 | 81.4 | 52.1 |
| M6972593 | after | 481.9 | 455.4 | 28.9 | 22.3 |

Dispatch overhead (`tiny`) is now under a quarter of a squaring at M756839 and under a tenth at
M2976221 and above; what remains is the memory passes (`memory` minus `empty`) and the arithmetic.

The engine's tests (`mersenne_engine` and `mersenne_cpu`, ignored tests included: two squarings at
2^18, 2^20 and 2^23 points against the CPU twin) and the whole workspace suite passed on this GPU.

## Step 2: no zero-fill for the tile stages

WGSL zero-fills workgroup memory before a shader runs, and wgpu does it by default. The head passes
and the tail store every tile element before reading it, so their pipelines are now compiled
without the fill (`Program::compile_with_async`, `Stage::writes_workgroup_memory_first`), as the
huge multiply's tile stages are (`2026-12-12-hugemul-fused.md`, step 4). `dispatch_probe`'s tile
stand-ins skip it too.

### Measurements

`dispatch_probe` from each build (before: step 1; after: this change), three runs each alternating,
same command and settings as above. Real engine, µs per squaring.

RX 6700 XT, AMD driver 32.0.21045.16010, Windows 11, Vulkan:

| Exponent | Before (3 runs) | After (3 runs) | Medians |
|---|---|---|---|
| M216091 (n = 2^13) | 113.5, 114.4, 113.9 | 74.1, 73.0, 73.2 | 113.9 to 73.2 (-36%) |
| M756839 (n = 2^15) | 152.9, 152.8, 153.4 | 102.9, 100.0, 99.8 | 152.9 to 100.0 (-35%) |
| M2976221 (n = 2^17) | 518.3, 518.3, 519.9 | 364.2, 358.0, 354.8 | 518.3 to 358.0 (-31%) |
| M6972593 (n = 2^18) | 1412.7, 1419.9, 1409.7 | 864.6, 858.7, 856.9 | 1412.7 to 858.7 (-39%) |

Every run after the change beat every run before it.

RTX 4070 Laptop, as above:

| Exponent | Before (3 runs) | After (3 runs) | Medians |
|---|---|---|---|
| M216091 (n = 2^13) | 55.1, 58.0, 58.1 | 57.5, 58.0, 58.0 | 58.0 to 58.0 |
| M756839 (n = 2^15) | 74.9, 84.5, 79.1 | 74.7, 78.5, 79.3 | 79.1 to 78.5 |
| M2976221 (n = 2^17) | 247.7, 243.7, 251.6 | 235.2, 234.9, 247.2 | 247.7 to 235.2 (-5%) |
| M6972593 (n = 2^18) | 479.9, 484.6, 481.3 | 482.8, 479.1, 478.9 | 481.3 to 479.1 |

On the RTX 4070 the change is within the noise except perhaps at M2976221, where the ranges overlap.

The stand-ins on the RX 6700 XT (medians of three runs, µs per squaring; before: step 1's probe,
whose tile stand-ins zero-fill; after: this change's probe, a separate set of three runs, so its
`real` differs slightly from the table above):

| Exponent | Build | real | memory | empty | tiny |
|---|---|---|---|---|---|
| M216091 | before | 113.9 | 96.8 | 54.3 | 53.6 |
| M216091 | after | 78.0 | 55.3 | 9.9 | 18.5 |
| M756839 | before | 152.9 | 133.7 | 69.0 | 54.4 |
| M756839 | after | 103.5 | 74.5 | 10.4 | 19.5 |
| M2976221 | before | 518.3 | 520.5 | 227.9 | 57.6 |
| M2976221 | after | 355.5 | 278.0 | 13.6 | 14.6 |
| M6972593 | before | 1412.7 | 1563.5 | 667.5 | 91.3 |
| M6972593 | after | 859.5 | 764.5 | 23.7 | 26.3 |

With the fill, the `empty` schedule (whose tile workgroups return at once) took 228 µs a squaring at
2^17 and 668 µs at 2^18, over 40% of the `memory` stand-in's time: on this GPU the fill was a large
part of every tile stage. Without it,
dispatch overhead is a few percent of a squaring from 2^17 up, and the squaring is memory traffic
and arithmetic, as on the RTX 4070 (which is about 1.5 times faster at 2^17 and 1.8 times at 2^18).

The engine's tests (`mersenne_engine` and `mersenne_cpu`, ignored tests included) passed on both
GPUs with this change. Not measured: step 1 on the RX 6700 XT against the fused tail, and every
other GPU.
