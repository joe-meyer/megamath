# Mersenne engine: carry pass 1 folded into the last inverse pass (2026-12-13)

After the word load moved into the first head pass (`2026-12-13-mersenne-fused-carry.md`), each
squaring still wrote both fields at the end of the last inverse pass and read them straight back in
`Carry1`, which turns them into words. That round trip is one full write and one full read of both
field vectors (24 bytes a point) per squaring. It is now gone: the last inverse pass runs carry pass 1
itself.

## Why it needs both fields in one workgroup

`Carry1` combines the GF(M31^2) and GF(M61^2) values of the same point (the CRT). The head passes
run each field in its own workgroup, with a tile of 1,024 points in workgroup memory: 8 KiB in
GF(M31^2), 16 KiB in GF(M61^2). To carry in the pass, one workgroup must hold both fields' results
for the same tile, which is 24 KiB. WebGPU only guarantees 16 KiB (the limit these tiles were sized
for), so there are two forms:

- **`Stage::DitCarry24`**, where the device allows 24 KiB and 512 invocations: both tiles in
  workgroup memory, 256 invocations in each field running the pass in parallel, then carry pass 1 of
  each 16-word chunk from both tiles. `Gpu::open` and `Gpu::open_async` now request the adapter's
  compute workgroup limits (memory, invocations, width) where they exceed the defaults, so the engine
  can see them. The RTX 4070 Laptop and RX 6700 XT allow it natively, and Chrome 156 on Windows
  offers 32 KiB and 1,024 invocations.
- **`Stage::DitCarry`**, the fallback: the two fields one after the other in the same 16 KiB tile,
  each chunk's GF(M31^2) points kept in registers while GF(M61^2) uses the tile. It runs one
  workgroup per tile, half as many as two separate field passes, so it only pays when there are
  enough tiles: the engine uses it from 128 tiles per field (`2^18` words) and keeps the separate
  `Dit` and `Carry1` below. On the RTX 4070 Laptop it was 2% to 4% faster than #79 from `2^18` words
  up (8% at p 140,000,023) and up to 3% slower at `2^17` words (three rounds each).

A squaring is now 3 dispatches up to `2^17` words and 5 up to `2^24` (was 4 and 6), plus the one
`Carry2` per submitted batch. Up to `2^11` words, where there are no head passes, nothing changes.

## Correctness

- Carry pass 1 in both new passes runs the same per-word steps as `Carry1`, so the words and carries
  are the same, word for word: the engine tests compare against the CPU twin and `num-bigint`, one
  long run against many short runs, and the emulated form against the native one.
- `the_default_limit_passes_match_the_cpu_twin` opens a second device on the same adapter with
  WebGPU's default limits, so the engine takes the fallbacks (`Dit` + `Carry1` at `2^12` and `2^13`
  words, `DitCarry` at `2^18`), and checks narrow and wide words in both `Int64Mode` forms against the
  CPU twin.
- The large-length test matches the full-length reference at all eight sizes up to `2^24` words.

Tested: the engine tests on an RTX 4070 Laptop (driver 620.73.04, Vulkan, Linux), a Radeon 780M
(RADV, Mesa 26.2.4, Linux) and an RX 6700 XT (Vulkan, Windows); the large-length test and the whole workspace suite on the RTX 4070 Laptop;
`engines.html?big=1` and `rust.html` in Chrome 156 on Windows (WebGPU, the RX 6700 XT, emulated
form, `DitCarry24`). Not tested: Intel, Apple, software rasterisers, and a browser or adapter with
only 16 KiB (the fallback ran only on a native device opened with the default limits).

## Performance

`dispatch_probe`, real time per squaring, #79 and this change alternating, three rounds, on an
RTX 4070 Laptop (driver 620.73.04, Vulkan, Linux); median and the three runs:

| Exponent | Words | #79 | This change | Change |
|---|---|---|---|---|
| M216091 | 2^13 | 53.6 (53.3, 53.6, 53.6) µs | 49.6 (49.6, 49.8, 49.6) µs | −7% |
| M756839 | 2^15 | 63.5 (63.5, 63.5, 63.1) µs | 60.3 (56.6, 60.3, 61.8) µs | −5% |
| p 1,257,787 | 2^16 | 79.3 (79.0, 79.3, 79.9) µs | 76.3 (74.7, 77.9, 76.3) µs | −4% |
| M2976221 | 2^17 | 143.8 (150.7, 143.8, 142.1) µs | 139.7 (138.9, 139.7, 155.4) µs | −3% |
| p 4,500,007 (64-bit words) | 2^17 | 146.0 (152.4, 146.0, 146.0) µs | 148.3 (135.0, 148.3, 148.5) µs | within noise |
| p 6,000,001 | 2^18 | 291.6 (291.6, 292.0, 289.8) µs | 278.5 (278.5, 278.3, 279.2) µs | −4% |
| p 12,000,007 | 2^19 | 528.1 (519.6, 532.6, 528.1) µs | 498.8 (498.8, 498.4, 498.9) µs | −6% |
| p 40,000,003 | 2^21 | 2058 (2036, 2073, 2058) µs | 1991 (1984, 1991, 1998) µs | −3% |
| p 140,000,023 (64-bit words) | 2^22 | 4807 (4807, 4794, 4819) µs | 4575 (4685, 4460, 4575) µs | −5% |

A whole checked M1257787 (`mersenne_prp 1257787 --engine`, alternating, two runs each): 101 and
100 s before, 97 and 97 s after.

The gain is smaller than the traffic removed. `dispatch_probe`'s memory stand-in, which now models
the folded pass, drops by 11% at p 140,000,023 (4500 to 4017–4054 µs), the real engine by 5%. The
cause is not known yet. It is not the final carry pass running on 128 of the 512 invocations, nor
occupancy (both tried, below); timing each dispatch would show which pass is furthest above its
memory floor.

### Radeon 780M

The same probe on the laptop's Radeon 780M (RDNA3 integrated GPU, RADV, Mesa 26.2.4, Linux), which
shares the laptop's system memory. `PROBE_SQUARINGS=500` for the first three, `100` for
p 12,000,007; #79 and this change alternating, two rounds:

| Exponent | Words | #79 | This change | Change |
|---|---|---|---|---|
| M216091 | 2^13 | 87.1, 87.4 µs | 83.9, 83.8 µs | −4% |
| p 1,257,787 | 2^16 | 347.4, 346.5 µs | 318.0, 318.0 µs | −8% |
| p 4,500,007 (64-bit words) | 2^17 | 785.9, 786.7 µs | 548.2, 547.8 µs | −30% |
| p 12,000,007 | 2^19 | 4783, 4784 µs | 2342, 2340 µs | −51% |

The gain is far larger than on the RTX 4070, and at p 12,000,007 larger than the bytes removed alone
would explain. A likely reason, not measured separately: the 780M has much less memory bandwidth, and
the separate `Carry1` it replaces reads both fields one invocation a 16-word chunk, a strided access
that suits it badly.

### RX 6700 XT

The same probe on an RX 6700 XT (driver 32.0.21045.16010, Vulkan, Windows 11), default
`PROBE_SQUARINGS` for the first three, `300` for p 12,000,007; #79 and this change alternating, two
rounds:

| Exponent | Words | #79 | This change | Change |
|---|---|---|---|---|
| M216091 | 2^13 | 67.3, 67.9 µs | 60.9, 62.6 µs | −9% |
| p 1,257,787 | 2^16 | 96.4, 95.2 µs | 89.2, 89.5 µs | −7% |
| p 4,500,007 (64-bit words) | 2^17 | 199.4, 197.4 µs | 197.5, 198.3 µs | none |
| p 12,000,007 | 2^19 | 939.3, 936.4 µs | 834.0, 832.7 µs | −11% |

### Occupancy

Register and workgroup-memory use per pass, as the drivers report them
(VK_KHR_pipeline_executable_properties), give the RTX 4070 Laptop's theoretical occupancy (65,536
registers, 48 warps and up to 100 KiB of shared memory a multiprocessor):

| Pass | Registers | Workgroup memory | Workgroups a multiprocessor | Occupancy |
|---|---|---|---|---|
| `Dif`, `Tail`, `Dit` (256 invocations) | 38–40 | 16 KiB | 5 | 83% |
| `DitCarry24` (512 invocations) | 40 | 24 KiB | 3 | 100% |
| `DitCarry` (256 invocations) | 58 | 16 KiB | 4 | 67% |

So `DitCarry24` is not short of occupancy. A copy padded to 40 KiB of workgroup memory (which also
went to 64 registers), held at 67%, was 1–2% slower at `2^19` and `2^22` words: occupancy matters a
little here, and does not explain the gap between the traffic removed and the time saved.

A variant that spread the final carry pass over all 512 invocations (four a chunk, the carry passed
along in four rounds, the same words) took 55–56 registers, which lowers `DitCarry24` to 67%, and
was within noise of this change on the RTX 4070, 0.5–1% slower on the Radeon 780M and 2–3.5% faster
on the RX 6700 XT up to `2^17` words. It was added next: `2026-12-13-mersenne-parallel-carry.md`.

Not measured on Intel or Apple GPUs, or in a browser.
