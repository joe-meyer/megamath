# Mersenne engine: one access a point (2026-12-19)

The field vectors and twiddle tables were declared as arrays of words (`array<u32>` for GF(M31^2),
`array<u64>`, or pairs of `u32` without `SHADER_INT64`, for GF(M61^2)), so reading a point took two
accesses, re and then im, and so did writing it. The tail, the head passes and the two-field first
passes now declare them as arrays of points (`vec2<u32>`; `vec2<u64>`, or `vec4<u32>` in the emulated
form) and read or write a point in one access (`ld31`, `st31`, `ld61`, `st61`). The bytes in the
buffers and the arithmetic are unchanged, so the words are unchanged, bit for bit. The stages that work
a word at a time (`Load`, `Carry1`, `Dft3`, `Dft3Carry`) are left as they were.

## Why

A throwaway probe timed one memory-only pass (every point of both field vectors read once and written
back in place, no arithmetic) by access pattern. RTX 4070 Laptop GPU (32 MB of L2), NVIDIA 620.73.04,
Vulkan; GB/s counts the bytes read and written:

| Points (field data) | Two accesses a point (as the engine was) | One access a point |
|---|---|---|
| 2^19 (12.6 MB, fits in L2) | 920 | 1,576 |
| 2^20 (25 MB) | 536 | 594 (bimodal, up to 1,151) |
| 2^21 (50 MB, from DRAM) | 231 | 232 |

That is the head passes' tile shape at `lo = 9`, `m = 5`, 256 invocations, one workgroup a field tile,
through workgroup memory, as the engine runs it. With one access a point the workgroup size and the
trip through workgroup memory stopped mattering at 2^19 points; at 2^20 points only the variants that
skip workgroup memory stayed in L2 (about 1,500 GB/s). The real passes gain far less
than this (below): they spend 1.3 to 1.6 times their memory traffic's time on arithmetic, twiddle reads
and barriers, so the second access was a small part of what they wait on.

## Speed

RTX 4070 Laptop GPU (NVIDIA 620.73.04, Vulkan, Linux). `dispatch_probe`, 1,000 squarings, the previous
commit's binary and this one alternating, three rounds each, median, µs a squaring (every round of this
commit was faster than every round of the previous one):

| p | words | before | after | |
|---|---|---|---|---|
| 4,500,007 | 2^17 | 72.0 | 69.8 | -3.1% |
| 13,466,917 | 3 * 2^17 | 206.9 | 201.4 | -2.7% |
| 37,156,667 | 2^20 | 514.7 | 504.7 | -1.9% |
| 72,000,007 | 2^21 | 1,159.0 | 1,134.5 | -2.1% |

By stage (GPU timestamps, µs, before and after):

| Stage | 4.5M | 13.5M | 37M | 72M |
|---|---|---|---|---|
| first pass (`DifLoad`, `DifLoad24`; `Load` at 13.5M) | 16.2 to 15.5 | 15.0 to 15.0 | 80.3 to 75.4 | 214.0 to 212.0 |
| `Dif` | - | 33.5 to 31.9 | 59.7 to 58.6 | 120.4 to 118.6 |
| tail | 33.1 to 32.5 | 78.9 to 76.6 | 190.6 to 184.5 | 368.5 to 358.4 |
| `Dit` | - | 36.1 to 34.7 | 60.8 to 61.2 | 117.2 to 119.9 |
| last pass (`DitCarry24`; `Dft3Carry` at 13.5M) | 24.0 to 23.1 | 40.7 to 40.7 | 117.0 to 117.6 | 256.6 to 252.6 |

`Dit` got slightly slower at 37M and 72M (+0.7%, +2.3%); the cause was not looked into.

## Correctness

- `naga` validates every stage's source in both `Int64Mode` forms (`kernel::mersenne` unit tests, 19
  passed).
- `mersenne_engine` on the RTX 4070 Laptop, with `--include-ignored`: 32 passed, 0 failed (both
  `Int64Mode` forms against the CPU twin, word for word, including `large_lengths_match_the_cpu_twin`
  up to 2^24 words and `three_row_transforms_match_the_cpu_twin_at_millions_of_words`).
- Full suite on the RTX 4070 Laptop (Vulkan, Linux): 481 passed, 0 failed, 8 ignored; the 4 ignored
  `mersenne_engine` tests then passed on their own.
- RX 6700 XT (driver 32.0.21045.16010, Vulkan, Windows 11): the whole `mersenne_engine` suite, 28
  passed, 0 failed, 4 ignored (tests only, no benchmarks).
- `engines.html` (23 runs, none failed, emulated 64-bit) and `rust.html` passed in Chromium 156 on
  Windows 11. The browser runs the emulated form, so it ran the changed tail and head passes with
  `vec4<u32>` points; the two-field first passes do not fit a browser's default 16 KiB of workgroup
  memory, so it did not run those.

## Not tested

Only an NVIDIA GPU has run the benchmarks; an AMD GPU ran the engine's tests. Other AMD cards, Intel
and Apple GPUs and software rasterisers were not tested: a device where two narrow accesses already cost the same as one wide one
gains nothing, and one where a 16-byte access is split could lose a little. Three-row transforms of
`3 * 2^20` words and more, and lengths above `2^21` words, were not timed.
