# Mersenne engine: the first passes multiply out `a^2` and `a^3` (2026-12-19)

The two-field first passes (`Stage::DifLoad24`, the forward pass, and `Stage::DitCarry24`, the inverse
pass and carry pass 1) read three twiddles for each radix-4 group of two butterfly stages: `a`, `a^2`
and `a^3`. They now read `a` and multiply out the other two. `Stage::DifLoad24` always does (it exists
from `2^21` words, `2^20` points); `Stage::DitCarry24` does from `2^21` points (`2^22` words,
`DERIVE_POWERS_MIN_LOG2M`), by a flag in its parameter block (`derive`), so one shader serves both. The
products are exact in the fields, so the words are unchanged, bit for bit. Every other head pass reads
all three, as before.

## Why the first pass's twiddles are slow

The first pass (`lo + m = log2m`) reads the powers table `2^(m - s)` entries apart at stage `s`, and
the 32 invocations of a warp are 32 consecutive columns. So at 72,000,007 a warp's read of one
twiddle touches up to 32 sectors where a dense table would touch 8. A throwaway experiment masked the
table index to 1,023 (the twiddles then come from cache; the results are wrong, so it is a timing
bound only):

| Stage, 72,000,007 | Real | Twiddles from cache |
|---|---|---|
| `DifLoad24` | 241.9 | 184.9 |
| `DitCarry24` | 254.0 | 229.2 |
| a squaring | 1,132 | about 1,040 |

(µs, RTX 4070 Laptop, NVIDIA 620.73.04, Vulkan, `dispatch_probe` with 100 squarings.) The memory
stand-in of `dispatch_probe` is therefore not a floor for these stages: `DifLoad24` ran at 0.72 of it.

The same experiment inside a prototype of the fused pass (inverse transform, carry and the next
forward pass in one 512-invocation kernel, not committed) showed it too: the inverse half took 188 µs
and 156 with cached twiddles, the forward half 186 and 140. Putting both fields in one workgroup costs
nothing by itself: the M31 half alone (84.7 µs), the M61 half alone (149.9) and both (188.1) add up
over the copy-only kernel (48.5), and 16 KiB of extra workgroup memory, which lowers the resident
workgroups from 3 to 2 an SM, slowed it by 7.5%.

## What did not work

A dense table for the first pass, as `Stage::DifLoad` was once tried with (`head_twiddles`'
layout, the first pass's own copy of stages 1 to `m - k`, in the same buffer after the tails' table):
slower for every `k`. Stage `DifLoad24` at 72,000,007, µs (squaring in brackets): powers only 242.2
(1,114), dense stages 1 to `m - 3` 249.4 (1,134), to `m - 2` 264.2 (1,170), to `m - 1` 281.1 (1,200),
all stages 281.2 (1,203). The table's bytes cost more than the scattered reads they replace. That
matches `2026-12-14-mersenne-head-twiddles.md`.

Multiplying in every first pass is not better either. Plain `Stage::DifLoad` and `Stage::DitCarry`
(under `2^21` words) got 1.4% (13,466,917) and 2.0% (37,156,667) slower, and `Stage::DitCarry24` at 72,000,007 got
about 1 to 2% slower in the whole squaring (1,101 to 1,114 µs with only the forward pass
multiplying, 1,122 with both). At 140,000,023 it is the other way: 2,612 with only the forward pass, 2,546 with both. Hence
the threshold.

## Speed

RTX 4070 Laptop GPU (NVIDIA 620.73.04, Vulkan, Linux). `dispatch_probe`, 100 squarings, the previous
commit's binary and this one alternating, three rounds each, median, µs a squaring:

| p | words | before | after | |
|---|---|---|---|---|
| 4,500,007 | 2^17 | 78.3 | 75.3 | noise (no `DifLoad24`) |
| 13,466,917 | 2^19 | 213.1 | 213.6 | unchanged |
| 37,156,667 | 2^20 | 508.2 | 512.8 | unchanged |
| 72,000,007 | 2^21 | 1,138.6 | 1,113.3 | -2.2% |
| 75,000,007 | 3 * 2^20 | 2,328.9 | 2,328.1 | unchanged (three rows) |
| 140,000,023 | 2^22 | 2,709.2 | 2,535.0 | -6.4% |
| 259,999,999 | 2^23 | 5,742.1 | 5,436.9 | -5.3% |

By stage at 72,000,007 `DifLoad24` takes 242.5 and then 214.0 µs, and `DitCarry24` stays at 255 (it
reads, below `2^21` points). At 140,000,023 `DifLoad24` takes 553.0 and then 435.8 µs.

## Correctness

- `only_the_two_field_first_passes_multiply_out_their_twiddle_powers`: which stages read and which
  multiply, in both `Int64Mode` forms.
- `mersenne_engine`: 28 passed, 0 failed, 4 ignored on the RTX 4070 Laptop (both `Int64Mode` forms
  against the CPU twin, word for word, at the sizes where `Stage::DifLoad24` and `Stage::DitCarry24`
  run).
- Full suite on the RTX 4070 Laptop (Vulkan, Linux): 481 passed, 0 failed, 8 ignored.
- RX 6700 XT (driver 32.0.21045.16010, Vulkan, Windows 11): the whole `mersenne_engine` suite, 28 passed, 0 failed, 4 ignored (tests only, no benchmarks).
- The ignored `large_lengths_match_the_cpu_twin` passed on the RTX 4070 Laptop at 2^18, 2^20, 2^21,
  2^22, 2^23 and 2^24 words (two squarings against the full-length CPU reference; wide words also in
  the emulated form). The `derive` branch of `Stage::DitCarry24` runs only from `2^22` words, so this
  test is the only one that runs it: run it after any change to the group or the threshold.
- The ignored `three_row_transforms_match_the_cpu_twin_at_millions_of_words` passed on the same GPU.
- `engines.html` (23 runs, none failed, emulated 64-bit) and `rust.html` passed in Chromium 156 on
  Windows 11 (WebGPU on the RX 6700 XT). A browser's default 16 KiB of workgroup memory does not hold
  the two-field tiles, so those runs did not run the changed shaders.

## Not tested

Only an NVIDIA GPU has run the benchmarks. AMD, Intel and Apple GPUs and software rasterisers were not
tested, so the 2^21-point threshold for the inverse pass and the choice to multiply in the forward pass
are tuned on one device: on a GPU where a strided read is cheap, or a 64-bit product dear, the
products could lose. Three-row transforms from `2^21` points a row also take the `derive` path; their
speed was not measured.
