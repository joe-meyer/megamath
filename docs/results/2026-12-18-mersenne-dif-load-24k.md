# Mersenne engine: both fields in the first forward pass (2026-12-18)

`Stage::DifLoad`, the first forward pass, reads the words, settles the previous squaring's pending
carries and runs the first stages. It ran as two workgroups per tile, one for each field, so every
word was read twice and every chunk's carry was settled twice. `Stage::DifLoad24` does the same with
one workgroup of 512 invocations per tile, 256 in each field, with both fields' tiles in 24 KiB of
workgroup memory (the budget `Stage::DitCarry24` already uses). Each word is read once and weighed
into both fields, each chunk's carry is settled once and updates both tiles, and the two fields'
transforms run side by side.

## What changed

- `Stage::DifLoad24` has the same parameters and bindings as `DifLoad`, and a grid of half the
  workgroups. Its words are unchanged, bit for bit: the same weights, the same carry arithmetic, the
  same head-pass groups (`head_groups` and `head_run` run both fields' groups in one loop, with one
  barrier a group).
- The engine uses it where the device allows the workgroup (`two_field_workgroup`: 512 invocations
  and 24 KiB of workgroup memory, both above WebGPU's defaults) and the transform has at least 1,024
  head tiles per field, that is 2^21 words. Smaller transforms, and every device with the default
  limits (browsers included), keep `DifLoad`.
- `DIF_LOAD24_MIN_TILES` is 1,024 because of the measurements below: at 2^19 words the new pass was
  slower, at 2^20 neutral.

## Speed

RTX 4070 Laptop (driver 620.73.04, Vulkan, Linux), `dispatch_probe` with `PROBE_SQUARINGS=500`, µs
per squaring, #89's binary and this one interleaved, five rounds.

| p | Words | #89 | This |
|---|---|---|---|
| 37,156,667 | 2^20 | 629.8 / 630.1 / 633.0 / 633.9 / 634.8 | 634.2 / 628.0 / 637.2 / 623.6 / 629.8 |
| 72,000,007 | 2^21 | 1470.4 / 1418.6 / 1458.9 / 1471.1 / 1462.1 | 1354.7 / 1375.6 / 1422.9 / 1415.7 / 1422.8 |
| 140,000,023 | 2^22 | 3306.1 / 3283.2 / 3286.3 / 3281.3 / 3290.1 | 3216.0 / 3320.1 / 3190.0 / 3210.4 / 3206.7 |

At 37M both binaries run `DifLoad` (the new pass is off below 2^21 words), so the differences are
noise, about 1%. At 72M the new pass won every round, by 2.5% to 8%, and at 140M four rounds of
five, by about 2.5%. The stage report at 72M shows the first pass at 234.9 µs against 264.9 µs.
The run-to-run spread is large at 72M (the same baseline binary read 1,415 to 1,471 µs), so read
the gain as a few percent, not as a point value.

### Why the threshold

The first version used the new pass at every size. Three rounds, #89's binary and the ungated one:

| p | Words | #89 | Ungated |
|---|---|---|---|
| 1,257,787 | 2^16 | 53.5 / 49.3 / 49.3 | 49.7 / 49.6 / 50.0 |
| 4,500,007 | 2^17 | 93.2 / 93.2 / 94.7 | 91.9 / 92.3 / 92.4 |
| 13,466,917 | 2^19 | 312.3 / 321.3 / 324.0 | 322.3 / 329.3 / 327.7 |
| 37,156,667 | 2^20 | 631.1 / 634.1 / 630.6 | 634.2 / 634.6 / 634.4 |
| 72,000,007 | 2^21 | 1415.4 / 1466.5 / 1462.4 | 1287.1 / 1343.4 / 1335.8 |
| 140,000,023 | 2^22 | 3287.4 / 3293.8 / 3283.8 | 3330.2 / 3205.1 / 3215.7 |

It lost 2–3% at 2^19 words, was neutral at and below 2^20, and won from 2^21. The gate follows
that. I did not measure why it loses at 2^19 (it runs half as many workgroups there); the threshold
is a measured rule for this one GPU, not a model.

## Correctness

- A new test, `the_two_field_first_pass_matches_the_cpu_twin`, squares three times from random words
  at `p` = 60,000,011 (narrow words) and 72,000,007 (wide words), both at 2^21 words, in both
  `Int64Mode` forms, and compares every word with the CPU twin. Where the adapter can time stages it
  also checks that the first stage the engine reports is `DifLoad24` (or `DifLoad` on a device
  without the workgroup room). A unit test covers the choice of pass against device limits and size.
- `mersenne_engine` also covers `DifLoad24` through the existing differential tests that reach 2^21
  words (`large_lengths_match_the_cpu_twin`, and the stage-timing test, which now accepts either
  first pass), and the default-limit test still covers `DifLoad`.
- RTX 4070 Laptop (driver 620.73.04, Vulkan, Linux): the whole suite passed, 465 tests with 0 failed
  and 7 ignored; the ignored large-length test and `M756839` as a probable prime, with and without
  the Gerbicz-Li check, passed separately (3 tests, 221 s).
- Desktop RX 6700 XT (Windows 11, Vulkan, driver 32.0.21045.16010): the library tests (86) and
  `mersenne_engine` (23 passed, 3 ignored) passed. That device has the workgroup room, so the new
  test ran `DifLoad24` there too. Its speed was not measured (the GPU is shared).
- `engines.html` passed every run (products, squarings modulo `2^p - 1` up to `M86243`, checked tests
  up to `M9691`) in Chromium 156 on Windows 11, WebGPU on the RX 6700 XT, emulated 64-bit, with the
  wasm rebuilt from this code. A browser has the default limits, so it runs `DifLoad`; this checks
  that the shader set still builds and runs there. `?big=1` was not repeated.
- NVIDIA is the only vendor whose speed was measured. AMD, Intel, Apple and llvmpipe were not timed;
  the threshold may differ there.
