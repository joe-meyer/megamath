# Mersenne engine: the final carry spread over the two-field workgroup (2026-12-13)

`Stage::DitCarry24` (`2026-12-13-mersenne-two-field-pass.md`) ends with carry pass 1 of the tile's
128 chunks of 16 words. It ran on 128 of its 512 invocations, each through a chain of 16 steps of
unweighting, CRT and split, while the other 384 waited. Now four invocations share each chunk.

## How

Carry pass 1 is `(d_j, c_j) = split(hi_j, lo_j + c_(j-1), b_j)` from a zero carry at the chunk's
start. For `(d0_j, k_j) = split(hi_j, lo_j, b_j)`, `lo_j - d0_j` is a multiple of `2^b_j`, so:

- the digit `d_j` is that of `split(0, d0_j + c_(j-1), b_j)`;
- the carry `c_j` is `k_j` plus that split's carry.

Every term fits an `i64`. So:

1. each invocation takes four consecutive words of a chunk and splits them from a zero carry, the
   costly part, all 512 at once;
2. in four rounds, one barrier each, the four invocations of each chunk in turn take the carry left
   by the one before (through `t31`, free once the tiles are read), re-split only `d0 + c` for their
   four words and pass the carry on. The last stores it in `carries`;
3. all invocations write their four words at once, so a subgroup's stores are contiguous.

The words and carries are those of `Stage::Carry1`, word for word.
`a_split_with_a_carry_in_equals_a_split_then_a_resplit_of_the_digit` (in `mersenne_cpu`) checks the
identity on 200,000 random cases, every word size from 8 to 44 bits.

## Correctness

The engine tests (CPU twin, many runs against one, emulated against native, the default-limit
fallbacks) pass on an RTX 4070 Laptop (driver 620.73.04, Vulkan, Linux), a Radeon 780M (RADV,
Mesa 26.2.4, Linux) and an RX 6700 XT (driver 32.0.21045.16010, Vulkan, Windows 11). The large-length
test, all eight sizes up to `2^24` words, passes on the RTX 4070 Laptop.

## Performance

`dispatch_probe`, real time per squaring, before (the two-field pass) and after, alternating.

**RX 6700 XT** (driver 32.0.21045.16010, Vulkan, Windows 11), two rounds, default
`PROBE_SQUARINGS` (`300` for p 12,000,007):

| Exponent | Words | Before | After | Change |
|---|---|---|---|---|
| M216091 | 2^13 | 60.9, 62.6 µs | 60.2, 59.8 µs | −3% |
| p 1,257,787 | 2^16 | 89.2, 89.5 µs | 87.9, 87.8 µs | −2% |
| p 4,500,007 (64-bit words) | 2^17 | 197.5, 198.3 µs | 191.7, 190.2 µs | −3.5% |
| p 12,000,007 | 2^19 | 834.0, 832.7 µs | 832.0, 831.8 µs | none |

**RTX 4070 Laptop** (driver 620.73.04, Vulkan, Linux), three rounds; `PROBE_SQUARINGS=1000` for
p 12,000,007 and `300` for p 140,000,023:

| Exponent | Words | Before | After |
|---|---|---|---|
| M756839 | 2^15 | 59.4, 59.5, 59.4 µs | 59.2, 58.8, 59.2 µs |
| M2976221 | 2^17 | 140.8, 139.2, 139.5 µs | 137.8, 139.3, 138.3 µs |
| p 12,000,007 | 2^19 | 498.1, 498.9, 500.1 µs | 498.9, 499.1, 499.8 µs |
| p 140,000,023 (64-bit words) | 2^22 | 4405, 4456, 4453 µs | 4432, 4485, 4451 µs |

Within noise; an earlier three-round run at nine sizes, M216091 to p 140,000,023, agreed. A whole
checked M1257787 (`mersenne_prp 1257787 --engine`): 96 and 96 s before, 95 and 96 s after.

**Radeon 780M** (RDNA3 integrated GPU, RADV, Mesa 26.2.4, Linux), two rounds,
`PROBE_SQUARINGS=500` (`100` for p 12,000,007):

| Exponent | Words | Before | After | Change |
|---|---|---|---|---|
| M216091 | 2^13 | 83.9, 83.8 µs | 83.1, 83.0 µs | −1% |
| p 1,257,787 | 2^16 | 318.0, 318.0 µs | 320.6, 319.5 µs | +0.6% |
| p 4,500,007 (64-bit words) | 2^17 | 548.2, 547.8 µs | 552.2, 552.5 µs | +0.8% |
| p 12,000,007 | 2^19 | 2342, 2340 µs | 2360, 2355 µs | +0.7% |

So a small gain on the RX 6700 XT up to `2^17` words, nothing on the RTX 4070, and slightly slower
on the Radeon 780M. It is kept for every device: the gain is larger than the loss, and a switch per
device for a few percent is not worth its upkeep.

## Registers

The drivers' own counts (VK_KHR_pipeline_executable_properties, through the new `mersenne_stats`
example) show the cost. On the RTX 4070 Laptop the native-`i64` `DitCarry24` goes from 40 to 55
registers (56 with 64-bit words), which lowers its theoretical occupancy from 3 to 2 workgroups of 512 a multiprocessor
(100% to 67%). A copy of the old pass held at 67% by padding was 1–2% slower at large sizes, so
the occupancy lost may cancel what the parallel carry gains there (not measured separately). The
emulated-`i64` form (the browser's) takes 48 registers with either word width, also 2 workgroups a
multiprocessor. RADV reports 64 VGPRs and 16 waves a SIMD for the 780M both
before and after.

Not measured on Intel or Apple GPUs, or in a browser.
