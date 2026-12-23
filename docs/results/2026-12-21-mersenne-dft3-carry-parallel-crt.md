# Mersenne engine: the CRT of `Dft3Carry` on every invocation (2026-12-21)

`Stage::Dft3Carry` runs the inverse 3-point DFT and carry pass 1 of a transform of `3 * 2^k` words
(the default from 10M up to the lengths where the power of two is shorter). A workgroup of 256
invocations does the DFT of 256 words of each row into workgroup memory, all 256 busy, and then the
carry of its 48 chunks of 16 words: one invocation a chunk, the other 208 idle. Each of those 48
walked its 16 words in turn, and for each word computed its two weight shifts (`unshift`, from
`start(j)`: a 64-bit product and, for three rows, a 64-bit division by 3), the two rotations, the CRT
and its bit count (`bits(j)`, two more `start`), then `split` with the carry, and wrote the digit,
16 words from its neighbour's. Only `split` depends on the carry.

## How it was found

On a Radeon RX 6700 XT the stage took twice as long as on an RTX 4070 Laptop (82 against 40 µs at
p = 13,466,917), although it compiles to about 400 vector instructions: not the arithmetic-bound
picture of the other stages there. A timing-only variant (wrong results on purpose) with the carry
step switched off took it from 82.5 to 26.0 µs at 13,466,917 and from 155 to 46 µs at 20,996,011:
two thirds of the stage was the carry step.

## The change

The carry step is now three steps, with a barrier between each:

1. Every invocation takes words of the tile (768 of them, three each) and replaces each with its CRT
   value and bit count, in place: `hi` (`|hi| < 2^30`, so an `i32`) in the GF(M31) slot, `lo` in the
   GF(M61) slot, which holds 64 bits, and the bit count in a new `u32` array of the same slots.
2. The 48 chunk invocations run their carry through `split` from those, word after word, and leave
   each digit in the tile (narrow words in the GF(M31) slot, wide ones in the GF(M61) slot).
3. Every invocation writes digits out, neighbouring invocations to neighbouring words.

The values are those of the old pass, word for word: the same expressions in the same order, only
on other invocations. Workgroup memory goes from 9,792 to 13,056 bytes a workgroup.

## Speed

`dispatch_probe`, 1,000 squarings (`PROBE_SQUARINGS=1000`), the binary of the branch before this
change against this one, alternating, three rounds each, median, µs per squaring, and the
`Dft3Carry` stage (GPU timestamps). 57,885,161 uses the power-of-two transform and is the control.

Radeon RX 6700 XT, driver 32.0.21045.16010, Windows 11 / Vulkan:

| p | before | after | | stage before | stage after |
|---|---|---|---|---|---|
| 13,466,917 | 325.4 | 305.0 | -6.3% | 83.8 | 56.0 |
| 20,996,011 | 660.8 | 608.6 | -7.9% | 154.8 | 103.7 |
| 24,036,583 | 659.9 | 608.7 | -7.8% | 153.1 | 103.5 |
| 57,885,161 | 1,342.9 | 1,340.9 | -0.1% | - | - |
| 74,207,281 | 2,535.8 | 2,339.5 | -7.7% | 585.4 | 385.7 |

RTX 4070 Laptop, NVIDIA 620.73.04, Linux / Vulkan:

| p | before | after | | stage before | stage after |
|---|---|---|---|---|---|
| 13,466,917 | 172.5 | 165.2 | -4.2% | 39.7 | 31.9 |
| 20,996,011 | 333.7 | 323.6 | -3.0% | 70.8 | 58.0 |
| 24,036,583 | 334.4 | 325.0 | -2.8% | 70.8 | 58.0 |
| 57,885,161 | 943.5 | 918.5 | -2.6% | - | - |
| 74,207,281 | 2,203.7 | 2,164.6 | -1.8% | 268.9 | 225.2 |

At every three-row length on both GPUs every round after was faster than every round before. The
4070's 57,885,161 row, which this change cannot reach, shows the laptop's noise: one round after
took 1,048.9 µs. The other stages are unchanged on the 6700 XT; on the 4070 at 74,207,281 the tail's
median moved from 454.6 to 566.1 µs, a stage this change does not touch.

## Correctness

- `kernel::mersenne` unit tests pass (22); `the_dft3_carry_tile_fits_the_default_workgroup_memory`
  now counts the bit-count array and checks that the per-word work reads the tile.
- The whole `mersenne_engine` suite with `--include-ignored`, word for word against the CPU twin in
  both `Int64Mode` forms: 32 passed, 0 failed, on both the RTX 4070 Laptop and the RX 6700 XT.
- `cargo clippy --workspace --all-targets --all-features -- -D warnings` and the wasm32 check are clean.

## Not tested

No browser run, and no Intel or Apple run.
