# Mersenne engine: carry pass 2 folded into the three-row load (2026-12-21)

A power-of-two squaring runs carry pass 2 of the squaring before inside its first forward pass
(`Stage::DifLoad`, `Stage::DifLoad24`). A squaring of `3 * 2^k` words did not: `Stage::Carry2` was a
pass of its own at the end of every squaring, one invocation a 16-word chunk, reading and writing a
few words of each.

## The change

New `Stage::LoadCarry`, the three-row `Stage::Load` with `Carry2` in it, for rows of 256 words and
more (the lengths that end in `Stage::Dft3Carry`). A workgroup reads 256 words of each row at the
same place into workgroup memory; one invocation a chunk (48 of the 256) settles the carry out of
the previous chunk into the chunk's first words there, and sets the flag if it runs past the chunk;
then every invocation weighs its column's three words and runs the forward 3-point DFT, as `Load`
does. The settled words are not written back and the carries not cleared: the `Dft3Carry` that ends
the squaring overwrites both. `Carry2` runs once at the end of a batch. Products still use `Load`,
on settled words. The tile takes 3,264 bytes of workgroup memory (narrow words) or 6,528 (wide).

## Speed

`dispatch_probe`, median of 5 runs of 2,000 squarings, alternating the builds with and without the
change, µs per squaring; the stages from GPU timestamps.

RTX 4070 Laptop (Vulkan, NVIDIA 620.73.04, Linux):

| p | before | after | change | `Load` + `Carry2` | `LoadCarry` |
|---|---|---|---|---|---|
| 13,466,917 | 164.8 | 163.8 | -0.6% | 14.8 + 6.0 | 18.8 |
| 24,036,583 | 325.6 | 324.0 | -0.5% | 25.1 + 8.3 | 30.9 |
| 74,207,281 | 2,168.4 | 2,149.1 | -0.9% | 172.0 + 45.0 | 188.0 |

Radeon RX 6700 XT (Vulkan, AMD driver 32.0.21045.16010, Windows 11):

| p | before | after | change | `Load` + `Carry2` | `LoadCarry` |
|---|---|---|---|---|---|
| 13,466,917 | 304.9 | 301.3 | -1.2% | 25.0 + 13.4 | 33.2 |
| 24,036,583 | 593.9 | 588.0 | -1.0% | 45.0 + 16.2 | 55.3 |
| 74,207,281 | 2,322.2 | 2,305.5 | -0.7% | 171.6 + 49.9 | 192.8 |

On the 6700 XT every run after was faster than every run before. On the 4070 that holds at
13,466,917; at the other two lengths a few runs overlap (one run after took 2,264.7 at 74,207,281).
The gain is less than `Carry2`'s own time: `LoadCarry` takes 4 to 21 µs more than `Load`, for the tile,
its two barriers and the carry step (not measured apart).

## Tried and dropped

- Reading the incoming carry and the first two words' bit counts before the first barrier: no
  difference (5 runs of 1,000 squarings on each GPU).
- The speculative carry of `Stage::DitCarry24` in `Dft3Carry`, four invocations a chunk instead of
  one. Words exact, but slower on both GPUs. Same runs as above, `Dft3Carry` in µs:

  | p | RTX 4070 Laptop | RX 6700 XT |
  |---|---|---|
  | 13,466,917 | 31.9 -> 33.6 | 56.1 -> 59.5 |
  | 24,036,583 | 58.3 -> 62.1 | 103.8 -> 111.0 |
  | 74,207,281 | 225.2 -> 242.0 | 386.0 -> 417.8 |

  With the serial chain removed outright (wrong results, timing only) the stage fell by only 2 to
  10 µs on either GPU, so the three extra chains cost more than the shorter chain saves.

## Correctness

- `the_word_stages_match_the_cpu_twin_at_three_rows` also checks `LoadCarry` from unsettled words
  and carries against `Carry2` then `Load`, field values and flag, in both `Int64Mode` forms.
- `a_carry_past_its_chunk_in_the_first_pass_sets_the_flag` and
  `deferred_carries_match_across_runs_and_batches` now cover three rows, narrow and wide.
- The whole `mersenne_engine` suite with `--include-ignored`: 33 passed, 0 failed, on both the RTX 4070
  Laptop and the RX 6700 XT. The workspace suite on the 4070: 486 passed, 0 failed, 8 ignored.
- Chrome 156 on the RX 6700 XT (emulated 64-bit form): `engines.html?big=1` passes, and at the
  three-row lengths 6,000,011 (narrow words), 28,000,001 and 108,000,001 (wide) squarings and a
  product equal BigInt. `rust.html?bits=255,1019,2029&tpi=8` has no mismatch.

## Not tested

No Intel or Apple run.
