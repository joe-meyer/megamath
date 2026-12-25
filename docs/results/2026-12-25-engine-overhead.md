# Fermat engine: the host's share of a run (2026-12-25)

Where the time of a Fermat run goes besides the ladder kernel, and what taking it out gave (issue #4).

RTX 4070 Laptop GPU (Vulkan, NVIDIA 620.73.04), Ryzen 7 7840HS (16 threads), Linux. 131,075 odd candidates of
2,029 bits, 184 of them probable primes. "Before" is commit 2c3ffdf.

## Profile before

Raw runner (`fermat_stats CAND 16384`, one run): 1.659 s, of which 1.549 s in 99 ladder dispatches, 44 ms preparing the Montgomery
inputs, 19 ms working out verdicts, 10 ms uploading and 9 ms reading back. The dispatches themselves carry most of the overhead:
each of the nine chunks started its ramp again at one iteration, eleven dispatches where two or three do.
With 65,536 candidates a dispatch the same kernel ran at 89.4k tests/s inside its dispatches, against 84.6k with 16,384.

At 40 bits (131,075 candidates) the ladder took 5 ms, the preparation 9 ms and the verdicts 6 ms: the
host work a GPU run needs is most of it, and about as much as the whole test costs the CPU.

## Changes

- A runner keeps the segment length it learned for its later chunks and calls (scaled down for a larger dispatch). A new
  runner, so a new configuration, length or device, still starts at one iteration, and every step still at most doubles.
- 32,768 candidates a dispatch by default instead of 16,384. A call is split evenly over its dispatches.
- In a call of several dispatches the next chunk is prepared, and the last one's verdicts are worked out, on host threads
  while the GPU runs.
- `--backend auto` keeps candidates of at most 64 bits on the CPU.

## Speed

Raw runner, before and after alternating, median (min to max) of 4 rounds, tests/s:

| candidates a dispatch | before | after | ladder dispatches |
|---|---|---|---|
| 16,384 | 79.0k (78.7 to 79.1) | 85.7k (85.6 to 85.9) | 99, 27 |
| 32,768 | | 86.8k (86.7 to 87.0) | 24 |
| 65,536 | | 86.4k (86.4 to 86.5) | 23 |
| 131,072 | | 84.5k (84.5 to 84.9) | 23 |

One dispatch of 131,072 leaves nothing to overlap with. 65,536 is no faster than 32,768 and takes twice the memory.

`megamath CAND VERDICT` with defaults (32,768 after), alternating, median (min to max) of 7 rounds. The 2,029-bit row
excludes tuning and used `--backend gpu`; the others are `--backend auto`:

| bits | before, tests/s | after, tests/s |
|---|---|---|
| 32 | 5.3M (5.1 to 5.5) | 9.2M (8.1 to 9.8) |
| 40 | 4.7M (4.6 to 4.8) | 8.4M (8.1 to 8.8) |
| 64 | 4.7M (3.3 to 4.9) | 5.7M (3.2 to 6.0) |
| 2,029 | 75.7k (75.2 to 76.0) | 81.5k (81.1 to 81.7) |

The whole process at 2,029 bits, start to exit: 2.78 s (2.76 to 2.81) before, 2.65 s (2.62 to 2.67) after.

The CPU limit comes from the same file sizes on both backends before the change (two runs each, tests/s, GPU then CPU): 48 bits
4.8M and 7.2 to 8.2M, 64 bits 3.7 to 5.0M and 5.4 to 6.4M, 80 bits 2.6 to 3.5M and 3.0M, 96 bits 2.6 to 3.5M and 2.5M,
128 bits 2.3 to 2.9M and 2.0 to 2.2M.

An early-exit run (32,000 candidates of 2,048 bits, 5,360 tested in two waves) did not change: 1.31 s (1.31 to 1.34)
before, 1.34 s (1.31 to 1.41) after. Its time is in the self-test and the CPU re-checks of its 2,560 probable primes.

## Against the CUDA reference (issue #1)

The CUDA driver this engine replaces reports 132k tests/s on 131,075 candidates of the same size on the same machine. The raw runner
went from 60% to 66% of that and the engine, excluding tuning, from 57% to 62%. The kernel's own rate inside its
dispatches is about 90k tests/s, 68%: what is left of the gap is almost all kernel.

## Checks

- Verdict files before and after are identical, byte for byte, for every file above.
- Not measured: other GPUs, 13-bit limbs, a browser.
