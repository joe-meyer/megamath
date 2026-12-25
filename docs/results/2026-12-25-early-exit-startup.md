# Early-exit runs and start-up: the re-checks and the self-test (2026-12-25)

What issue #21's two costs come to, and what overlapping and remembering them gave. On top of
`2026-12-25-engine-overhead.md` ("before" below is that state).

RTX 4070 Laptop GPU (Vulkan, NVIDIA 620.73.04), Ryzen 7 7840HS (16 threads), Linux. "Plain" is 131,075 odd candidates of
2,029 bits, 185 probable primes. "Early exit" is 32,000 candidates of 2,048 bits run with `--ee`, `--chunk 6 --growth 1.15`: 5,360
tested in two waves, 2,560 probable primes.

## Whole process

Start to exit, with the tuning result cached, the builds alternating, median (min to max) of 7 rounds, seconds:

| | before | re-checks overlapped, faster known answers | and the self-test remembered | CUDA reference |
|---|---|---|---|---|
| plain | 2.58 (2.51 to 2.63) | 2.21 (2.16 to 2.25) | 2.08 (2.07 to 2.15) | 1.31 (1.28 to 1.36) |
| early exit | 1.54 (1.52 to 1.60) | 0.94 (0.93 to 0.97) | 0.81 (0.80 to 0.82) | 0.28 (0.26 to 0.29) |

Tuning and self-test inside that: 0.56 s before, 0.21 s with the faster known answers, 0.05 s with the self-test remembered.
Engine rate on the plain file, excluding tuning: 81.5k tests/s before (81.1 to 81.7k), 83.1k after (82.4 to 83.5k), 63% of the
CUDA program's 132k.

## Where the self-test's time went

One early-exit run after the known answers were made faster: finding them 0.04 s (mostly the search for three probable primes,
which ran on one core before), compiling the squaring kernel 0.05 s, its check 0.01 s, compiling the Fermat kernel 0.05 s (needed anyway), its
ladder 0.06 to 0.07 s.

## What is left of an early-exit run

Each wave is a single dispatch, so its re-checks have no later GPU work to overlap with. They take 0.3 to 0.5 s of the 0.81 s:
2,560 Fermat tests on 16 threads. The CUDA program does not re-check on the CPU. Closing that gap needs a policy decision (which
probable primes need a second opinion), not a faster engine.

## Checks

- Verdict files of the three builds are identical, byte for byte, for both files.
- Not measured: other GPUs, other CPUs, a browser.
