# Mersenne engine: a speculative carry in `DitCarry24` (2026-12-21)

`Stage::DitCarry24` ends a power-of-two squaring's inverse transform with carry pass 1. Four
invocations share each 16-word chunk: all 512 unweight, CRT and split their four words in parallel,
then the chunk's carry runs through them in four rounds, one invocation at a time, with a workgroup
barrier after each round. That chain of 16 dependent re-splits, three quarters of the invocations
idle in each round, was the cost left in the stage.

## How big it was

Timing-only variants (wrong results on purpose), median of 3 runs of 1,000 squarings, `DitCarry24`
in µs:

| | 37,156,667 | 72,000,007 | 140,000,023 |
|---|---|---|---|
| RTX 4070 Laptop, as it was | 112.2 | 245.1 | 541.7 |
| RTX 4070 Laptop, no rounds | 87.3 | 231.5 | 445.0 |
| RTX 4070 Laptop, rounds without their barriers | 103.5 | 241.2 | 461.7 |
| RX 6700 XT, as it was | 135.3 | 273.9 | 625.4 |
| RX 6700 XT, no rounds | 122.6 | 248.4 | 581.3 |
| RX 6700 XT, rounds without their barriers | 130.8 | 264.1 | 623.6 |

The barriers are a small part; most of it is the serial chain. Keeping each word's bit count from
the parallel step instead of recomputing it in the chain changed nothing on either GPU (the
compilers already reuse it).

## The change

An invocation's carry out hardly depends on its carry in, whose weight shrinks by `2^b` a word, and
it is a nondecreasing function of it: each re-split's carry is `floor((x + 2^(b - 1)) / 2^b)`, and
each step adds it to the word's own carry. Every carry in is below `2^62` in size. So every
invocation also runs its chain from carries of `-2^62` and `2^62`; when the two carries out agree,
its carry out is the same for every carry in it can get. When that holds for the middle invocations
of a chunk (the first's carry in is zero, and nothing depends on the last's carry out), every
invocation takes the carry out of the one before, exactly, and runs its chain once, all at the same
time. Chunks where it does not hold run the old rounds.

A workgroup counts its unsettled invocations in a `u32` counter (`workgroupUniformLoad`) and skips
the rounds, and their four barriers, when it is zero. That counter makes `DitCarry24` need 24 KiB and
4 bytes of workgroup memory (new `kernel::mersenne::DIT_CARRY24_BYTES`); `DifLoad24` still needs
24 KiB (`TWO_FIELD_TILE_BYTES`). Without the counter (the rounds' barriers always run) it was 0.3 to
1.4% slower on the 6700 XT and no faster on the 4070.

At 31 bits a word or more the two chains' carries are within 2 of each other after two words, and
their ends differ about once in `2^60` invocations, so the rounds practically never run at the
lengths that use this stage by default. With few bits a word (as with `Ibdwt::with_log2n` at a long
length) they run often, slower but just as exact.

## Speed

Median of 5 runs of 2,000 squarings each, µs per squaring, the same build with and without the
change, alternated.

RTX 4070 Laptop (Vulkan, NVIDIA 620.73.04, Linux):

| p | before | after | change | `DitCarry24` |
|---|---|---|---|---|
| 37,156,667 | 446.3 | 423.8 | −5.0% | 112.9 → 102.9 |
| 57,885,161 | 924.3 | 923.6 | −0.1% | 215.5 → 213.3 |
| 72,000,007 | 990.2 | 991.2 | +0.1% | 246.0 → 244.5 |
| 140,000,023 | 2336.5 | 2313.8 | −1.0% | 473.8 → 468.3 |

The stage at 37,156,667 was 10 µs faster in every run; the totals at the other lengths are within
this laptop's run-to-run noise.

Radeon RX 6700 XT (Vulkan, AMD driver 32.0.21045.16010, Windows 11):

| p | before | after | change | `DitCarry24` |
|---|---|---|---|---|
| 37,156,667 | 677.3 | 677.1 | −0.0% | 135.2 → 134.5 |
| 57,885,161 | 1327.9 | 1325.4 | −0.2% | 265.8 → 261.8 |
| 72,000,007 | 1343.7 | 1338.8 | −0.4% | 273.5 → 267.4 |
| 140,000,023 | 2838.4 | 2842.5 | +0.1% | 625.0 → 627.0 |

On the 6700 XT, where time follows the instruction count, the two extra chains cost about what the
shorter serial chain saves.

## Correctness

New engine test `the_speculative_carry_matches_its_rounds_and_the_cpu_twin`: 2^18 words at 16 to
17 bits a word (the speculation fails for some invocations of a workgroup and holds for the rest)
and at 34 to 35 bits, both `Int64Mode` forms, with and without every chunk forced through the
rounds (a `fault-injection` hook, `MersenneEngine::force_carry_rounds`), against the CPU twin word
for word.

Chrome 156 on the RX 6700 XT (emulated 64-bit form): `engines.html?big=1` and
`rust.html?bits=255,1019,2029&tpi=8` pass.

## Not tested

No Intel or Apple run.
