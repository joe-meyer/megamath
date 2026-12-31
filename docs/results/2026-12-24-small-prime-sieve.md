# A small-prime sieve in front of the Fermat test (2026-12-24)

Issue #42. `--sieve B` (`policy::Options::sieve`) trial-divides every odd candidate by the odd primes up to `B` on the CPU
and answers one with such a factor composite without a Fermat test. This note measures what that costs and what it saves
on random odd 2,029-bit candidates, that is, on candidates nobody sieved before.

## Setup

- CPU: AMD Ryzen 7 7840HS (8 cores, 16 threads), Linux 7.0, governor `powersave`, left as found. Rust 1.100.0,
  `--release`. GPU: NVIDIA RTX 4070 Laptop, driver 620.73.04, Vulkan. Nothing else ran on the machine.
- One machine; other CPUs and GPUs were not measured.

## On the CPU

```sh
cargo run --release -p megamath --example sieve_rate -- 2029 16384
```

16,384 candidates; each time is the median of five. The Fermat test took 1,219 us a candidate on one thread and 166 us on
all 16. The last two columns are computed, not timed: the sieve's time plus the Fermat test's time for the share that is
left.

| B | odd primes | removed | sieve, 1 thread (us) | sieve, 16 threads (us) | sieve + Fermat, 1 thread (us) | sieve + Fermat, 16 threads (us) |
|---|---|---|---|---|---|---|
| none | 0 | 0 % | 0 | 0 | 1,219 | 166 |
| 10 | 3 | 54.09 % | 0.089 | 0.027 | 559.8 | 76.36 |
| 30 | 9 | 68.61 % | 0.094 | 0.022 | 382.8 | 52.21 |
| 100 | 24 | 75.87 % | 0.115 | 0.023 | 294.3 | 40.14 |
| 300 | 61 | 80.30 % | 0.170 | 0.033 | 240.3 | 32.78 |
| 1,000 | 167 | 83.54 % | 0.316 | 0.058 | 201.0 | 27.43 |
| 3,000 | 429 | 85.79 % | 0.671 | 0.106 | 173.9 | 23.73 |
| 10,000 | 1,228 | 87.59 % | 1.784 | 0.187 | 153.1 | 20.82 |
| 30,000 | 3,244 | 89.03 % | 4.491 | 0.496 | 138.3 | 18.74 |
| 100,000 | 9,591 | 90.19 % | 13.038 | 1.270 | 132.6 | 17.58 |
| 300,000 | 25,996 | 91.11 % | 35.955 | 3.516 | 144.4 | 18.30 |
| 1,000,000 | 78,497 | 91.80 % | 103.666 | 10.126 | 203.7 | 23.76 |

The removed share follows Mertens' theorem, `1 - 2 e^-gamma / ln B` (75.6 % at 100, 83.7 % at 1,000, 87.8 % at 10,000).
The time a candidate is an average: most candidates leave at 3, 5 or 7, and only the survivors meet every prime.

## With the GPU doing the Fermat tests

131,072 random candidates and 3 probable primes (`make_candidates --bits 2029 131072 7`), `megamath CAND VERDICT --backend
gpu --sieve B` with a warm tuning cache, three interleaved rounds. The time is the summary line's run time without its
tuning time (median of three), so it includes the sieve.

| B | Fermat tests | sieved | time (s) | against no sieve |
|---|---|---|---|---|
| 0 (off) | 131,075 | 0 | 1.74 | 1.0x |
| 100 | 31,696 | 99,379 | 0.47 | 3.7x |
| 1,000 | 21,315 | 109,760 | 0.35 | 5.0x |
| 3,000 | 18,473 | 112,602 | 0.32 | 5.4x |
| 10,000 | 16,134 | 114,941 | 0.30 | 5.7x |
| 100,000 | 12,899 | 118,176 | 0.39 | 4.5x |

All 18 verdict files were byte-identical to the file of a run without the sieve (the set holds no base-2 pseudoprime with a
small factor; those are where the two differ).

The gain is smaller than the drop in the number of tests. The driver hands the engine 32,768 candidates at a time, so
after the sieve a call holds 3,000 to 8,000 tests, less than one full dispatch of 16,384, and the reported tests/s falls
from about 75,500 to 53,000 at B = 10,000. Sieving before the candidates are cut into calls would fill the dispatches
again; that is not done here.

## What to use

On this machine B = 10,000 was the best of the bounds tried with the GPU, and 100,000 with the CPU backend; between 1,000 and
10,000 the choice hardly matters. A slower Fermat test (a weaker GPU, longer candidates) moves the best bound up. Candidates
that a feeder already sieved past `B` gain nothing and still pay for the full pass.
