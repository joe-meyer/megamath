# Mersenne engine: three rows from 4M (2026-12-19)

`Ibdwt::fastest` (what `MersenneEngine::new_async` builds) used three rows from 10M. With the fused
inverse DFT and carry pass (`2026-12-19-mersenne-three-row-fused-carry.md`) and pipelined submissions
(`2026-12-19-mersenne-pipelined-submissions.md`) the three-row transforms are faster at the small
lengths too, so the threshold (`THREE_ROW_MIN_P`) is 4,000,000.

`Ibdwt::shortest` picks three rows in these ranges below 10M: 2.46M to 3.69M (3 * 2^15 words), 4.85M
to 7.27M (3 * 2^16) and from 9.57M (3 * 2^17); between them the power of two is the shorter. Any
threshold from 3.69M to 4.85M gives the same lengths. The 2.46M to 3.69M band stays on the power of two.

## Speed

RTX 4070 Laptop GPU (NVIDIA 620.73.04, Vulkan). `sqbench`, a throwaway example (not committed), the
binary of #99, `2^25 / n` squarings a submission, 480 squarings a run, median of 7 runs, median of 3
invocations, us a squaring, power of two / three rows:

| p | power of two | three rows | |
|---|---|---|---|
| 3M | 71.8 (2^17 words) | 75.0 (3 * 2^15) | +4.4% |
| 4.9M | 130.4 (2^18) | 125.3 (3 * 2^16) | -3.9% |
| 5M | 130.1 | 125.2 | -3.8% |
| 6M | 129.7 | 126.1 | -2.8% |
| 7M | 129.8 | 127.4 | -1.8% |
| 7.2M | 130.3 | 125.9 | -3.4% |
| 9.6M | 249.6 (2^19) | 207.2 (3 * 2^17) | -17.0% |
| 9.9M | 249.4 | 207.6 | -16.8% |

(The 3M row is the 2.46M to 3.69M band: a squaring there is about the cost of its dispatches, 72 to 75
us for both lengths, and three rows have more of them.) Below 2.46M `shortest` never picks three rows
that are measured to help.

## Checks

`the_engine_runs_three_rows_where_they_are_faster` (CPU) pins the boundaries to 10,000 exponents, the
GPU test `the_default_engine_runs_three_rows_where_they_are_faster` runs the engine at 3,000,017 and
4,000,037 (power of two) and 6,000,001 and 10,000,001 (three rows) against the CPU twin in both forms.

## Not done

Other GPUs: the floor of a squaring (its dispatches) differs between devices, and with it the point
where three rows pay. Only an RTX 4070 Laptop was measured.
