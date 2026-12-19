# Mersenne engine: one batch queued behind the running one (2026-12-19)

`MersenneEngine::square_async` submits its squarings in batches (`2^25 / n` of them, at most 2^14
dispatches) and used to wait for each batch before submitting the next, so the GPU sat idle for the
wait (the signal back to the host, the next encode and submit). It now submits the next batch and then
waits for the one before (`Gpu::submit_tracked`, `Gpu::wait_submitted_async`), so one batch is always
queued behind the running one, and waits for the last batch at the end. The words are settled and the
carries zero after every batch, and when the call returns, as before; the squarings run in the same
order on the same queue, so the words are the same.

## Speed

RTX 4070 Laptop GPU (NVIDIA 620.73.04, Vulkan). `sqbench`, a throwaway example (not committed):
`with_ibdwt_async`, 240 squarings a run, median of 7 runs, a binary of the previous change (#98) and one
of this alternating, 3 rounds, median of the 3, us a squaring:

| p | power of two before | after | three rows before | after |
|---|---|---|---|---|
| 10M | 275.4 | 255.0 (-7.4%) | 230.5 | 213.5 (-7.4%) |
| 14M | 278.7 | 255.0 (-8.5%) | 233.6 | 216.0 (-7.5%) |
| 20M | 541.2 | 504.1 (-6.9%) | 442.0 | 404.0 (-8.6%) |
| 28M | 540.3 | 504.9 (-6.6%) | 450.7 | 413.0 (-8.4%) |
| 40M | 1,189.1 | 1,138.2 (-4.3%) | 949.1 | 879.6 (-7.3%) |
| 55M | 1,212.0 | 1,134.1 (-6.4%) | 967.5 | 914.2 (-5.5%) |
| 75M | 2,866.9 | 2,642.3 (-7.8%) | 2,475.1 | 2,360.1 (-4.6%) |
| 97M | 2,755.2 | 2,644.4 (-4.0%) | 2,503.0 | 2,361.3 (-5.7%) |
| 150M | 6,313.7 | 6,077.2 (-3.7%) | 5,480.6 | 5,089.4 (-7.1%) |
| 290M | 13,252.7 | 12,794.3 (-3.5%) | 11,804.0 | 10,862.1 (-8.0%) |

This is more than the 2 to 4% a longer batch (`2^26` words) gave in `2026-12-19-mersenne-three-row-default.md`
and it has no longer submissions to pay for: each submission is still at most `2^25 / n` squarings.

## Checks

- The engine tests that run more than one batch (the known-answer PRP-3 runs, the Gerbicz-Li checked
  runs, the CPU-twin comparisons) are the check that the batches still run in order and settle.
- Not measured: a device whose submissions are slow enough that a second queued batch matters (the
  longest submission is the same, the longest the queue holds is two of them), and other GPUs.
