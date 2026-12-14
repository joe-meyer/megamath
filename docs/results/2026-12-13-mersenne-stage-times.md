# Mersenne engine: GPU time per stage, and a faster tail (2026-12-13)

`dispatch_probe` timed a whole squaring, and its stand-ins (`memory`, `empty`, `tiny`) split that
time into memory traffic, launch cost and arithmetic, but only for the squaring as a whole. That
could not say which stage held the time, or why #80 saved less than the traffic it removed.

## What was added

- `MersenneEngine::stage_times_async(gpu, iterations)` squares the state as `square_async` does,
  with each dispatch in a compute pass of its own that writes GPU timestamps at its start and end.
  It returns `StageTimes`: the mean time of each dispatch of a squaring, in order, and of the settle
  that ends each batch. It needs `wgpu::Features::TIMESTAMP_QUERY`, which `Gpu::open` does not
  request. Without it, the call is refused and the engine stays usable.
- `dispatch_probe` opens a second device with timestamp queries, where the adapter has them. It
  prints each stage's real time next to its `memory` stand-in's, timed the same way. The four
  existing measurements stay on the device as `Gpu::open` makes it.

The words are unchanged. `stage_timing_squares_as_square_async_does` (in `mersenne_engine`) checks the
timed squarings against the CPU twin word for word: across batches, in both `Int64Mode` forms, and
with and without head passes. It also checks the reported order of the dispatches, and the refusal
without timestamps. It passes on an RTX 4070 Laptop (driver 620.73.04, Vulkan, Linux), a Radeon 780M
(RADV, Mesa 26.2.4, Linux) and an RX 6700 XT (driver 32.0.21045.16010, Vulkan, Windows 11).

Two driver behaviours shaped the code, both seen on the RX 6700 XT:
- 2,044 compute passes in one submission lost the device ("Out of memory"), so a timed submission
  is at most 512 passes.
- Timestamps resolved in the same submission that wrote them read back as zeros, the first time in a
  process. So they are resolved in a submission of their own after the batch's wait. A batch that
  still reads all zeros is an error, not a time of 0.

## Results

RTX 4070 Laptop (driver 620.73.04, Vulkan, Linux), `PROBE_SQUARINGS=1000` (`300` for
p 140,000,023), with #81's parallel carry. "Real" is the engine's own time per squaring, as before.
Each stage time is the dispatch's mean GPU time, and "floor" is the time of its `memory` stand-in,
which makes the same global reads and writes with no arithmetic. All times are µs.

| Exponent | Words | Real | `DifLoad` (floor) | `Dif` | `Tail` (floor) | `Dit` | `DitCarry24` (floor) | Between the stages |
|---|---|---|---|---|---|---|---|---|
| M216091 | 2^13 | 47.4 | 6.9 (5.1) | — | 29.2 (19.3) | — | 9.1 (6.1) | 2.1 (4%) |
| p 1,257,787 | 2^16 | 73.2 | 13.0 (10.1) | — | 34.2 (26.4) | — | 14.9 (11.5) | 11.0 (15%) |
| p 4,500,007 (64-bit words) | 2^17 | 138.9 | 25.5 (20.2) | — | 64.4 (49.7) | — | 29.5 (23.6) | 19.5 (14%) |
| p 12,000,007 | 2^19 | 501.6 | 57.1 (47.0) | 53.7 (51.9) | 204.9 (180.4) | 52.8 (52.0) | 72.5 (56.0) | 60.5 (12%) |
| p 140,000,023 (64-bit words) | 2^22 | 4444.9 | 638.5 (641.2) | 545.9 (523.3) | 1573.2 (1379.8) | 539.8 (524.3) | 703.9 (600.7) | 443.6 (10%) |

"Between the stages" is the real time minus the sum of the stage times. It covers what one pass
saves or loses against one pass a dispatch: launches, waiting for one dispatch to drain before the
next, and the host's wait after each batch. At `2^22` words a batch is only two squarings
(`2^23 / n`), so the batch's settle (`Carry2`, 141.5 µs) and that wait come every other squaring.

### Before the fix

1. **The tail is the largest stage** at every size: 39% of the stages' sum at `2^22` words, and
   46% to 65% below that.
2. **The tail's memory floor is far above a head pass's.** At `2^22` words its stand-in takes
   1,380 µs against 524 µs for a `Dif` pass. Yet both read and write each field vector once. The
   tail's other global reads are its twiddles: one load per butterfly per stage, at addresses
   `2^(log2 n - s)` apart, for 9 forward and 9 inverse stages. Why its floor is so high is not
   measured yet. The candidates are those strided twiddle loads, and its 18 butterfly stages, each
   ending in a workgroup barrier, against at most 7 in a head pass.
3. **The head passes are at their floor** from `2^19` words up: `Dif` and `Dit` take 1.02 to 1.04
   times their stand-in. More arithmetic speed would not help them. Only fewer passes or fewer
   bytes would.
4. **Arithmetic is a small part:** the real stages take 1.00 to 1.52 times their floors, and 1.0 to
   1.3 from `2^16` words up.

Where the stages are already at their floor, the next gain must come from fewer bytes or fewer
passes. The tail is the exception: it costs 2.6 times a head pass's floor for the same field
traffic. So the tail's memory access is the first thing to look at.

## The fix: a planar tile and a compact tail twiddle table

Two experiments on the tail's stand-in, same 4070, at `2^22` words, found where the floor went:

| Stand-in variant | Tail floor (µs) |
|---|---|
| As before (interleaved tile, twiddles at stride `2^(log2 n - s)`) | 1,379.8 |
| Planar tile only | 969.8 |
| Planar tile and compact twiddles | 621.5 |

Both changes are in the engine now:
- **Planar workgroup tile.** A tile point was 2 consecutive `u32` (GF(M31^2)) or 4 (GF(M61^2)), so
  invocations reading consecutive points hit every second or fourth bank. Each word now has its own
  plane of `2^TAIL_LOG2B` words (re, im; or re low, re high, im low, im high), so consecutive points
  are consecutive words. This applies to every stage that uses the tile (`DifLoad`, `Dif`, `Dit`,
  the tails, `DitCarry24`).
- **Compact tail twiddles.** Each twiddle table now ends with the `2^(b - 1)` powers
  `w^(i 2^(log2 m - b))` the tail's stages use (`kernel::mersenne::tail_twiddles`), and the tails
  read stage `s`'s twiddle `j` at `2^(log2 m - 1) + j 2^(b - s)`. That is a few KiB read densely,
  instead of one cache line per twiddle. The tables grow by 4 KiB at most.

The words are unchanged. A unit test checks that the compact table holds the twiddle every tail
stage asks for, at every length. The `mersenne_engine` tests (squarings, the check product's
multiply, both `Int64Mode` forms, both word widths, the 16 KiB fallbacks) pass on the RTX 4070 Laptop
and the Radeon 780M (as above), and on the RX 6700 XT, with `mersenne_cpu`. The large test (2^23
points) passes on the 4070. `engines.html?big=1` passes in Chrome on Windows 11 (WebGPU, emulated
64-bit: 28 runs).

RTX 4070 Laptop (driver 620.73.04, Vulkan, Linux), same settings; µs per squaring, two rounds each,
with the #81 binary and this one interleaved ("Saved" compares the means of the two rounds):

| Exponent | Words | Before | After | Saved |
|---|---|---|---|---|
| M216091 | 2^13 | 47.7 / 49.5 | 41.9 / 43.8 | 12% |
| p 1,257,787 | 2^16 | 72.0 / 73.6 | 65.5 / 65.3 | 10% |
| p 4,500,007 (64-bit words) | 2^17 | 138.4 / 139.3 | 124.5 / 125.0 | 10% |
| p 12,000,007 | 2^19 | 468.3 / 496.2 | 413.7 / 418.7 | 14% |
| p 140,000,023 (64-bit words) | 2^22 | 4422.6 / 4455.3 | 3852.2 / 4015.9 | 11% |

A full checked run of M1257787 (`mersenne_prp 1257787 --engine`, Gerbicz-Li on) took 84.3 s against
95.6 s, both "probably prime" with 3 verifications passed.

The stage table after the fix (one more probe run):

| Exponent | Words | Real | `DifLoad` (floor) | `Dif` (floor) | `Tail` (floor) | `Dit` (floor) | `DitCarry24` (floor) |
|---|---|---|---|---|---|---|---|
| M216091 | 2^13 | 43.4 | 6.5 (4.5) | — | 24.2 (11.5) | — | 9.1 (5.1) |
| p 1,257,787 | 2^16 | 64.3 | 12.0 (8.5) | — | 27.8 (15.3) | — | 14.5 (10.1) |
| p 4,500,007 (64-bit words) | 2^17 | 124.2 | 22.9 (15.9) | — | 54.7 (25.6) | — | 28.5 (19.9) |
| p 12,000,007 | 2^19 | 415.3 | 51.7 (34.9) | 49.0 (43.0) | 166.3 (85.7) | 47.8 (42.9) | 70.0 (42.9) |
| p 140,000,023 (64-bit words) | 2^22 | 3996.9 | 634.1 (629.9) | 492.5 (454.9) | 1186.8 (624.8) | 487.8 (454.3) | 684.8 (591.2) |

- The tail's floor at `2^22` words fell from 1,380 µs to 625 µs: now about a `DifLoad`'s, against
  455 µs for a `Dif` pass. The tail itself went from 1,573 µs to 1,187 µs.
- The head passes gained too, from the planar tile: `Dif` 546 → 493 µs, `Dit` 540 → 488 µs.
- The tail is still the largest stage (34% to 61%), but it is now 1.8 to 2.1 times its floor: it
  is no longer held by its memory access. The rest is most likely its arithmetic and its 18
  barriered stages (not measured apart). So a faster tail would need fewer operations or fewer
  barriers, for example more butterflies per invocation between barriers.

The RX 6700 XT's stage times and speeds are not reported, before or after the fix. A game was running on the desktop while it was
measured: the same #81 probe binary that took 88 µs a squaring at p 1,257,787 earlier that evening
took 101 µs then. The Radeon 780M's stage times were not measured. Neither was a browser, where
timestamps are rounded coarsely.
