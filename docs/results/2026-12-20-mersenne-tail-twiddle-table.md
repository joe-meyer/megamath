# Mersenne engine: a dense twiddle table for the radix-8 tail (2026-12-20)

A tail's radix-8 pass with top stage `S` multiplies group `j` (`j < 2^(S - 3)`) by seven powers of
its twiddle, `a^(4, 2, 6, 1, 5, 3, 7)` with `a = w^(j 2^(lp - S))`. It read them from the compact
table of `b / 2` entries (`b = 2^lb`, the tail's block) at `k j 2^(lb - S)` for each `k`. That had two
costs:

- A warp's 32 invocations, at 32 neighbouring `j`, read entries `k` apart (up to 7 x 16 bytes apart
  for GF(M61^2)), so one twiddle read spanned up to seven times the bytes of a dense one.
- Past the table's half turn (`k j 2^(lb - S) >= b / 2`) the entry had to be negated (`ftwn`, `itwn`):
  two subtractions and a select a twiddle, each subtraction a compare and select of its own.

The tail table (`tail_twiddles`, after the powers in the same buffers) now holds, for each radix-8
pass, its seven powers for every `j`, laid out `[m][j]`: power `m` of group `j` of the pass with top
stage `S` is entry `2^lb - 2^S + m 2^(S - 3) + j`, sign included. The forward tail reads entry
`b - 2^s + m q8 + j` and the inverse tail `b - 2^(s + 2) + m q8 + j`, both with no negation. The
table has `2^lb` entries a field and direction where it had `2^(lb - 1)` (8 KiB for GF(M31^2) and
16 KiB for GF(M61^2) at `lb = 9`). The values the tail multiplies by are the same, so the words are
unchanged, bit for bit.

## How it was found

A timing-only variant (wrong results on purpose) replaced every tail twiddle read with a read of
entry `m q8 + j` of the old table, with no negation: the tail took 6 to 8% less at every length
(72,000,007: 291.5 to 275.2 µs) and a squaring 2.0 to 4.3% less.

## Speed

`dispatch_probe`, 1,000 squarings (`PROBE_SQUARINGS=1000`), the binary of the branch before this
change against this one, alternating, three rounds each, median, RTX 4070 Laptop (NVIDIA 620.73.04,
Linux / Vulkan), µs per squaring, and the tail stage (GPU timestamps):

| p | before | after | | tail before | tail after |
|---|---|---|---|---|---|
| 4,500,007 | 61.7 | 59.4 | -3.7% | 26.7 | 24.7 |
| 13,466,917 | 176.9 | 172.8 | -2.3% | 61.9 | 58.2 |
| 37,156,667 | 443.6 | 432.6 | -2.5% | 147.4 | 137.7 |
| 72,000,007 | 1,009.2 | 967.2 | -4.2% | 290.2 | 275.3 |
| 140,000,023 | 2,344.8 | 2,327.5 | -0.7% | 615.6 | 612.3 |

Every round of this change was faster than every round before it at every length but 72,000,007,
where one round before (972.8) beat one after (994.8); the tail stage there took 15 µs less in every
round. The other stages are unchanged. The exact change reaches the timing-only variant's figures.

## Correctness

- Unit tests: `the_tail_twiddles_are_the_powers_each_tail_pass_uses` checks every entry's exponent
  at every length from 2 to 2^23 points, with the negation as a half turn;
  `the_tails_cheap_twiddles_are_one_i_and_r` now checks `i`, `r` and their inverses in the powers
  (the radix-8 butterflies' fixed rotations), that the negation maps `i` to `-i`, and the top pass's
  last entry in both fields. The `kernel::mersenne` unit tests (22) pass; naga validates every
  stage in both `Int64Mode` forms.
- RTX 4070 Laptop: the whole `mersenne_engine` suite with `--include-ignored`, 32 passed, 0 failed,
  word for word against the CPU twin in both `Int64Mode` forms.

## Tried and dropped (same session, same laptop, against the branch before this change)

- `DERIVE_POWERS_MIN_LOG2M` 21 to 20 (the inverse first pass multiplies out `a^2`, `a^3` at 72M):
  exact (engine suite 32/32), `DitCarry24` 245 to 234 µs but `DifLoad24` 189 to 196 in every round
  (likely because the powers table is then no longer warm in L2 for it), about -5 µs a squaring,
  rounds overlapping.
- Every one-field head pass multiplying out `a^2`, `a^3`: +0.7 to +4.5% a squaring.
- `cmul31` with one reduction a part (`red31w` of `rr + M31 2^31 - ii` and `ri + ir`, two
  conditional subtractions where there are six): exact, 0.0 to -0.6%, within noise. A timing-only
  ceiling with no GF(M31) conditional subtractions at all was -1.9 to -4.6%; the extra 64-bit adds
  and folds cost about what the selects saved.

## On AMD (2026-12-21)

The same `dispatch_probe` comparison on a Radeon RX 6700 XT (driver 32.0.21045.16010, Windows 11 /
Vulkan), alternating, three rounds each, median, µs per squaring. "Before" is the branch two commits
back (the GF(M61) folded products), so "after" also includes the `csq61` change before this one,
which measured within noise on NVIDIA:

| p | before | after | | tail before | tail after |
|---|---|---|---|---|---|
| 4,500,007 | 103.8 | 103.6 | -0.2% | 47.6 | 45.1 |
| 13,466,917 | 339.4 | 331.5 | -2.3% | 98.5 | 93.4 |
| 37,156,667 | 713.4 | 699.6 | -1.9% | 223.6 | 213.3 |
| 72,000,007 | 1,397.4 | 1,370.3 | -1.9% | 431.9 | 412.7 |
| 140,000,023 | 2,915.5 | 2,868.1 | -1.6% | 861.2 | 830.4 |

From 13,466,917 up every round after was faster than every round before; at 4,500,007 the rounds
overlap. The `mersenne_engine` suite with `--include-ignored` passed there too, 32 of 32.

The 6700 XT runs each stage 1.3 to 2.8 times its memory stand-in, where the 4070 Laptop runs close to
it, so the arithmetic, not memory, sets its pace. The driver's own ISA for the tail (compiled through
the installed driver with `VK_KHR_pipeline_executable_properties`, nothing dispatched, with wgpu's
naga options for a device with `robustBufferAccess2`) has 6,935 vector instructions: 556 32-bit
multiplies (one `v_mul_lo_u32` and one `v_mul_hi_u32` a 32 x 32 -> 64 product, none wasted), about
780 selects, about 390 64-bit operations and 288 `v_min_u32`, the bounds clamps on workgroup-memory
indices (one for each of the 564 32-bit tile reads and writes, which naga cannot prove in range). It
uses 124 VGPRs and is compiled as wave64; the other stages are wave32.

## Tried and dropped on both vendors (2026-12-21, against this change)

- `canon61`, a final reduction with no compare (`u = t + 1`, `(u & M61) + (u >> 61) - 1`, exact for
  `t < 2 M61`) in place of `red61`, `add61` and `mul61`'s compare and select: exact (a new unit test,
  and the engine suite 32/32 on both GPUs), but slower. On the 6700 XT it cut the tail's 64-bit
  compares from 190 to 62 and its selects from 778 to 522, yet added about 5% vector instructions
  (both counted with storage-buffer clamps on, the same for both),
  and a squaring took 0.8 to 3.1% longer (tail 2 to 4%). On the 4070 Laptop the squaring moved -1.2
  to +1.0% and the tail 0.2 to 1.0% longer. A 64-bit compare is not slow on RDNA 2: there, time
  follows the instruction count.

## Not tested

No browser run, and no Intel or Apple run. The full workspace suite passed on the RTX 4070 Laptop
(484 passed, 0 failed, 8 ignored).
