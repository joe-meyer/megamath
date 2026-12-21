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

## Not tested

No browser run, no AMD, Intel or Apple run, and no full workspace suite.
