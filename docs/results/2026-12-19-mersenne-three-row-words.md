# Mersenne engine: the word stages at 3 * 2^k words (2026-12-19)

The stages that touch the words (`Stage::Load`, `Stage::Carry1`, `Stage::Carry2`) now lay out and
carry the words of a transform of `3 * 2^k` words, as the CPU twin (`Ibdwt::with_rows`, see
`2026-12-18-mersenne-three-rows.md`) does. The transform stages are not changed: the engine still
builds `Ibdwt::new(p)`, a power of two of one row, and refuses a transform of three.

## What changed

- `Stage::source_rows(mode, words, rows)` (`rows` 1 or 3) is `Stage::source` with the word layout of
  `rows` rows. `Stage::source` is `source_rows(.., 1)`.
- The layout is a constant of the source (`const ROWS`), not a field of the parameter block. The
  first version tested `rows` from the block at run time, and that cost the power-of-two engine
  4% to 10% a squaring at 1.26M to 37M (first columns), because `start` runs for every word in the carry
  passes and the folded first and last passes. A constant gives the code it had.
- The boundary of word `j` is `ceil(j p / n) = floor(floor((j p + n - 1) / 2^log2n) / rows)`: the
  shift the shaders had, then a division by the constant 3 for three rows. `s_j = n start(j) - j p`
  multiplies by 3 with a shift and an add. `log2n` is the words in a row, so the weights' rotation
  `unshift` (`2^-(log2n + 1)`) is unchanged: the factor 3 of the scale is the `3^-1` of the CPU twin,
  which belongs with the 3-point DFT in the passes that will run it.
- In the emulated-64-bit form `(j p + n - 1) >> log2n` stays a `u32`: at `j = n` it is `3 p + 2`,
  below 2^32 while `p` is at most 427,819,008, the largest exponent of any length
  (`the_three_row_exponents_keep_start_in_a_u32`).

## Checks

On an RTX 4070 Laptop GPU (NVIDIA 620.73.04, Vulkan), `the_word_stages_match_the_cpu_twin_at_three_rows`
runs the real `Load`, `Carry1` and `Carry2` shaders, in both `Int64Mode` forms, over three inputs each
(random words with carries, all words at the top, all at the bottom):

- the weighted values `Load` writes equal the CPU twin's, word for word, in both fields;
- with the transform's scale put back on the host (a rotation by `log2n + 1`), the words
  `Carry2` leaves equal `Ibdwt::carry`'s, word for word, or both flag a carry past a chunk; below
  `p` = 200,000 they are also the same number mod `2^p - 1`;
- 14 shapes: three rows at `(p, log2n)` = (127, 2), (521, 4), (4001, 5), (4423, 6), (86,243, 10),
  (1,257,787, 14), (40,000,001, 19), (110,100,480, 20), (217,055,232, 21) and (427,819,008, 22, the
  most one binding holds), narrow and wide words, and one row (powers of two) at 2^12 to 2^22 for
  comparison. Run with the layout forced to one row, the first three-row case fails at word 0.

The whole workspace suite passed on the RTX 4070 Laptop (473 tests before, 477 with these: 0 failed, 7
ignored), and the three ignored engine tests passed separately. On a Radeon RX 6700 XT (Vulkan,
driver 32.0.21045.16010, Windows 11) the new test and the engine suite passed (24 passed, 0 failed,
3 ignored).

Speed of the power-of-two engine, `dispatch_probe` (`PROBE_SQUARINGS=500`), us a squaring, the
engine before this change (#92) and after, alternating order, 6 rounds, same GPU and driver:

| p | #92 | run-time `rows` | #92 (second run) | constant `rows` (this) |
|---|---|---|---|---|
| 1,257,787 | 47.2 | 51.7 (+9.7%) | 47.1 | 47.6 (+1.0%) |
| 13,466,917 | 301.1 | 319.5 (+6.1%) | 300.6 | 300.8 (+0.1%) |
| 37,156,667 | 595.2 | 621.4 (+4.4%) | 594.2 | 594.5 (+0.1%) |
| 72,000,007 | 1,342.9 | 1,327.3 (-1.2%) | 1,348.6 | 1,288.3 (-4.5%) |
| 140,000,023 | 3,131.2 | 3,142.5 (+0.4%) | 3,130.4 | 3,136.2 (+0.2%) |

At 72M the totals swing between two levels run to run, as they did in earlier measurements; the
others are within noise.

## Not done

The transform stages (middle passes, tail) still run one row, and the first and last passes still
read and write the words themselves. The 3-point DFT fused into those two passes is the next step;
this change is the layout it needs.
