# Mersenne engine: complex products from folded GF(M61) products (2026-12-20)

A GF(M61^2) product (`cmul61`, and `lcmul61` in the butterflies) is three GF(M61) products
combined: `re = rr - ii`, `im = k - rr - ii`. Each product (`mul61`) ended in a full reduction, a
fold of its 64-bit sum and then a conditional subtraction (a 64-bit compare and select), and the
combination took three more conditional subtractions (`sub61`).

The products now stop at the fold (`lmul61`, at most `M + 7`, `M` = 2^61 - 1), and the combination
is two reductions:

- `re = red61(rr + 2 M - ii)`: `ii <= M + 7 <= 2 M`, and the sum is below `3 M + 8 < 2^63`;
- `im = red61(k + 4 M - (rr + ii))`: `rr + ii <= 2 M + 14 <= 4 M`, and the sum is below
  `5 M + 8 < 2^64`.

`red61` of any `u64` is reduced, so the outputs are the values they were, and two compare-and-selects
replace six. `mul61` itself (used where one product is needed: `csq61`, the three-row DFT, the row
scale) is `lmul61` and the conditional subtraction, as before. Both `Int64Mode` forms change.

## How much there was to get

A timing-only copy (not exact: values `M` to `M + 7` can then reach a helper that needs reduced
operands) with `mul61` ending at the fold, its callers unchanged, was the bound measured first.
Below, `ceiling` is that copy.

## Speed

RTX 4070 Laptop GPU (NVIDIA 620.73.04, Vulkan, Linux). `dispatch_probe`, 1,000 squarings, the parent
branch's binary (radix-8 tail, [2026-12-19-mersenne-radix8-tail.md](2026-12-19-mersenne-radix8-tail.md))
and this one alternating, three rounds each (two for the ceiling), median, µs a squaring:

| p | words | before | after | | ceiling |
|---|---|---|---|---|---|
| 4,500,007 | 2^17 | 64.0 | 61.8 | -3.4% | 61.5 |
| 13,466,917 | 3 * 2^17 | 184.5 | 177.1 | -4.0% | 175.9 |
| 37,156,667 | 2^20 | 461.8 | 444.7 | -3.7% | 442.5 |
| 72,000,007 | 2^21 | 1,048.3 | 1,014.6 | -3.2% | 1,011.0 |
| 140,000,023 | 2^22 | 2,386.8 | 2,334.6 | -2.2% | 2,325.1 |

Every round of this branch was faster than every round of the parent at each size. Every stage with
products gains: at 72,000,007 the tail 303.1 to 293.4 µs, `Dif` 110.6 to 105.8, `Dit` 110.6 to
104.0, `DifLoad24` 197.7 to 189.6, `DitCarry24` 248.4 to 245.8.

## Correctness

- `kernel::mersenne` unit tests (21 passed), with a new one,
  `the_complex_product_with_folded_products_is_exact`: the Rust model of `cmul61` (checked `u64`
  operations, an assertion on every bound above) against the exact product over extreme and
  pseudo-random values. The models of `lcmul61` in the radix-4 and radix-8 butterfly tests use the
  same combination. naga validates every stage in both `Int64Mode` forms.
- RTX 4070 Laptop (Vulkan, Linux): the whole `mersenne_engine` suite with its 4 ignored tests
  (`large_lengths_match_the_cpu_twin` up to 2^24 words,
  `three_row_transforms_match_the_cpu_twin_at_millions_of_words`, the M756839 runs), 32 passed,
  0 failed. Both `Int64Mode` forms against the CPU twin, word for word.

## Not tested

Only an NVIDIA GPU ran this. No AMD, Intel or Apple GPU, no software rasteriser, and no browser
(the browser runs the emulated form, which changed too) have run it yet.
