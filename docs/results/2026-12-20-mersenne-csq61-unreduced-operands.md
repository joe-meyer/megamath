# Mersenne engine: unreduced operands in the GF(M61^2) square (2026-12-20)

`csq61` squares a GF(M61^2) value as `(re + im)(re - im) + 2 re im i`. It reduced the sum and the
difference before the first product (`add61`, a 64-bit compare and select; `sub61`, a select), and
doubled the second product with a rotation (`shl61`). Now its operands stay unreduced:

    csq61(a) = (mul61(re + im, re + M - im), mul61(2 re, im))

With `re` and `im` reduced, `re + im`, `re + M - im` and `2 re` are all below `2 M < 2^62`, which is
what `mul61` takes, and `mul61` reduces its result, so the values are the same. Both `Int64Mode` forms
change the same way. `csq61` runs only in the tail's pair step (`pairsq61`, twice per pair of mirror
frequencies).

## Speed

`dispatch_probe`, 1,000 squarings (`PROBE_SQUARINGS=1000`), the binary of the folded-products branch
against this one, alternating, three rounds each, median, RTX 4070 Laptop (NVIDIA 620.73.04, Linux /
Vulkan), µs per squaring:

| p | before | after | |
|---|---|---|---|
| 4,500,007 | 62.0 | 61.9 | -0.2% |
| 13,466,917 | 177.7 | 176.6 | -0.6% |
| 37,156,667 | 444.1 | 444.0 | -0.0% |
| 72,000,007 | 986.5 | 985.2 | -0.1% |
| 140,000,023 | 2,350.3 | 2,346.8 | -0.1% |

The rounds of the two binaries overlap at every length, so this is within noise. The tail stage takes
at most 0.9% less (13,466,917: 62.6 to 61.9 µs; 37,156,667: 149.6 to 148.3 µs). The pair step is a
small part of the tail: the squaring runs once per pair, after nine or more butterfly stages.

## Correctness

- New unit test `the_complex_square_with_unreduced_operands_is_exact`: the Rust model of the shader
  arithmetic (`lazy::csq`, checked `u64` operations, asserting the operand bounds) against the exact
  square, over the extremes and pseudo-random reduced values. The `kernel::mersenne` unit tests (22)
  pass; naga validates every stage in both forms.
- RTX 4070 Laptop: the whole `mersenne_engine` suite with `--include-ignored`, 32 passed, 0 failed,
  word for word against the CPU twin in both `Int64Mode` forms.

## Not tested

No browser run, no AMD, Intel or Apple run, and no full workspace suite.
