# Mersenne engine: three rows by default where they are faster (2026-12-19)

`MersenneEngine::new_async` (and so `prp3_async`, `prp3_checked_async`, the CLI and the browser build)
now builds the transform with `Ibdwt::fastest(p)`: the shortest of the power-of-two and `3 * 2^k` word
lengths (`Ibdwt::shortest`) where that was measured faster, the power of two otherwise.

## Rule

Three rows when `Ibdwt::shortest(p)` picks them and

- `p >= THREE_ROW_MIN_P` (5,000,000), and
- not (wide, 64-bit words and `log2n > WIDE_THREE_ROW_MAX_LOG2N` (19)).

Everything else, including every exponent under 5M, runs the same transform as before.

## Measurements

RTX 4070 Laptop GPU (NVIDIA 620.73.04, Vulkan), `rows_bench` (a throwaway example, not committed):
`MersenneEngine::with_ibdwt_async` with `Ibdwt::new(p)` ("power of two") and the shortest three-row
transform ("three rows"), 100 squarings a run, median of 5 runs, medians of 3 invocations, us a
squaring. The words are the average bits a word, `31` being the limit of the narrow ones.

| p | power of two | three rows | | bits a word (three rows) |
|---|---|---|---|---|
| 3,000,000 | 2^17: 97.4 | 3 * 2^15: 93.1 | -4.4% | 30.5 |
| 5,000,000 | 2^18: 172.9 | 3 * 2^16: 143.3 | -17.1% | 25.4 |
| 7,000,000 | 2^18: 168.6 | 3 * 2^16: 146.0 | -13.4% | 35.6 (wide) |
| 10,000,000 | 2^19: 319.4 | 3 * 2^17: 246.1 | -22.9% | 25.4 |
| 14,000,000 | 2^19: 321.6 | 3 * 2^17: 255.1 | -20.7% | 35.6 (wide) |
| 20,000,000 | 2^20: 609.9 | 3 * 2^18: 474.2 | -22.2% | 25.4 |
| 28,000,000 | 2^20: 619.7 | 3 * 2^18: 505.1 | -18.5% | 35.6 (wide) |
| 40,000,000 | 2^21: 1,291.5 | 3 * 2^19: 970.5 | -24.9% | 25.4 |
| 55,000,000 | 2^21: 1,282.2 | 3 * 2^19: 1,053.4 | -17.8% | 35.0 (wide) |
| 75,000,000 | 2^22: 3,173.6 | 3 * 2^20: 2,732.1 | -13.9% | 23.8 |
| 90,000,000 | 2^22: 3,166.3 | 3 * 2^20: 2,724.7 | -13.9% | 28.6 |
| 97,000,000 | 2^22: 3,186.7 | 3 * 2^20: 2,731.0 | -14.3% | 30.8 |
| 108,000,000 | 2^22: 3,149.3 | 3 * 2^20: 3,400.5 | +8.0% | 34.3 (wide) |
| 150,000,000 | 2^23: 7,022.1 | 3 * 2^21: 6,182.0 | -12.0% | 23.8 |
| 200,000,000 | 2^23: 7,353.8 | 3 * 2^21: 7,126.2 | -3.1% | 31.8 (wide) |
| 290,000,000 | 2^24: 16,373.5 | 3 * 2^22: 14,902.8 | -9.0% | 23.0 |
| 360,000,000 | 2^24: 17,049.3 | 3 * 2^22: 14,820.5 | -13.1% | 28.6 |
| 420,000,000 | 2^24: 16,876.0 | 3 * 2^22: 17,066.0 | +1.1% | 33.4 (wide) |

(The rows between 14M and 55M with wide words are the same as in the rule: at those lengths 64-bit
words still cost little. From 3 * 2^20 words they cost the lead, hence the 19.) A paired rerun of the
chosen cases with the final build, five rounds, power of two against three rows: 12M -22.0%,
28M -19.3%, 55M -18.8%, 97M -11.4%, 150M -11.9% (the power of two at 150M varied between 6,391 and 7,882
us a run, the three-row transform between 5,953 and 6,148).

## Checks

- `the_engine_runs_three_rows_where_they_are_faster` (CPU): the rule on 23 exponents.
- `the_default_engine_runs_three_rows_where_they_are_faster` (GPU): `new_in_async` at 4,000,037 (one row),
  6,000,001 and 10,000,001 (three), two squarings word for word against the CPU twin of the transform
  it chose, both forms.
- `three_row_runs_are_checked_like_one_row_runs`: the Gerbicz-Li verification on a three-row engine
  passes and fails as at one row, and the checked run (`prp3_checked_on_async`, the checked run on an
  engine you built) gives 9 for M607, M1279, M2203 and M4253 and recovers from one injected fault in
  the state and in the check product, in both forms.
- Browser: the Claude desktop app's built-in browser pane (Chrome 156.0.8078.129, Windows 11, emulated
  64-bit form): the existing `engines.html` (23 runs ok), and `mersenne_square_mul_hex` called from the
  console at p = 4,000,037 (one row), 6,000,001, 10,000,001 and 28,000,001 (three rows; the last with
  35-bit words): the squarings and the product agree with BigInt on random operands.

## Not done

- Exponents between 3M and 5M and under 3M: not measured at three rows beyond 3M (-4%) and the tail-only
  lengths; they keep the power of two.
- A wide-word three-row length (3 * 2^20 and up) could be made faster; its carry and DFT stages move
  twice the bytes (see `2026-12-19-mersenne-three-row-dft.md`).
