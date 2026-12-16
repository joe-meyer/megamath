# Mersenne engine: true radix-4 quads and free eighth roots in the tail (2026-12-15)

#83 made the tail run two butterfly stages between barriers ("quads"), but each quad still did the
two stages one at a time, with four complex products. #86 dropped the products by stage 1's and
stage 2's twiddles (1 and ±i). This change rewrites each quad as one radix-4 butterfly. The general
quads need three products instead of four, and the quads of stages 2 and 3 need none.

## Three products a quad

In a forward quad of stages `s` and `s - 1`, let `a = w^j` be stage `s`'s twiddle for the first
pair (`w` the root of order `2^s`). Stage `s`'s second pair has twiddle `a w^(2^(s - 2)) = a i`, and
stage `s - 1`'s twiddle is `a^2`. With `d = x0 - x2` and `e = i (x1 - x3)` (a swap and a negation),
the four outputs are:

- `(x0 + x2) + (x1 + x3)`
- `((x0 + x2) - (x1 + x3)) a^2`
- `(d + e) a`
- `(d - e) a^3`

The old order multiplied by `a`, `a i`, `a^2` and `a^2`. Now it is `a`, `a^2` and `a^3`. The
inverse quads are the same in mirror image. With `a` stage `s + 1`'s twiddle and `t = x1 a^2`,
`p = x2 a` and `q = x3 a^3`, the outputs are `x0 + t ± (p + q)` and `x0 - t ± (-i)(p - q)`.

The tail's compact table holds `w^0` to `w^(b/2 - 1)` for its blocks of `b` points, and `a^3 = w^(3j)`
can lie past the half turn. There, `w^(t + b/2) = -w^t`: the quad reads entry `t - b/2` and swaps
two operands of a subtraction (forward: `e - d` in place of `d - e`; inverse: `p + q` and `p - q`
trade places). A `select` does the swap, so there is no branch and no extra field operation. The
table is unchanged.

## The eighth roots are shifts

Stage 3's twiddles include the eighth root of unity `r` with `r^2 = i`. In GF(M31^2) and GF(M61^2),
2 has a square root that is a power of 2, so `r = 2^k (1 + i)`, with `k = 15` and `k = 30`:
`(2^k (1 + i))^2 = 2^(2k + 1) i = 2^q i = i`. The tables hold exactly that root, with that sign.
The new unit test `the_tails_cheap_twiddles_are_one_i_and_r` checks it at every length from 4 to
`2^14` points, at `2^18` and at `2^23`. Multiplying by `r` is one add, one subtract and two
rotations by `k` bits (`cmulr`); multiplying by `r^-1 = 2^k (1 - i)` is the same (`cmulnr`).

So in the quads of stages 2 and 3 (blocks of odd log2 size, which every transform from `2^11`
points uses) `a`, `a^2` and `a^3` are `r^j`, `i^j` and `(i r)^j` for `j` in `{0, 1}`. Those quads do
no field products. Each lane computes the product by `r` and keeps it only when `j = 1` (`csel`),
because `j` alternates between neighbouring lanes.

The values are the same field elements, reduced the same way, so the words are unchanged, bit for
bit. #86's `cmulif` and `cmulnif` are replaced by `csel`, and its test
`the_tails_trivial_twiddles_are_one_and_i` is now `the_tails_cheap_twiddles_are_one_i_and_r`.

## Correctness

- `the_tails_cheap_twiddles_are_one_i_and_r` (unit test, above).
- `the_field_products_match_the_cpu_at_the_edges` (GPU, both `Int64Mode` forms) now also checks
  `cmulr`, `cmulnr` and `csel` against `arith::gfq`, on every complex pair built from edge values and
  on random pairs.
- `mersenne_engine` (both forms against the CPU twin, word for word) passed 22 tests on:
  - the RTX 4070 Laptop (driver 620.73.04, Vulkan, Linux);
  - the Radeon 780M (RADV, Mesa 26.2.4, Linux);
  - the RX 6700 XT (driver 32.0.21045.16010, Vulkan, Windows 11);
  - llvmpipe (LLVM 22.1.2, Mesa 26.2.4, Linux), in a debug build as CI runs it, in 99 s.

  Its exponents give tail blocks of `2^1` to `2^10` points, both odd and even. Blocks of `2^4`
  points and up reach the swap past the half turn in both directions. The ignored large test passed
  on the RTX 4070 Laptop at every length from `2^18` to `2^24` words, in both forms.
- RTX 4070 Laptop: the full suite passed 460 tests, with 0 failed and 7 ignored.
- `engines.html?big=1` passed every run (28) in Chromium 156 on Windows 11 (WebGPU on the RX 6700 XT,
  emulated 64-bit). Every result equals the BigInt oracle.

## Speed

RTX 4070 Laptop (driver 620.73.04, Vulkan, Linux), `dispatch_probe` with `PROBE_SQUARINGS=500`.
Two rounds each, #86's binary and this one interleaved. The first columns are µs per squaring, and
the tail column is the tail stage's GPU time (mean of the two rounds):

| p | Words | #86 | This | Tail |
|---|---|---|---|---|
| 216,091 | 2^13 | 40.1 / 38.1 | 36.5 / 36.4 | 18.6 → 16.6 |
| 1,257,787 | 2^16 | 55.1 / 56.4 | 53.1 / 54.6 | 21.0 → 19.1 |
| 4,500,007 | 2^17 | 104.6 / 104.7 | 100.7 / 102.4 | 39.6 → 35.4 |
| 13,466,917 | 2^19 | 362.3 / 359.7 | 341.0 / 343.0 | 120.6 → 107.6 |
| 37,156,667 | 2^20 | 713.2 / 720.0 | 681.4 / 687.0 | 225.2 → 200.9 |
| 72,000,007 | 2^21 | 1560.6 / 1537.0 | 1423.8 / 1512.1 | 435.7 → 388.6 |
| 140,000,023 | 2^22 | 3438.7 / 3449.8 | 3320.8 / 3461.0 | 926.3 → 854.8 |

The tail takes 9–11% less time. No other stage changes (within 1%). A squaring takes 3–7% less
time. At 140,000,023 the tail times were noisy in both builds (874.7 to 977.9 µs for #86, 818.2 to
891.3 for this one), and the squaring is within noise. At that size the tail is limited by DRAM:
the data, 48 MB, no longer fits in the 4070's 32 MB L2.
