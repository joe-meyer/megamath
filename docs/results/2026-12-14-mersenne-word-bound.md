# Mersenne engine: a tighter proven bound on bits a word (2026-12-14)

On the same RTX 4070 Laptop, PRPLL ran p = 37,156,667 in 2^20 words, about 35.4 bits a word.
megamath's rule (`max_bits`: at most `(90 - log2 n) / 2` bits in any word, so 35 at 2^20) sent it to
2^21 words, twice the transform. PRPLL sizes words for the typical coefficient, about 40 bits a word
at 2^20, and relies on its error check for the rare input that overflows. megamath keeps a proven
bound, so this change looks only for slack in the proof.

## The new rule

`arith::mersenne::max_exponent(log2n)`: a length of `2^log2n` words takes `p` up to
`(91 - log2n) 2^(log2n - 1)`, and at most 44 bits in any word (`MAX_WORD_BITS`, which the GPU's
wide-word arithmetic assumes). So the average word may have `(91 - log2n) / 2` bits: 35.5 at 2^20,
33.5 at 2^24. Two kinds of slack were in the old proof:

- **Each term by its own pair.** Word `j` starts at bit `s_j = ceil(j p / n)`. The term `x_i x_l` of
  coefficient `k` is at most `2^E` with `E = s_(i+1) + s_(l+1) - s_k - 2` (less `p` on a wrap). That
  is a whole number below `2p / n`, so `|c_k| <= n 2^(ceil(2p/n) - 1)`. The old proof gave every word
  the largest size, `|c_k| <= 2^(log2n + 2 ceil(p/n) - 1)`, which costs half a bit a word at even
  lengths.
- **The CRT's whole range.** `crt` (CPU and GPU alike) splits at `k = 2^30`, so it resolves every
  `c` from `-(2^30 - 1) M61` to `2^30 M61`, about `+-2^91`. The old proof assumed `M31 M61 / 4`, about
  2^90. With the full range, the condition is `log2n + ceil(2p/n) - 1 <= 90`, which gains a whole bit
  at odd lengths.

The words entering each transform are balanced within a batch too: `DifLoad`'s folded carry pass 2
re-splits every word it changes and flags a carry that runs past its chunk. So the proof's
`|x_j| <= 2^(b_j - 1)` holds at every squaring, not only after a settle. The largest carry the split
can now see is below 2^60 (it was 2^59), inside an `i64` and the emulated `W` alike.

| Words | Largest p, old rule | New rule | Gain |
|---|---|---|---|
| 2^19 | 18,350,080 | 18,874,368 | +2.9% |
| 2^20 | 36,700,160 | 37,224,448 | +1.4% |
| 2^21 | 71,303,168 | 73,400,320 | +2.9% |
| 2^22 | 142,606,336 | 144,703,488 | +1.5% |
| 2^23 | 276,824,064 | 285,212,672 | +3.0% |
| 2^24 | 553,648,128 | 562,036,736 | +1.5% |

An exponent in one of these windows runs at half the length it needed before. Outside them nothing
changes.

## Correctness

Before changing the rule, a throwaway experiment lifted the limit on the CPU twin. It squared and
multiplied with every word at the bottom and at the top of its balanced range (the worst case for
`|c_k|`), and with random words, against `num-bigint`. At the new limit every case was exact at 2^10,
2^16, 2^20 and 2^21 words. Over the limit, the extreme words went wrong from about 2 bits a word above
it, and random words held about 3 bits further. That is the typical-case slack PRPLL uses and this
rule does not.

In the tests:
- `mersenne_cpu`: the extreme-word product runs at each length's largest exponent, at even and odd
  lengths. A new test checks that the CRT resolves `+-2^90` and both ends of its range. The length
  rules test checks every length from 2^2 to 2^24 against the bound, at its largest exponent and one
  past it.
- `mersenne_engine`: the packed-against-unpacked test and the large test run at each length's largest
  exponent, the large one at 2^18 to 2^24 words and at p 37,156,667 in 2^20. Both `Int64Mode` forms
  match the full-length CPU reference word for word.

Results:
- RTX 4070 Laptop (driver 620.73.04, Vulkan, Linux): full suite 455 passed, 0 failed, 7 ignored; the
  ignored large test passed.
- Radeon 780M (RADV, Mesa 26.2.4, Linux): `mersenne_engine` 19 passed.
- RX 6700 XT (driver 32.0.21045.16010, Vulkan, Windows 11): `mersenne_engine` 19 passed.
- `engines.html?big=1` passed every run (28) in Chromium 156 on Windows 11 (WebGPU on the
  RX 6700 XT, emulated 64-bit).

## Speed

RTX 4070 Laptop (driver 620.73.04, Vulkan, Linux), `dispatch_probe` with `PROBE_SQUARINGS=500`.
Two rounds each, the previous binary (#83) and this one interleaved; µs per squaring:

| Exponent | Before | After | Faster |
|---|---|---|---|
| p 37,156,667 | 2^21 words: 1716.1 / 1722.3 | 2^20 words: 822.9 / 828.9 | 2.08x |
| p 72,000,007 | 2^22 words: 3733.1 / 3680.4 | 2^21 words: 1714.7 / 1790.1 | 2.12x |

PRPLL's M31+M61 mode took 242 µs an iteration at p 37,156,667 on this laptop (2026-12-14, before
this change), so megamath is still about 3.4 times slower there. Its words are no longer the
difference: the rest is memory traffic, the next thing to work on.
