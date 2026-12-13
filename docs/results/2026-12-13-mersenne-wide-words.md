# Mersenne engine: 64-bit words up to the proven bound (2026-12-13)

After packing (`2026-12-13-mersenne-packed.md`), the length of a squaring was set by a 31-bit cap on
the words: they were stored as `i32`. The convolution bound in `arith::mersenne::max_bits` allows
more, `(90 - log2 n) / 2` bits: 44 at 4 words, 39 at 2^12, 36 at 2^17, 34 at 2^22, 33 at 2^23 and
2^24. Words wider than 31 bits are now stored as 64-bit integers, so an exponent whose words need
32 to `max_bits` bits runs at half the length.

## The bound

A word of at most `B` bits is balanced, `|x_j| <= 2^(B - 1)`. After the weights are undone, each
coefficient of the weighted cyclic convolution is a sum over the `n` pairs `i + l = k (mod n)` of
`x_i x_l 2^(e_il)`, where `e_il` is 0 or 1. So
`|c_k| <= n 2^(2B - 2) 2 = 2^(log2 n + 2B - 1)`, and `B = (90 - log2 n) / 2` keeps that at most 2^89.
The CRT recovers every `|c| < M31 M61 / 4`, about 2^90, so there is room to spare.

This is a proof, not a measurement. Unlike gpuowl's 40-bit words, it needs no round-off monitor.
`lengths_follow_the_rules` checks that each `max_bits` is the largest `B` with `log2 n + 2B - 1 <= 89`.

## What changed

- **`arith::mersenne`:**
  - the CPU twin's words are `i64` everywhere, in `to_words`, `value`, `square`, `mul`, `carry` and `split`;
  - `max_bits` no longer caps at 31;
  - `Ibdwt::word_width()` is `WordWidth::Wide` when some word has more than 31 bits;
  - `to_field` reduces a wide word into GF(M31).
- **`kernel::mersenne`:**
  - `Stage::source` takes the `WordWidth`;
  - only `Load`, `Carry1` and `Carry2` depend on it;
  - with narrow words their source is the same as before, byte for byte;
  - wide words are `array<i64>`, or `array<vec2<u32>>` in the emulated form, with a split (`splitw`) that keeps the digit as 64 bits;
  - the wide `Load` folds `|d| < 2^44` into GF(M31) with one fold and one conditional subtraction.
- **`executor::gpu::mersenne`:**
  - the word buffers, the staging buffer and the check's word vectors are sized by the width;
  - `set_words`, `set_check`, `words_async` and `check_words_async` take and return `i64`;
  - the engine converts to the GPU's layout.
- **Lengths:** `Ibdwt::new` still picks the shortest allowed length, which is now often a wide one:
  - from 130,023,425 to 142,606,336, the exponents run at 2^22 words instead of 2^23;
  - the largest exponent is 553,648,128 (2^24 words of 33 bits), up from 520,093,696.

## Correctness

- **CPU:**
  - the packed twin matches the full-length reference and `num-bigint` at every length both allow, narrow and wide, from 4 to 2^13 words;
  - a product of the extreme words, every word at the bottom of its range, is exact at the most bits a word: 44 at 2^2, 41 at 2^8, 39 at 2^12, 37 at 2^15 and 36 at 2^17;
  - `split` is exact from 8 to 44 bits;
  - `value` matches a big-integer sum at both extremes.
- **GPU** (`the_packed_engine_matches_the_unpacked_transform_word_for_word`):
  - native and emulated, on both GPUs;
  - squarings and products of random and extreme words;
  - narrow words at every tile and head-pass shape, as before;
  - wide words at M175 (2^2 words of 44 bits), M1279, M4423, 159,743 (2^12 of 39), 1,212,415 (2^15 of 37), 4,718,591 (2^17 of 36) and 9,437,183 (2^18 of 36).
- **Large lengths** (`large_lengths_match_the_cpu_twin`), against the full-length CPU reference on both GPUs:
  - narrow at 2^18, 2^20, 2^23 and 2^24 words;
  - wide at the most bits a word at 2^18, 2^22 (p 142,606,335), 2^23 and 2^24 (p 553,648,127);
  - at each wide size, the emulated form too, on the same input (run on the RTX 4070 Laptop).
- **Full suite** on the RTX 4070 Laptop: 446 passed, 0 failed, 7 ignored, no skips.
- **Browser** (Chromium 156, Windows, WebGPU on the RX 6700 XT, emulated form):
  - `engines.html?big=1` passed all 26 runs;
  - M521, M1279, M2203, M4423 and M9689 now use wide words, so that includes checked probable-prime tests on them;
  - `rust.html` passed.

## Measurements

`dispatch_probe`, `real` row, per squaring. "Before" is the packing build (8b13ae6). Each build ran two
alternating rounds, and each round is the median of 5 timings of 5,000 squarings (300 for p 140,000,023).

| | before | after |
|---|---|---|
| **RTX 4070 Laptop** | | |
| M756839 (2^15 words, narrow both) | 64.9, 67.2 µs | 66.8, 66.9 µs |
| M2976221 (2^17, narrow both) | 151.5, 149.9 µs | 148.9, 149.4 µs |
| p 1,200,007 (2^16 → 2^15 words) | 84.0, 84.2 µs | 69.6, 69.8 µs |
| p 4,500,007 (2^18 → 2^17) | 294.5, 302.5 µs | 152.0, 155.4 µs |
| p 140,000,023 (2^23 → 2^22) | 9,754, 9,813 µs | 5,051, 5,055 µs |
| **RX 6700 XT** | | |
| M756839 | 84.6, 82.2 µs | 83.6, 82.3 µs |
| M2976221 | 195.5, 193.2 µs | 194.3, 193.2 µs |
| p 1,200,007 | 101.3, 101.4 µs | 85.6, 84.0 µs |
| p 4,500,007 | 442.8, 438.7 µs | 201.7, 201.9 µs |

- RTX 4070 Laptop: NVIDIA 615.71.09, Ubuntu 26.04, Vulkan.
- RX 6700 XT: driver 32.0.21045.16010, Windows 11, Vulkan.

**Reading the table:**
- Exponents that keep narrow words are unchanged, as expected: their shaders are byte for byte the same. Checked by writing every `Stage::source` with narrow words, in both `Int64Mode`s (16 shaders), on this change and on the packing commit before it, and comparing the files: all identical.
- Halving the length saves 17% at 2^16 → 2^15, where launches and barriers are a large share. It saves about half where memory traffic dominates: from 2^18 → 2^17, where the dispatch count also falls from 8 to 6, and at 2^23 → 2^22.
- At p = 140,000,023 a squaring drops from 9.8 to 5.1 ms. A whole test there would take about 8 days on this GPU, down from about 16. That is extrapolated from the per-squaring time, not run.

**Whole checked runs**, `cargo run --release -p megamath --example mersenne_prp -- 132049 --engine` on the RTX 4070 Laptop (add `--emulated` for the emulated form). M132049 is prime and moves from 2^13 words of 16 or 17 bits to 2^12 words of 32 or 33 bits:

| | before | after |
|---|---|---|
| native | 8.0, 8.0 s | 7.9, 7.8 s |
| emulated | 10.9 s | 10.5 s |

At this size a squaring is mostly launches, so half the length gains little.
