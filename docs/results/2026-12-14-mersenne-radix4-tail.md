# Mersenne engine: two tail stages between barriers (2026-12-14)

After the planar tile and the compact tail twiddles
(`2026-12-13-mersenne-stage-times.md`), the tail was still the largest stage: 34% to 61% of a
squaring on an RTX 4070 Laptop, at 1.8 to 2.1 times its memory-only floor. It ran its 9 forward and
9 inverse butterfly stages one at a time. Each stage is a round trip through the workgroup tile and
ends in a workgroup barrier.

## The change

The tail now runs two stages between barriers (radix 4). Each invocation takes the four points of
a group of `2^s`, at `i0`, `i0 + h/2`, `i0 + h` and `i0 + 3h/2`. It does stage `s`'s two
butterflies, then stage `s - 1`'s two, in registers, and writes the four points back once. The
forward stages pair `(lb, lb - 1)`, `(lb - 2, lb - 3)` and so on down, and the inverse stages
`(1, 2)`, `(3, 4)` and so on up. When the block's `lb` is odd, stage 1 runs alone, last going
forward and first going back. A 2^9-point block now has 5 forward and 5 inverse barriers, down from
9 and 9, and half the tile loads and stores.

The operations, their order and the twiddles are those of the stages one at a time, so the words
are the same bit for bit. Three twiddles per invocation come from the compact tail table: `w_s^j`
and `w_s^(j + h/2)` for stage `s`, and `w_(s-1)^j` for stage `s - 1`. `dispatch_probe`'s tail
stand-in makes the same accesses.

## Correctness

`the_packed_engine_matches_the_unpacked_transform_word_for_word` now covers a single tail block of
every size from 2 to 2^10 points, so both parities of `lb` and every pairing. It checks squarings
and the check product's multiply, in both `Int64Mode` forms, against the CPU twin's unpacked
transform.
- `mersenne_engine`: 19 passed, 0 failed, 3 ignored on an RTX 4070 Laptop (driver 620.73.04, Vulkan,
  Linux), a Radeon 780M (RADV, Mesa 26.2.4, Linux) and an RX 6700 XT (driver 32.0.21045.16010,
  Vulkan, Windows 11).
- The ignored large test (up to 2^24 words) passed on the 4070.
- `engines.html?big=1` passed every run (28) in Chromium 156 on Windows 11 (WebGPU on the
  RX 6700 XT, emulated 64-bit).

## Speed

RTX 4070 Laptop (driver 620.73.04, Vulkan, Linux), `dispatch_probe` with `PROBE_SQUARINGS=1000`
(`300` for p 140,000,023). Two rounds each, with the previous binary (#82) and this one
interleaved; µs per squaring. "Saved" compares the means of the two rounds.

| Exponent | Words | Before | After | Saved |
|---|---|---|---|---|
| M216091 | 2^13 | 42.4 / 44.0 | 38.9 / 40.8 | 8% |
| p 1,257,787 | 2^16 | 64.4 / 65.6 | 62.0 / 61.8 | 5% |
| p 4,500,007 (64-bit words) | 2^17 | 124.6 / 124.2 | 116.5 / 116.4 | 6% |
| p 12,000,007 | 2^19 | 447.6 / 447.9 | 394.2 / 410.8 | 10% |
| p 140,000,023 (64-bit words) | 2^22 | 3967.1 / 3993.5 | 3688.7 / 3891.8 | 5% |

The whole-squaring times drift by several percent between sessions on this laptop: #82's binary
took 414 to 419 µs at p 12,000,007 the night before, and 448 µs here. So compare within a table,
not across notes. The per-stage GPU times are steadier. The tail stage, from round 1's stage tables:

| Exponent | Tail before (µs) | Tail after (µs) | Saved | Tail floor after (µs) |
|---|---|---|---|---|
| M216091 | 24.2 | 21.5 | 11% | 8.8 |
| p 1,257,787 | 27.7 | 24.2 | 13% | 11.7 |
| p 4,500,007 | 54.4 | 48.4 | 11% | 19.1 |
| p 12,000,007 | 166.3 | 145.7 | 12% | 64.3 |
| p 140,000,023 | 1,185.9 | 1,057.9 | 11% | 484.7 |

A full checked run of M1257787 (`mersenne_prp 1257787 --engine`, Gerbicz-Li on) took 80.5 s
against 84.6 s with #82, both "probably prime" with 3 verifications passed.

The tail is now 2.1 to 2.5 times its floor: the floor fell by more than the tail did. So what is
left of it is most likely arithmetic (not measured apart). It is still 32% to 58% of a
squaring.

Not measured: speed on the Radeon 780M, the RX 6700 XT (a game was using it) and in browsers.
