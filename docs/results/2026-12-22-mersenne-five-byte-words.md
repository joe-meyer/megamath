# Mersenne engine: five-byte words (2026-12-22)

A word of 32 bits or more was stored in eight bytes, although the longest at any length from 2^11
words up has 40 bits, and 34 to 36 at 13M to 140M. Words of 32 to 40 bits now take five
(`WordWidth::Medium`): the low 32 bits of the `n` words first, then their top bytes, four words to a
`u32`, in the same buffer. Words of 41 to 44 bits, which only transforms of under 2^11 words have,
keep eight bytes, and words of up to 31 bits keep four. Balanced digits of `b <= 40` bits are in
`-2^(b-1)..2^(b-1)`, exactly a signed 40-bit integer, so the words are the same.

Five bytes rather than four and a half: an invocation of `Stage::DitCarry24` ends with four words,
whose four top bytes are one `u32` that no other invocation writes. With half a byte each, two
invocations would share it.

## How it was found

A timing-only variant (wrong words on purpose, RTX 4070 Laptop, median of 3 runs of 1,000 squarings)
masked the indexes of the words and of the powers tables, so a squaring kept its accesses and
arithmetic and touched fewer bytes:

| p | words at half size | powers tables small | both |
|---|---|---|---|
| 37,156,667 | -8.0% | -2.1% | -9.2% |
| 72,000,007 | -6.7% | -8.4% | -13.4% |
| 140,000,023 | -3.5% | -5.2% | -8.2% |

At 37,156,667 `Stage::DifLoad` was not masked. There is no step where a squaring's data drops under
the 32 MB of L2: the time follows the bytes moved.

## Speed

`dispatch_probe` (`PROBE_SQUARINGS=1000`), median of 4 runs, alternating the builds with and without
the change, µs per squaring. 13,466,917, 28,000,001 and 108,000,001 are three-row lengths.

RTX 4070 Laptop (Vulkan, NVIDIA 620.73.04, Linux):

| p | before | after | change |
|---|---|---|---|
| 13,466,917 | 164.2 | 164.5 | +0.2% |
| 28,000,001 | 328.5 | 328.1 | -0.1% |
| 37,156,667 | 421.6 | 406.8 | -3.5% |
| 72,000,007 | 990.6 | 953.0 | -3.8% |
| 108,000,001 | 2,257.3 | 2,184.4 | -3.2% |
| 140,000,023 | 2,328.4 | 2,251.0 | -3.3% |

From 37,156,667 up every run after was faster than every run before, but for one at 72,000,007
(1,042 µs).

Radeon RX 6700 XT (Vulkan, AMD driver 32.0.21045.16010, Windows 11):

| p | before | after | change |
|---|---|---|---|
| 13,466,917 | 295.1 | 294.5 | -0.2% |
| 28,000,001 | 595.1 | 593.7 | -0.2% |
| 37,156,667 | 680.7 | 673.9 | -1.0% |
| 72,000,007 | 1,338.6 | 1,330.5 | -0.6% |
| 108,000,001 | 2,331.4 | 2,315.4 | -0.7% |
| 140,000,023 | 2,832.1 | 2,798.4 | -1.2% |

## Tried and dropped (RTX 4070 Laptop)

- Reading the low halves two or four at a time in `DifLoad` and `DifLoad24`: +0.1 to +2.3%.
- Writing them two or four at a time in `DitCarry24`: -0.4 and -0.5% at 37,156,667, no clear change at
  72,000,007 and 140,000,023. The top bytes would then be components of a vector that other
  invocations write too, which WGSL does not promise is safe.
- Three other ways to write the top bytes in `Dft3Carry`. Packing them inside the loop that writes the
  low halves made a squaring 1.1 to 1.6% slower at 13,466,917 and 28,000,001; packing them in the
  carry chain, or there and storing them after, 0.1 to 0.7%.

## A compiler trap

naga's SPIR-V for `i64(x)` of a `u32` is `OpSConvert`, which sign-extends `x`. The halves are joined as
`u64` instead.

## Correctness

- The whole `mersenne_engine` suite with `--include-ignored`: 33 passed, 0 failed, on both the RTX 4070
  Laptop and the RX 6700 XT, both `Int64Mode` forms word for word against the CPU twin. It covers
  the extreme words at 40 bits (p 161,792) and eight-byte words at 2^2 and 2^10 words and in three rows.
- New CPU test `every_word_width_encodes_and_decodes_its_extreme_words`.
- The workspace suite on the RTX 4070 Laptop: 487 passed, 0 failed, 8 ignored.
- Chrome 156 on the RX 6700 XT (emulated 64-bit form): `engines.html?big=1` passes; squarings and a
  product equal BigInt at p = 161,792, 1,245,184, 9,568,256, 13,466,917, 28,000,001, 37,156,667,
  72,000,007 and 108,000,001; `rust.html?bits=255,1019,2029&tpi=8` has no mismatch.

## Not tested

No Intel or Apple run.
