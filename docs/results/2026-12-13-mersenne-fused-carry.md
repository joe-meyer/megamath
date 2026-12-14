# Mersenne engine: the carry folded into the first head pass (2026-12-13)

After the 64-bit words (`2026-12-13-mersenne-wide-words.md`), `dispatch_probe` put most of a
squaring's time in memory passes: 61% at p 1,257,787, 72% at p 4,500,007 and 93% at p 140,000,023 on
an RTX 4070 Laptop. Two of those passes only touched the words: `Load` read them and wrote both
fields, and `Carry2` read them again to bring in the carry from the previous chunk. Both now happen
inside the first forward head pass.

## What changed

- **`kernel::mersenne::Stage::DifLoad`:** the first `Dif` pass reads the words instead of the
  fields. It works in two steps in workgroup memory:
  1. every invocation weighs two words into one tile point, in its field (the same work as `Load`);
  2. one invocation per 16-word chunk of the tile adds the carry left by the previous chunk, settles
     it through the chunk with `split`, and re-weighs only the words it changed. If the carry is still
     nonzero at the chunk's end, it sets the flag, as `Carry2` does.

  The settled words are not written back: the next `Carry1` writes all of them.
- **Schedule:** from `2^12` words, a squaring is `DifLoad`, the other `Dif` passes, `Tail`, the `Dit`
  passes and `Carry1`: 4 dispatches up to `2^17` words and 6 up to `2^24` (was 6 and 8). Up to
  `2^11` words there are no head passes and the schedule stays `Load`, `Tail`, `Carry1`, `Carry2`.
- **The last carry:** the engine appends one `Carry2` to each submitted batch, so the words read back
  are settled. `Carry2` zeroes each carry it consumes; the carries are therefore zero between runs,
  and `set_words` zeroes them too. The Gerbicz-Li check's second state gets its own settle pass.
- The first version of `DifLoad` had one invocation per chunk do the whole fill; it was slower than
  `Load` at 2^22 words. The two-step fill above replaced it.

## Correctness

- `deferred_carries_match_across_runs_and_batches`: one run, many runs of 1, 7 and 250 squarings, and
  the CPU twin match word for word, at p 216,091 and 159,743, in both `Int64Mode` forms.
- `a_carry_past_its_chunk_in_the_first_pass_sets_the_flag`: with carries injected into the buffer
  (`inject_carries`, `fault-injection` only), reading the words back fails with the overflow error.
- The large-length test matches the full-length reference at all eight sizes up to `2^24` words,
  including the emulated form of the wide words.

The engine tests pass on an RTX 4070 Laptop (driver 620.73.04, Vulkan, Linux) and an RX 6700 XT
(Vulkan, Windows); the large-length test was run on the RTX 4070 Laptop only.

## Performance

`dispatch_probe`, real time per squaring, the build before this change (64-bit words), the first
`DifLoad` and the final one, two rounds each, run one after another on an RTX 4070 Laptop
(driver 620.73.04, Vulkan, Linux):

| Exponent | Words | Before | First `DifLoad` | Final |
|---|---|---|---|---|
| M216091 | 2^13 | 56.9, 58.3 µs | 54.2, 54.5 µs | 53.5, 53.7 µs |
| M756839 | 2^15 | 64.0, 69.9 µs | 60.7, 64.3 µs | 59.6, 63.0 µs |
| p 1,257,787 | 2^16 | 80.6, 84.5 µs | 75.1, 82.1 µs | 75.0, 78.4 µs |
| M2976221 | 2^17 | 149.6, 150.1 µs | 148.9, 149.6 µs | 143.2, 143.3 µs |
| p 4,500,007 (64-bit words) | 2^17 | 142.7, 151.7 µs | 149.3, 151.1 µs | 143.9, 146.2 µs |
| p 140,000,023 (64-bit words) | 2^22 | 5017, 5042 µs | 5037, 5077 µs | 4853, 4874 µs |

A whole checked M1257787 (`mersenne_prp 1257787 --engine`, one run each): 107 s before, 103 s with
the first `DifLoad`, 100 s with the final one.

The gain is 3% to 7%, smaller than the two passes removed would suggest. A likely reason, not
measured separately: `Load` and `Carry2` each moved fewer bytes than a transform pass, and the
folded fill adds work to the head pass. Folding `Carry1` into the last `Dit` pass would remove another pass, but it needs both
fields in one workgroup, and the two fields' tiles (24 KiB) do not fit in the 16 KiB of workgroup
memory these tiles use. That fold was done next, with 24 KiB where the device allows it:
`2026-12-13-mersenne-two-field-pass.md`.

Not measured on the RX 6700 XT, Intel or Apple GPUs.
