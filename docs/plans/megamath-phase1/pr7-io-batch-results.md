# PR 7: `io::Batch`, `io::Results` and the driver's new files (record of what was done)

Like `pr5a` to `pr6`, this records the work as implemented: two commits on `refactor/megamath-phase1`.

**Spec:** `docs/library-structure.md` section 11 (Data: batches and results) and step 7 of section 14. Roadmap: `README.md` in this
folder, "PR 7".

## Decisions (asked of the maintainer before any code; recorded in the spec's open questions)

| Question | Answer |
|---|---|
| One container for all limb widths, or one per width | **One**: the header carries the limb width (13 or 32 bits) |
| The hash | **BLAKE3** (it is also the header checksum; the `blake3` crate with `pure`, so no C code and it builds for wasm32) |
| Do results carry timing | **No**: outcomes and statuses only, so the same input encodes to the same bytes |
| Does the CLI keep `G2C1` and `G2V1` | **No, replace them.** This breaks the README's old compatibility promise and every pipeline that writes `G2C1` or reads `G2V1`; the maintainer chose it knowing that (the recommendation was to keep them) |

## Commit 1: the library (`feat: megamath::io, Batch and Results as bytes`)

`crates/megamath/src/io/` (`mod.rs`, `batch.rs`, `results.rs`) and `primality::PrimalityV1`:

- **Container** (all little-endian): `MEGAMATH` (8), version `u16` = 1, record kind `u16` (1 batch, 2 results), reserved `u32` = 0;
  then the kind's fixed fields; then a 32-byte BLAKE3 checksum of everything before it and of the body; then the body.
- **`Batch`**: fixed fields `limb_bits u32` (13 or 32), `limbs u32` (at least 1), `count u64`, `group_count u64`. Body: `count * limbs`
  `u32` limb words (each number zero-padded to the widest) then the group sizes. `Batch::from_numbers(&[BigUint], LimbScheme)`,
  `with_groups`, `numbers()`, `words()`, `groups()`, `encode`, `decode`, `hash()` (the checksum, which identifies the batch).
- **`Results`**: fixed fields: the 16-byte NUL-padded codebook id, the 32-byte hash of the batch, `count u64`. Body: one code byte per
  number. Codes below 254 belong to the codebook; `SKIPPED` = 254 and `FAILED` = 255 are the statuses. `Codebook` trait (`ID`,
  `Outcome`, `code`, `outcome`); `PrimalityV1` is `primality/v1` (0 composite, 1 probable prime, 2 retest: `Verdict::byte`). `Entry<O>`
  is `Done`, `Skipped` or `Failed` (`From<Option<O>>` maps `None` to `Skipped`, which is what a `schedule::SearchOutcome` holds).
  `Results::is_for(&Batch)` checks the hash and the count.
- **Decoding** checks the magic, version, kind and reserved bytes, then every length with checked arithmetic against the real input
  length (before any allocation), then the checksum, then the contents (limb range, group sums, codebook id). Every failure is
  `Error::Invalid`.
- Tests (`tests/io.rs`, 12): round trips in both widths with and without groups; the limb layout; empty batch and results;
  determinism; group sums; linking and statuses; another codebook and an unknown code; bad magic, version, reserved bytes, kind,
  padding and truncation at every length; hostile counts; **every single-bit flip of a batch and a results record is detected**.

## Commit 2: the driver (`feat!: the driver reads batches and writes results`)

- `bigmont_cli::formats`: `read_candidates`, `read_candidate_files` (the files of a `--bins` list may now differ in width), `write_candidates`
  (a `Limb32` batch), `candidates_hash`, `read_verdicts` (returns the hash and the raw codes), `write_verdicts` (atomic: temp file and
  rename; verdict bytes 0, 1, 2 or `SKIPPED_BYTE`). The `G2S1` sizes file and the candidate list are unchanged.
- A `G2C1` or `G2V1` file is recognised and refused with a message saying the format changed. No converter was written.
- Verdicts link to the candidates by hash: for one file, the file's own hash; for a `--bins` list, the hash of the combined numbers as
  one 32-bit-limb batch.
- `--marker` is refused ("a skipped position has the status Skipped, not a byte"); skipped positions are the `Skipped` status. Inside the
  driver a skipped position is still a byte (`SKIPPED_BYTE` = 254) until it is written.
- `canary` refuses an expected-verdicts file whose batch hash is not the candidates' (exit 2).
- Tests: `files.rs` rewritten for the new formats (round trips, atomic write, a bad verdict byte, malformed and legacy files, kinds not
  interchangeable, concatenation and the linking hash, different widths); `canary.rs` and `cli.rs` use the new helpers (the tests still
  model a skipped position as the byte 3 through `verdicts_of`), the `--marker` cases became "the flag is refused", the mixed-width case
  became "a legacy file in a list is named", and one new canary test covers the hash check.
- README, usage text, `make_candidates` and the changelog say what changed.

## Not done

- **No converter** from `G2C1`/`G2V1` to the new files, and no way yet for a non-Rust pipeline to write a batch except by following
  the format in the `megamath::io` docs. The maintainer chose to replace without one; offer one if a pipeline needs it.
- The optional `serde` feature (roadmap) is not added.
- The driver still takes group sizes from the separate `G2S1` file; `Batch` can carry groups, but nothing in the driver uses that yet.
- `Batch` stores the plain limbs of the numbers, not Montgomery form; "close to a straight copy" holds for the limb layout only.
- The early-exit validation against the CUDA driver's fixtures (`docs/results/2026-11-25-early-exit-validation.md`) was byte-for-byte
  on the old files; it cannot be repeated byte-for-byte on the new ones (the verdict codes and the skipped positions are unchanged in
  meaning).
- No browser run: `io` is compiled for wasm32 (checked) but not exercised there.

## Verified

- `cargo fmt --check`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`, `cargo doc` (no warnings), the wasm32 check
  with the new dependency.
- The whole `bigmont-cli` suite and the library's `io`, unit and doc tests: 14 test binaries, 177 passed, 0 failed (16 min 32 s). The
  first run found one test that still expected the old padded container width in a summary line (`bits=`); it now derives the width
  from its data. The full GPU workspace suite was not rerun: no GPU code changed.
