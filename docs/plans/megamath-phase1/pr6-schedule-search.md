# PR 6: `schedule::Search` (record of what was done, reduced)

Like `pr5a` to `pr5d`, this records the work as implemented: one commit on `refactor/megamath-phase1`. It is a **reduced** PR 6: the
host-side scheduler is in; the upload-once kernel change and the measured default are not.

**Spec:** `docs/library-structure.md` section 10 (Scheduling) and step 6 of section 14. Roadmap: `README.md` in this folder, "PR 6".

## What was added

`crates/megamath/src/schedule.rs` (`megamath::schedule`):

| Item | Meaning |
|---|---|
| `fixed_boundaries(chunk, growth, s_max)` | today's `early_exit::schedule`, moved verbatim; the CLI's `schedule` calls it |
| `WavePlan::{Fixed { chunk, growth }, Adaptive { target_batch }, Boundaries(Vec<u32>)}` | what the next wave takes; the default is `Fixed { 6, 1.15 }`, the driver's defaults |
| `trait RetireRule { type Outcome; fn is_hit(&self, &Outcome) -> bool }` | when a group is finished, from the problem's point of view |
| `Search::new(&numbers, &sizes, plan, rule)` | groups are `sizes[g]` consecutive numbers; `Err(Invalid)` when the sizes do not sum to the count |
| `Search::step_with(run)` | one wave; `run` is any `AsyncFnMut(&[BigUint]) -> Result<Vec<Outcome>, Error>`; `Ok(None)` at the end |
| `Search::step(&mut test)` | `step_with` for a `PrimalityTest` (rules whose outcome is `Verdict`) |
| `Search::finish()` | `SearchOutcome { outcomes: Vec<Option<Outcome>>, tested, waves }`; `None` is a skipped position |
| `primality::FirstHit` | retires a group at the first `ProbablePrime` or `Retest`; an outcome added later counts as a hit too |

`bigmont-cli/src/early_exit.rs`: `run_waves` is now `Search` with `WavePlan::Boundaries`, blocking on each wave, with a byte rule
(`ByteHit`: 1 or 2) so a source's bytes are kept as given. `EeOutcome`, `VerdictSource`, `schedule` and the error texts
(`sizes sum 7 != count 4`, the reply-length message, a source's own error) are unchanged, so `tests/early_exit.rs` (including the
independent-model test on random layouts) and the CLI's `--ee` fixtures pass without edits.

## Decisions

1. **The core is problem-agnostic, the convenience is not.** `step_with` takes a closure, so a rule over any outcome type works;
   `step(&mut test)` is the spec's call shape for primality. A blanket `Method` trait over every problem's trait would conflict
   as soon as a second problem has one.
2. **`Search` borrows the numbers** (`&'a [BigUint]`), so the driver does not copy a file's worth of numbers.
3. **A failed wave changes nothing**, so the caller can try the same wave again (the plan position advances only after a
   successful wave). The old function simply returned the error.
4. **`Adaptive` takes whole positions.** A wave ends at the smallest position with at least `target_batch` untested numbers across
   the live groups, so it can overshoot by up to one position of each live group; the last wave takes what is left.
5. **`Boundaries` exists** so the driver's explicit boundaries (and the old behaviour for non-increasing ones: an empty wave ends
   the search) stay expressible.

## Verified

- `cargo fmt --check`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`, `cargo doc` (no warnings), the
  wasm32 check, a doctest of the example in the module docs.
- 8 unit tests in `schedule.rs`: the documented boundaries, a hit retiring its group and skipping the rest, the adaptive plan
  (wave sizes with and without a retirement, a target larger than what is left, a target of 0), the size check, a failed wave
  that can be retried, empty input, a boundary that does not advance.
- `bigmont-cli`'s whole suite and the library's unit and doc tests: 10 test binaries, 125 passed, 0 failed (16 min). The full GPU
  workspace suite was **not** rerun for this step: it changes no GPU code.

## Not done

- **Upload once, select by index buffer.** The roadmap's "numbers are uploaded once per search, each wave selects positions by an
  index buffer" changes the kernels' inputs, so it needs new kernels, differential tests and a browser run. Each wave still sends
  its numbers to the method, as the driver always did. It belongs with PR 8's split of submit and collect, where the GPU executor
  is reshaped anyway.
- **Measuring `Fixed` against `Adaptive`** on two vendors, and choosing the default from numbers. Only an AMD GPU was available, and no
  figure is claimed; the default stays `Fixed` (today's behaviour, byte-identical output). Do the measurement before changing it.
- `Search::new` takes numbers and sizes, not an `io::Batch` (PR 7 introduces that type).
- Progress, cancellation and yielding are the caller's: `step` returns between waves, and nothing else is provided.
