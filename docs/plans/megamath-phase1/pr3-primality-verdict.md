# PR 3: One primality `Verdict` (implementation plan)

> **For agentic workers:** work task by task, in order. Steps use checkbox (`- [ ]`) syntax. The compiler is your checklist
> in Task 2: after the type changes, every place that still expects `bool` fails to build. Fix each one as described, never by
> converting back to `bool` inside the library.

**Goal:** one outcome type, `megamath::primality::Verdict { Composite, ProbablePrime, Retest }`, defined in `primality` and
returned by both GPU paths (`Runner::fermat_async` and `Runner::fermat_checked_async`). The engine and the browser entry points
use it too.

**Architecture:**
- `crates/megamath/src/primality.rs` defines `Verdict` (`#[non_exhaustive]`, with `passes()`, `from_prp(bool)` and `byte()`)
  and `From<bigmont_cpu::Checked>`. Today's `runner::Verdict` (`Composite`, `Prp`, `Alarm`) is deleted.
- `fermat_async` returns `Vec<Verdict>` instead of `Vec<bool>`.
- `bigmont-cpu` keeps returning `bool`/`Checked` (roadmap decision 5: a `bigmont-cpu -> megamath` dependency would be a cycle).
  The engine converts with `Verdict::from_prp` and `Verdict::from`.
- Per the spec, differential tests compare `passes()`, not full equality.

**Tech stack:** Rust 2024.

**Spec:** `docs/library-structure.md`:
- section 6 (the outcome type and its meaning);
- section 14 step 3.

Roadmap: `docs/plans/megamath-phase1/README.md`.

**Prerequisite:** PR 2 merged (`megamath::validate` exists).

## Global constraints

- Shell commands are POSIX (Git Bash on Windows), run from the repository root.
- Before committing: `cargo fmt --all`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`,
  `cargo test --workspace --no-fail-fast -- --test-threads=1`.
- `megamath` compiles for wasm32:
  `cargo check -p bigmont-oracle -p bigmont-cpu -p megamath -p bigmont-wasm --target wasm32-unknown-unknown --locked`.
- **No behaviour change.** Every verdict byte the CLI writes (0 composite, 1 probable prime, 2 retest) and every byte the
  browser entry points return stays identical.
- Commits: Conventional Commits, with `Assisted-by: <tool/model>` when an AI tool wrote the change. No version bumps, no tags,
  no machine-identifying details.

## Files

- Create:
  - `crates/megamath/src/primality.rs`
  - `crates/megamath/tests/primality.rs`
- Modify:
  - `crates/megamath/src/lib.rs`
  - `crates/megamath/src/runner.rs` (delete its `Verdict`; `fermat_async` returns `Verdict`s)
  - `crates/megamath/src/validate.rs` (compare through `passes()`)
  - `crates/megamath/tests/{fermat,devloss,gec}.rs`
  - `crates/bigmont-cli/src/engine.rs`
  - `crates/bigmont-cli/tests/engine.rs`
  - `crates/bigmont-cli/examples/fermat_stats.rs`
  - `crates/bigmont-wasm/src/lib.rs`
  - `CHANGELOG.md`

## Interfaces this PR produces

```rust
// megamath::primality
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Verdict { Composite, ProbablePrime, Retest }
impl Verdict {
    pub fn passes(self) -> bool;          // true only for ProbablePrime
    pub fn from_prp(prp: bool) -> Verdict; // true -> ProbablePrime, false -> Composite
    pub fn byte(self) -> u8;              // 0, 1, 2 (the driver's file codes; moves to io's codebook in PR 7)
}
impl From<bigmont_cpu::Checked> for Verdict;   // Composite, Prp -> ProbablePrime, Alarm -> Retest

// megamath::runner (changed)
pub async fn fermat_async(&mut self, gpu: &Gpu, ns: &[BigUint]) -> Result<Vec<Verdict>, String>;
pub async fn fermat_checked_async(&mut self, gpu: &Gpu, ns: &[BigUint]) -> Result<Vec<Verdict>, String>; // type moved
```

**Outside `megamath`**, `#[non_exhaustive]` means every `match` on `Verdict` needs a wildcard arm. That arm must treat an
unknown outcome like `Retest`: never trusted, never re-checked as passing.

---

### Task 1: `primality::Verdict`

**Interfaces:**
- Consumes: `bigmont_cpu::Checked` (exists; `megamath` depends on `bigmont-cpu` since PR 2).
- Produces: `megamath::primality::Verdict` as above.

- [ ] **Step 1: Branch**

```bash
git fetch origin
git switch -c refactor/primality-verdict origin/main
```

- [ ] **Step 2: Write the failing tests**

Create `crates/megamath/tests/primality.rs`:

```rust
use megamath::primality::Verdict;
use num_bigint::BigUint;

#[test]
fn only_a_probable_prime_passes() {
    assert!(Verdict::ProbablePrime.passes());
    assert!(!Verdict::Composite.passes());
    assert!(!Verdict::Retest.passes(), "a retest is never a pass");
}

#[test]
fn bytes_are_the_drivers_verdict_codes() {
    assert_eq!(Verdict::Composite.byte(), 0);
    assert_eq!(Verdict::ProbablePrime.byte(), 1);
    assert_eq!(Verdict::Retest.byte(), 2);
}

#[test]
fn from_prp_and_from_checked_map_onto_the_same_outcomes() {
    assert_eq!(Verdict::from_prp(true), Verdict::ProbablePrime);
    assert_eq!(Verdict::from_prp(false), Verdict::Composite);
    assert_eq!(Verdict::from(bigmont_cpu::Checked::Composite), Verdict::Composite);
    assert_eq!(Verdict::from(bigmont_cpu::Checked::Prp), Verdict::ProbablePrime);
    assert_eq!(Verdict::from(bigmont_cpu::Checked::Alarm), Verdict::Retest);
    // And on real numbers: the plain and checked CPU paths agree through Verdict.
    for n in [3u32, 5, 9, 341, 561, 65_537, 65_539] {
        let n = BigUint::from(n);
        assert_eq!(
            Verdict::from_prp(bigmont_cpu::fermat_base2(&n)),
            Verdict::from(bigmont_cpu::fermat_base2_gec(&n)),
            "{n}"
        );
    }
}
```

- [ ] **Step 3: Run them and watch them fail**

```bash
cargo test -p megamath --test primality 2>&1 | tail -n 10
```

Expected: `unresolved import megamath::primality`.

- [ ] **Step 4: Create `crates/megamath/src/primality.rs`**

```rust
//! The primality problem: "is n a (probable) prime?", and its answer type.
//!
//! Today's method is the base-2 Fermat test, run by [`crate::runner::Runner`] on the GPU and by
//! `bigmont-cpu` on the CPU. Methods move into this module with the executors (phase 1, step 5),
//! and later ones (Miller-Rabin, BPSW) answer with the same [`Verdict`]. Proving methods (Proth,
//! ECPP) will have their own outcome, since they answer a different question.

/// The answer of a probable-prime test for one number.
///
/// More outcomes may be added, so a `match` outside this crate needs a wildcard arm. Treat an
/// unknown outcome like [`Verdict::Retest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Verdict {
    /// `n` is composite. Certain: a failed Fermat (or Miller-Rabin) test is a proof.
    Composite,
    /// `n` passed the test: a probable prime, not proven.
    ProbablePrime,
    /// The computation's own check (the Gerbicz-Li check or the tail recomputation) failed, so
    /// the result says nothing and `n` must be tested again.
    Retest,
}

impl Verdict {
    /// Whether `n` passed: `true` only for [`Verdict::ProbablePrime`]. Differential tests compare
    /// this, not the full verdict.
    pub fn passes(self) -> bool {
        self == Verdict::ProbablePrime
    }

    /// The verdict of an unchecked test that answered `prp`.
    pub fn from_prp(prp: bool) -> Verdict {
        if prp {
            Verdict::ProbablePrime
        } else {
            Verdict::Composite
        }
    }

    /// The verdict byte of the `bigmont` driver's output files: 0 composite, 1 probable prime,
    /// 2 retest.
    pub fn byte(self) -> u8 {
        match self {
            Verdict::Composite => 0,
            Verdict::ProbablePrime => 1,
            Verdict::Retest => 2,
        }
    }
}

impl From<bigmont_cpu::Checked> for Verdict {
    fn from(c: bigmont_cpu::Checked) -> Verdict {
        match c {
            bigmont_cpu::Checked::Composite => Verdict::Composite,
            bigmont_cpu::Checked::Prp => Verdict::ProbablePrime,
            bigmont_cpu::Checked::Alarm => Verdict::Retest,
        }
    }
}
```

In `crates/megamath/src/lib.rs` add `pub mod primality;` in alphabetical position (after `pub mod observe;`, before
`pub mod runner;`), and this crate-doc bullet:

```rust
//! - [`primality`]: the primality problem's answer type, [`primality::Verdict`].
```

- [ ] **Step 5: Run the tests**

```bash
cargo test -p megamath --test primality 2>&1 | tail -n 3
```

Expected: `test result: ok. 3 passed`.

- [ ] **Step 6: Commit**

```bash
cargo fmt --all
cargo clippy -p megamath --all-targets -- -D warnings
git add -A
git commit -m "feat: primality::Verdict, the one outcome type of probable-prime tests

Assisted-by: <tool/model>"
```

---

### Task 2: Both GPU paths and every caller use `Verdict`

**Interfaces:**
- Consumes: `megamath::primality::Verdict` (Task 1).
- Produces: `Runner::fermat_async -> Result<Vec<Verdict>, String>`. The `runner::Verdict` type is deleted.

- [ ] **Step 1: Change the runner**

In `crates/megamath/src/runner.rs`:

1. Delete the whole block from `/// The outcome of one checked Fermat test ([`Runner::fermat_checked_async`]).` through the end of
   `impl Verdict { ... }`: the old enum with `Composite`, `Prp`, `Alarm` and its `byte` method.
2. Add `use crate::primality::Verdict;` to the `use` block at the top.
3. Rename the variants in this file:

   ```bash
   sed -i 's/Verdict::Prp\b/Verdict::ProbablePrime/g; s/Verdict::Alarm\b/Verdict::Retest/g' crates/megamath/src/runner.rs
   ```

4. Replace `fermat_async`'s doc comment and body:

   ```rust
       /// Base-2 Fermat verdicts for `ns` (each odd with exactly `bits` bits), in order:
       /// [`Verdict::ProbablePrime`] or [`Verdict::Composite`] (this unchecked path never answers
       /// [`Verdict::Retest`]). Any number of candidates; they are processed in chunks of
       /// `capacity()`. A lost device, a timed-out wait or an uncaptured wgpu error is an `Err` (see
       /// `Gpu::check_health`); the runner's buffers are then in an unknown state and it should be
       /// dropped.
       pub async fn fermat_async(
           &mut self,
           gpu: &Gpu,
           ns: &[BigUint],
       ) -> Result<Vec<Verdict>, String> {
           gpu.check_health()?;
           let mut out = Vec::with_capacity(ns.len());
           for (k, chunk) in ns.chunks(self.cap as usize).enumerate() {
               let prps = self
                   .fermat_chunk(gpu, chunk, k * self.cap as usize)
                   .await
                   .map_err(|e| gpu.explain(e))?;
               out.extend(prps.into_iter().map(Verdict::from_prp));
           }
           Ok(out)
       }
   ```

5. Make sure no stale names remain:

   ```bash
   grep -n 'Prp\b\|Alarm\b' crates/megamath/src/runner.rs
   ```

   Only words inside prose may remain, for example "alarm" in a comment about the Gerbicz check. No `Verdict::Prp` or
   `Verdict::Alarm`.

- [ ] **Step 2: Update `validate.rs`**

In `crates/megamath/src/validate.rs`, function `run_checks`, replace:

```rust
    for (i, (got, want)) in verdicts.iter().zip(&answers.expect).enumerate() {
        if got != want {
            return Err(format!(
                "Fermat candidate {i}: GPU says {got}, CPU says {want}"
            ));
        }
    }
    let counted = &verdicts[..answers.counted];
    if !counted.iter().any(|&v| v) || counted.iter().all(|&v| v) {
```

with:

```rust
    for (i, (got, want)) in verdicts.iter().zip(&answers.expect).enumerate() {
        let got = got.passes();
        if got != *want {
            return Err(format!(
                "Fermat candidate {i}: GPU says {got}, CPU says {want}"
            ));
        }
    }
    let counted = &verdicts[..answers.counted];
    if !counted.iter().any(|v| v.passes()) || counted.iter().all(|v| v.passes()) {
```

The error text is unchanged: `got` is still a `bool`.

- [ ] **Step 3: Update the engine**

In `crates/bigmont-cli/src/engine.rs`:

1. Replace `use megamath::runner::{Runner, Verdict};` with:

   ```rust
   use megamath::primality::Verdict;
   use megamath::runner::Runner;
   ```

2. Delete the three helper functions `fn to_verdict`, `fn to_verdicts` and `fn from_checked`.
3. In `cpu_verdicts`, replace the body's two branches:

   ```rust
       if gec {
           *checked += nums.len() as u64;
           bigmont_cpu::fermat_batch_gec(nums, threads)
               .into_iter()
               .map(Verdict::from)
               .collect()
       } else {
           bigmont_cpu::fermat_batch(nums, threads)
               .into_iter()
               .map(Verdict::from_prp)
               .collect()
       }
   ```

   In its doc comment, change "(an alarm is `Verdict::Alarm`)" to "(an alarm is `Verdict::Retest`)".
4. In `try_gpu`, replace:

   ```rust
               pollster::block_on(runner.fermat_async(gpu, nums)).map(|v| to_verdicts(&v))
   ```

   with:

   ```rust
               pollster::block_on(runner.fermat_async(gpu, nums))
   ```

5. Rename the variants everywhere in the file, the test module included:

   ```bash
   sed -i 's/Verdict::Prp\b/Verdict::ProbablePrime/g; s/Verdict::Alarm\b/Verdict::Retest/g' crates/bigmont-cli/src/engine.rs
   ```

6. In `integrity_pass`, the `match v { ... }` must handle future outcomes. Replace its last arm `Verdict::Retest => {}` with:

   ```rust
               // A retest (and any outcome added later) is never re-checked and stays as it is.
               _ => {}
   ```

7. In the unit-test module near the end of the file, replace `use Verdict::{Alarm, Composite, Prp};` with:

   ```rust
       use Verdict::{Composite, ProbablePrime as Prp, Retest as Alarm};
   ```

   so the test bodies stay unchanged.
8. Build:

   ```bash
   cargo build -p bigmont-cli --all-targets 2>&1 | grep -E '^(error|warning)' -A 6 | head -n 60
   ```

   For any remaining `non-exhaustive patterns: _ not covered` error on a `match` over `Verdict`, add a wildcard arm that
   behaves like the `Retest` arm, with the same comment as in item 6. Do not add a wildcard to a `match` over
   `bigmont_cpu::Checked`: that enum is not `non_exhaustive`.

- [ ] **Step 4: Update the other callers**

**`crates/bigmont-wasm/src/lib.rs`** (the plain entry point): replace

```rust
        Ok(verdicts.into_iter().map(u8::from).collect())
```

with:

```rust
        Ok(verdicts.into_iter().map(|v| v.byte()).collect())
```

Bytes are unchanged: `from_prp(true).byte() == 1 == u8::from(true)`. The checked entry point already calls `v.byte()`.

**`crates/bigmont-cli/examples/fermat_stats.rs`**: replace `.filter(|&&v| v)` (after `.expect("fermat")`) with
`.filter(|v| v.passes())`.

**`crates/megamath/tests/fermat.rs`**: add `use megamath::primality::Verdict;` to the imports, then:
- around line 103, replace

  ```rust
      let got = pollster::block_on(runner.fermat_async(gpu, ns)).expect("fermat failed");
  ```

  with

  ```rust
      let got: Vec<bool> = pollster::block_on(runner.fermat_async(gpu, ns))
          .expect("fermat failed")
          .into_iter()
          .map(Verdict::passes)
          .collect();
  ```

- around line 238, replace `let got = pollster::block_on(runner.fermat_async(&gpu, &ns)).unwrap();` with

  ```rust
              let got: Vec<bool> = pollster::block_on(runner.fermat_async(&gpu, &ns))
                  .unwrap()
                  .into_iter()
                  .map(Verdict::passes)
                  .collect();
  ```

- around lines 310 and 318, the expected values `[true]` and `[true; 5]` become `[Verdict::ProbablePrime]` and
  `[Verdict::ProbablePrime; 5]`.

**`crates/megamath/tests/devloss.rs`**: add `use megamath::primality::Verdict;`, then around line 71 replace

```rust
        pollster::block_on(runner.fermat_async(&gpu, &ns)).expect("healthy fermat"),
```

with

```rust
        pollster::block_on(runner.fermat_async(&gpu, &ns))
            .expect("healthy fermat")
            .into_iter()
            .map(Verdict::passes)
            .collect::<Vec<bool>>(),
```

**`crates/megamath/tests/gec.rs`**:
1. Replace `use megamath::runner::{Runner, Verdict};` with:

   ```rust
   use megamath::primality::Verdict;
   use megamath::runner::Runner;
   ```

2. Rename the variants:

   ```bash
   sed -i 's/Verdict::Prp\b/Verdict::ProbablePrime/g; s/Verdict::Alarm\b/Verdict::Retest/g' crates/megamath/tests/gec.rs
   ```

3. Around line 165, replace

   ```rust
       let plain = pollster::block_on(r.fermat_async(&gpu, &ns)).expect("plain");
       let from_plain: Vec<Verdict> = plain
           .iter()
           .map(|&p| if p { Verdict::ProbablePrime } else { Verdict::Composite })
           .collect();
       assert_eq!(checked, from_plain);
   ```

   with

   ```rust
       let plain = pollster::block_on(r.fermat_async(&gpu, &ns)).expect("plain");
       assert_eq!(checked, plain, "on a healthy device the checked and plain paths agree");
   ```

4. Around line 193, replace

   ```rust
               let want: Vec<bool> = truth(ns).iter().map(|&v| v == Verdict::ProbablePrime).collect();
               assert_eq!(plain, want, "{scheme:?} plain round {round}");
   ```

   with

   ```rust
               assert_eq!(plain, truth(ns), "{scheme:?} plain round {round}");
   ```

5. Around line 385, replace `assert!(!plain[11], ...)` with `assert!(!plain[11].passes(), ...)`, keeping the message.

**`crates/bigmont-cli/tests/engine.rs`**, around line 595: replace

```rust
        let got = pollster::block_on(runner.fermat_async(&gpu, &ns)).expect("fermat");
```

with

```rust
        let got: Vec<bool> = pollster::block_on(runner.fermat_async(&gpu, &ns))
            .expect("fermat")
            .into_iter()
            .map(megamath::primality::Verdict::passes)
            .collect();
```

Then check that nothing still refers to the old names:

```bash
grep -rn 'runner::Verdict\|runner::{[^}]*Verdict\|Verdict::Prp\b\|Verdict::Alarm\b\|to_verdicts\?\b\|from_checked' crates
```

Expected: no output.

- [ ] **Step 5: Run everything**

```bash
cargo build --workspace --all-targets --all-features
cargo test --workspace --no-fail-fast -- --test-threads=1 2>&1 | grep -E '^test result|FAILED|panicked'
cargo check -p bigmont-oracle -p bigmont-cpu -p megamath -p bigmont-wasm --target wasm32-unknown-unknown --locked
```

Expected: all `0 failed`, with the same test counts as `main` plus the 3 new `primality` tests. The CLI's file tests
(`tests/cli.rs`, `tests/files.rs`, `tests/early_exit.rs`) compare output bytes with fixtures. Their passing is the proof that
no verdict byte changed.

- [ ] **Step 6: Commit**

```bash
cargo fmt --all
cargo clippy --workspace --all-targets --all-features -- -D warnings
git add -A
git commit -m "refactor!: the GPU paths and the engine answer with primality::Verdict

BREAKING CHANGE: runner::Verdict is now megamath::primality::Verdict, with the
variants Composite, ProbablePrime and Retest (was Prp, Alarm), and it is
non_exhaustive. Runner::fermat_async returns Vec<Verdict> instead of Vec<bool>
(Verdict::passes gives the old bool).

Assisted-by: <tool/model>"
```

---

### Task 3: Changelog, browser run and the pull request

- [ ] **Step 1: Changelog**

Under `## [Unreleased]` → `### Changed`, after the PR 2 bullet, add:

```markdown
- **Breaking (library API):** one outcome type for probable-prime tests, `megamath::primality::Verdict` (`Composite`, `ProbablePrime`, `Retest`; `#[non_exhaustive]`), replaces `runner::Verdict` (`Composite`, `Prp`, `Alarm`). `Runner::fermat_async` returns `Vec<Verdict>` instead of `Vec<bool>`; `Verdict::passes()` gives the old `bool`. The verdict bytes the driver writes and the browser entry points return are unchanged.
```

- [ ] **Step 2: Every local check**

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --no-fail-fast -- --test-threads=1 2>&1 | grep -E '^test result|FAILED|panicked'
cargo doc --workspace --no-deps --all-features 2>&1 | grep -E 'warning|error'; echo "(none above = clean)"
```

- [ ] **Step 3: Browser run**

`bigmont-wasm` and `megamath` changed. Run `rust.html` (build steps in `web/README.md`) with
`?bits=255,1019,2029&tpi=8` and again with `&gec=1`. Every verdict must match the BigInt oracle. Record the browser, version
and OS, or mark Browser "not tested".

- [ ] **Step 4: Push and open the PR (after the human's OK)**

```bash
git push -u origin refactor/primality-verdict
```

- **What and why:** "Step 3 of `docs/library-structure.md` section 14. One `Verdict` in `megamath::primality`, used by both GPU
  paths, the engine and the browser entry points. `bigmont-cpu` still returns `bool`/`Checked` until it is merged into the
  library (roadmap decision 5). No output byte changes."
- **Tested on:** per vendor, what you ran (model, driver, OS/backend); Browser per Step 3.
