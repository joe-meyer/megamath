# PR 2: Tuner into the library (implementation plan)

> **For agentic workers:** work task by task, in order. Steps use checkbox (`- [ ]`) syntax. Each task ends with the workspace
> building and its tests passing. Do not start a task while the previous one is red.

**Goal:** the autotuner and the self-test live in `megamath` (`megamath::tune`, `megamath::validate`). They are async, take a
`Cache` trait instead of a file path, and report through an `Observer` instead of printing. `bigmont-cli` keeps only the file
cache, the environment lookup and the printing.

**Architecture:**
- `megamath` gains three modules:
  - `observe`: an `Observer` trait and an `Event` enum;
  - `validate`: `KnownAnswers` and the async `self_test`/`self_test_with`;
  - `tune`: candidates, measure, cache keys and values, the `Cache` trait with a `MemoryCache`, and `autotune`.
- `bigmont-cli` gains two modules:
  - `cache`: `FileCache` plus today's file and environment helpers, unchanged;
  - `log`: `StderrObserver`, which prints exactly today's lines.
- The CLI's `src/tune.rs` is deleted, and its callers block on the async library functions with `pollster::block_on`.

**Tech stack:** Rust 2024 (MSRV 1.90; async closures, `AsyncFnMut`, are stable), wgpu, `pollster` for blocking in native
callers.

**Spec:** `docs/library-structure.md`:
- section 9 (seams: cache, logging, blocking, environment);
- section 14 step 2.

Roadmap and decisions: `docs/plans/megamath-phase1/README.md`. Decisions 3, 4, 6, 7 and 8 apply to this PR.

**Prerequisite:** PR 1 merged, so the crate is `megamath` at `crates/megamath`.

## Global constraints

- Shell commands are POSIX (Git Bash on Windows), run from the repository root.
- Before committing: `cargo fmt --all`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`,
  `cargo test --workspace --no-fail-fast -- --test-threads=1`.
- GPU tests are strict. Without a usable GPU, set `BIGMONT_ALLOW_SKIP=1` and say so in the PR. New GPU tests skip only through
  `common::skip` / `common::record_skip`.
- `megamath` must compile for wasm32:
  `cargo check -p bigmont-oracle -p bigmont-cpu -p megamath -p bigmont-wasm --target wasm32-unknown-unknown --locked`.
  No `pollster`, `std::fs`, `std::env`, `std::process` or `eprintln!` in the new `megamath` modules.
- **Behaviour must not change.** Same candidates, same timing method, same self-test inputs and checks, same cache key and value
  text, same CLI output. The only accepted difference is decision 8 in the roadmap.
- Commits: Conventional Commits, with `Assisted-by: <tool/model>` when an AI tool wrote the change. No version bumps, no tags,
  no machine-identifying details.

## Files

- Create:
  - `crates/megamath/src/observe.rs`
  - `crates/megamath/src/validate.rs`
  - `crates/megamath/src/tune.rs` (from `crates/bigmont-cli/src/tune.rs`)
  - `crates/megamath/tests/validate.rs`
  - `crates/megamath/tests/tune.rs`
  - `crates/bigmont-cli/src/cache.rs`
  - `crates/bigmont-cli/src/log.rs`
- Modify:
  - `crates/megamath/src/lib.rs` (module list and crate doc)
  - `crates/megamath/src/runner.rs` (add `DEFAULT_CAPACITY`)
  - `crates/megamath/Cargo.toml` (depend on `bigmont-cpu`)
  - `crates/bigmont-cli/src/lib.rs`
  - `crates/bigmont-cli/src/engine.rs`
  - `crates/bigmont-cli/src/main.rs`
  - `crates/bigmont-cli/examples/fermat_stats.rs`
  - `crates/bigmont-cli/tests/tune.rs`
  - `crates/bigmont-cli/tests/engine.rs`
  - `crates/bigmont-cli/tests/cli.rs`
  - `AGENTS.md`, `README.md`, `CHANGELOG.md`
- Delete: `crates/bigmont-cli/src/tune.rs`.

## Interfaces this PR produces (later PRs and tasks rely on these exact names)

```rust
// megamath::observe
#[non_exhaustive] pub enum Event<'a> {
    Timed { cfg: &'a KernelConfig, squarings_per_sec: f64 },
    Skipped { reason: &'a str },
    CachedFailed { cfg: &'a KernelConfig, reason: &'a str },
}
pub trait Observer { fn event(&self, event: &Event<'_>) {} }
pub struct Silent;                                   // impl Observer, ignores everything

// megamath::validate
pub const MIN_SELF_TEST_BITS: u32 = 32;
pub struct KnownAnswers { /* private */ }
impl KnownAnswers {
    pub fn for_bits(bits: u32) -> Result<KnownAnswers, String>;
    pub fn bits(&self) -> u32;
    pub fn numbers(&self) -> &[BigUint];
    pub fn expected(&self) -> &[bool];
}
pub async fn self_test(gpu: &Gpu, cfg: KernelConfig, bits: u32) -> Result<(), String>;
pub async fn self_test_with(gpu: &Gpu, cfg: KernelConfig, answers: &KnownAnswers) -> Result<(), String>;

// megamath::runner
pub const DEFAULT_CAPACITY: u32 = 16384;

// megamath::tune (everything today's bigmont_cli::tune has, except the file/env helpers), plus:
pub trait Cache { fn lookup(&self, key: &str) -> Option<String>; fn store(&self, key: &str, value: &str); }
pub struct MemoryCache;                               // impl Cache; MemoryCache::new()
pub async fn measure(gpu: &Gpu, cfg: KernelConfig) -> Result<f64, String>;
pub fn cache_lookup(value: &str, cands: &[KernelConfig]) -> Option<(KernelConfig, f64)>;   // signature changed
pub fn store(gpu: &Gpu, bits: u32, choice: SchemeChoice, cfg: &KernelConfig, rate: f64, cache: &dyn Cache);
pub async fn first_verified(timed: Vec<(KernelConfig, f64)>, reasons: &mut Vec<String>, observer: &dyn Observer,
    check: impl AsyncFnMut(KernelConfig) -> Result<(), (bool, String)>) -> Result<Option<Tuned>, String>;
pub async fn autotune(gpu: &Gpu, bits: u32, cache: Option<&dyn Cache>, retune: bool, choice: SchemeChoice,
    observer: &dyn Observer) -> Result<Tuned, String>;

// bigmont_cli::cache
pub struct FileCache;                                 // impl Cache; FileCache::new(path: impl Into<PathBuf>), .path()
pub fn write_cache(path: &Path, key: &str, value: &str);   // unchanged, moved
pub struct CacheEnv { .. }  pub fn default_cache_path(..)  pub fn resolve_cache(..)   // unchanged, moved

// bigmont_cli::log
pub struct StderrObserver;                            // impl Observer, prints today's lines
```

---

### Task 1: `observe` module and the runner's default capacity

**Interfaces:**
- Consumes: `megamath::kernel::KernelConfig` (exists).
- Produces: `megamath::observe::{Event, Observer, Silent}` and `megamath::runner::DEFAULT_CAPACITY`.

- [ ] **Step 1: Branch**

```bash
git fetch origin
git switch -c refactor/tuner-into-library origin/main
```

- [ ] **Step 2: Write the failing test**

Create `crates/megamath/tests/tune.rs` with only this for now (Task 3 adds more):

```rust
use megamath::kernel::{KernelConfig, Variant};
use megamath::observe::{Event, Observer, Silent};
use megamath::scheme::LimbScheme;
use std::sync::Mutex;

mod common;

/// Records every event as its `Debug` text.
#[derive(Default)]
struct Recorder(Mutex<Vec<String>>);

impl Observer for Recorder {
    fn event(&self, event: &Event<'_>) {
        self.0.lock().unwrap().push(format!("{event:?}"));
    }
}

#[test]
fn an_observer_receives_events_and_silent_ignores_them() {
    let cfg = KernelConfig::for_bits_scheme(LimbScheme::Limb13, 1019, 8, 64, Variant::Unrolled);
    let rec = Recorder::default();
    rec.event(&Event::Timed {
        cfg: &cfg,
        squarings_per_sec: 2.5,
    });
    rec.event(&Event::Skipped { reason: "why" });
    let got = rec.0.lock().unwrap().clone();
    assert_eq!(got.len(), 2);
    assert!(got[0].starts_with("Timed"), "{got:?}");
    assert!(got[1].contains("why"), "{got:?}");
    Silent.event(&Event::Skipped { reason: "ignored" }); // must compile and do nothing
}

#[test]
fn the_default_capacity_is_the_engines_batch_size() {
    assert_eq!(megamath::runner::DEFAULT_CAPACITY, 16384);
}
```

- [ ] **Step 3: Run it and watch it fail**

```bash
cargo test -p megamath --test tune -- --test-threads=1 2>&1 | tail -n 15
```

Expected: compile errors `unresolved import megamath::observe` and `cannot find value DEFAULT_CAPACITY`.

- [ ] **Step 4: Create `crates/megamath/src/observe.rs`**

```rust
//! Events the library reports to its caller instead of printing them.
//!
//! The library never writes to stderr (in a browser nobody would see it). Functions that have
//! something worth logging take an [`Observer`] and hand it [`Event`]s; the caller decides whether
//! to print, count or ignore them. [`Silent`] ignores everything.

use crate::kernel::KernelConfig;

/// Something the library did that a caller may want to log. More variants will be added (device
/// loss, re-checks, alarms), so a `match` outside this crate needs a wildcard arm.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Event<'a> {
    /// The tuner timed a candidate configuration.
    Timed {
        cfg: &'a KernelConfig,
        squarings_per_sec: f64,
    },
    /// The tuner dropped a candidate because its timing run or its self-test failed on a healthy
    /// device. `reason` names the configuration.
    Skipped { reason: &'a str },
    /// A cached tuning winner failed its self-test, so its size class is tuned again.
    CachedFailed {
        cfg: &'a KernelConfig,
        reason: &'a str,
    },
}

/// Receives the library's [`Event`]s. The default method ignores them.
pub trait Observer {
    /// Called once per event, in the order the events happen.
    fn event(&self, event: &Event<'_>) {
        let _ = event;
    }
}

/// An [`Observer`] that ignores every event.
#[derive(Clone, Copy, Debug, Default)]
pub struct Silent;

impl Observer for Silent {}
```

- [ ] **Step 5: Register the module**

In `crates/megamath/src/lib.rs`, add `pub mod observe;` to the module list, keeping alphabetical order: after `mod limb32sq;`,
before `pub mod runner;`. Add this bullet to the crate doc's module list, after the `kernel` bullet:

```rust
//! - [`observe`]: events the library reports instead of printing (`Observer`, `Event`).
```

- [ ] **Step 6: Add `DEFAULT_CAPACITY` to the runner**

In `crates/megamath/src/runner.rs`, directly after `pub const MIN_BITS: u32 = 2;`, add:

```rust

/// The default number of candidates per dispatch for callers that do not choose one (the engine's
/// `Options::capacity`). The tuner times every candidate on this many instances, so it measures the
/// batch size the runner will really use.
pub const DEFAULT_CAPACITY: u32 = 16384;
```

- [ ] **Step 7: Run the test again**

```bash
cargo test -p megamath --test tune -- --test-threads=1 2>&1 | tail -n 5
```

Expected: `test result: ok. 2 passed`.

- [ ] **Step 8: Commit**

```bash
cargo fmt --all
cargo clippy -p megamath --all-targets --all-features -- -D warnings
git add -A
git commit -m "feat: an Observer for library events and the runner's default capacity

Assisted-by: <tool/model>"
```

---

### Task 2: `validate` module (self-test and its known answers)

**Interfaces:**
- Consumes: `megamath::gpu::{Batch, Gpu, run_async}`, `megamath::runner::Runner`, `megamath::kernel::KernelConfig`,
  `bigmont_cpu::fermat_base2`, `bigmont_oracle::{XorShift64, random_odd_modulus}`.
- Produces: `megamath::validate::{MIN_SELF_TEST_BITS, KnownAnswers, self_test, self_test_with}`. Signatures are in the
  Interfaces section above.

- [ ] **Step 1: Write the failing tests**

Create `crates/megamath/tests/validate.rs`:

```rust
use megamath::kernel::{KernelConfig, Variant};
use megamath::scheme::LimbScheme;
use megamath::validate::{self, KnownAnswers, MIN_SELF_TEST_BITS};

mod common;

#[test]
fn known_answers_refuse_lengths_below_the_minimum_instead_of_searching_forever() {
    for bits in [2u32, 8, MIN_SELF_TEST_BITS - 1] {
        let err = KnownAnswers::for_bits(bits).err().expect("must be refused");
        assert!(err.contains("at least 32-bit"), "{bits}: {err}");
    }
    assert_eq!(KnownAnswers::for_bits(MIN_SELF_TEST_BITS).unwrap().bits(), 32);
}

#[test]
fn known_answers_are_deterministic_correct_and_not_vacuous() {
    for bits in [64u32, 1019] {
        let a = KnownAnswers::for_bits(bits).unwrap();
        let b = KnownAnswers::for_bits(bits).unwrap();
        assert_eq!(a.numbers(), b.numbers(), "{bits}: same seed, same numbers");
        assert_eq!(a.numbers().len(), a.expected().len());
        for (n, &want) in a.numbers().iter().zip(a.expected()) {
            assert_eq!(n.bits(), u64::from(bits), "{bits}: every number has exactly {bits} bits");
            assert_eq!(bigmont_cpu::fermat_base2(n), want, "{bits}: {n}");
        }
        assert!(a.expected().iter().any(|&v| v), "{bits}: has probable primes");
        assert!(a.expected().iter().any(|&v| !v), "{bits}: has composites");
    }
}

#[test]
fn self_test_accepts_a_good_config_and_names_it_when_rejecting_a_bad_one() {
    let cfg = KernelConfig::for_bits_scheme(LimbScheme::Limb13, 1019, 8, 64, Variant::Unrolled);
    let Some(gpu) = common::open_gpu(cfg) else { return };
    let answers = KnownAnswers::for_bits(1019).unwrap();
    pollster::block_on(validate::self_test_with(&gpu, cfg, &answers))
        .unwrap_or_else(|e| panic!("{e}"));
    pollster::block_on(validate::self_test(&gpu, cfg, 1019)).unwrap_or_else(|e| panic!("{e}"));
    // A kernel built for 254-bit numbers cannot hold 1,019-bit ones.
    let small = KernelConfig::for_bits_scheme(LimbScheme::Limb13, 254, 8, 64, Variant::Unrolled);
    let err = pollster::block_on(validate::self_test_with(&gpu, small, &answers))
        .expect_err("too few limbs");
    assert!(err.starts_with(&format!("{small:?}: ")), "{err}");
    assert!(err.contains("too few"), "{err}");
}
```

- [ ] **Step 2: Run them and watch them fail**

```bash
cargo test -p megamath --test validate -- --test-threads=1 2>&1 | tail -n 15
```

Expected: compile errors `unresolved import megamath::validate` and `use of undeclared crate bigmont_cpu`.

- [ ] **Step 3: Depend on the CPU reference**

In `crates/megamath/Cargo.toml`, under `[dependencies]`, after `bigmont-oracle = ...`, add:

```toml
# The self-test's reference verdicts (`validate`). Temporary: PR 4 replaces it with num-bigint's
# modpow and PR 5a merges bigmont-cpu into this crate (docs/plans/megamath-phase1/README.md).
bigmont-cpu = { path = "../bigmont-cpu" }
```

- [ ] **Step 4: Create `crates/megamath/src/validate.rs`**

This is today's `fermat_set`, `self_test` and `self_test_inner` from `crates/bigmont-cli/src/tune.rs` (lines 163 to 276).
Changes: the process-wide memo is replaced by a `KnownAnswers` value, and the blocking calls become `.await`. Every check,
seed and error message is the same.

```rust
//! Checking a GPU kernel configuration against known answers before it is trusted.
//!
//! [`self_test`] runs a configuration on the device in both modes the engine uses (chained
//! Montgomery squarings, and the Fermat ladder) and compares every result with a CPU reference.
//! The tuner self-tests its winner, and the engine self-tests a retargeted kernel, before either
//! is used.

use crate::gpu::{Batch, Gpu, run_async};
use crate::kernel::KernelConfig;
use crate::runner::Runner;
use bigmont_oracle::{XorShift64, random_odd_modulus};
use num_bigint::BigUint;
use num_traits::{One, Zero};

/// Self-tests need random moduli that are sometimes prime and sometimes not, which requires room
/// for them: a 2-bit modulus has exactly one value and 8-bit ones are mostly prime or tiny.
pub const MIN_SELF_TEST_BITS: u32 = 32;

/// Fermat-test inputs of one bit length with their reference verdicts: 14 random odd numbers, 3
/// probable primes, and the all-ones number. Deterministic (fixed seed per length). Building it
/// costs a CPU prime search, so build it once and pass it to every [`self_test_with`] of that
/// length.
#[derive(Clone, Debug)]
pub struct KnownAnswers {
    bits: u32,
    ns: Vec<BigUint>,
    expect: Vec<bool>,
    /// Number of leading entries (the random numbers and the probable primes) whose verdicts
    /// count towards the "not vacuous" check; the trailing all-ones number's verdict is not
    /// assumed.
    counted: usize,
}

fn small_primes() -> Vec<u32> {
    (3..1000u32)
        .filter(|p| (2..*p).take_while(|d| d * d <= *p).all(|d| p % d != 0))
        .collect()
}

fn too_small(bits: u32) -> String {
    format!(
        "the self-test needs at least {MIN_SELF_TEST_BITS}-bit numbers, got {bits} (tune a limb class at tune::class_bits)"
    )
}

impl KnownAnswers {
    /// The known answers for `bits`-bit numbers. `Err` below [`MIN_SELF_TEST_BITS`], where the
    /// search for probable primes would not end.
    pub fn for_bits(bits: u32) -> Result<KnownAnswers, String> {
        if bits < MIN_SELF_TEST_BITS {
            return Err(too_small(bits));
        }
        let mut rng = XorShift64::new(0xFE12_3A5E ^ u64::from(bits));
        let mut ns: Vec<BigUint> = (0..14)
            .map(|_| random_odd_modulus(&mut rng, bits))
            .collect();
        // Probable primes found here (bigmont_oracle::random_prp is slow at 2,029 bits):
        // small-prime filter, then the CPU Fermat test.
        let primes = small_primes();
        let mut found = 0;
        while found < 3 {
            let n = random_odd_modulus(&mut rng, bits);
            if primes.iter().any(|&p| (&n % p).is_zero()) {
                continue;
            }
            if bigmont_cpu::fermat_base2(&n) {
                ns.push(n);
                found += 1;
            }
        }
        let counted = ns.len();
        ns.push((BigUint::one() << bits) - 1u32);
        let expect = ns.iter().map(bigmont_cpu::fermat_base2).collect();
        Ok(KnownAnswers {
            bits,
            ns,
            expect,
            counted,
        })
    }

    /// The bit length every number has.
    pub fn bits(&self) -> u32 {
        self.bits
    }

    /// The numbers, in test order.
    pub fn numbers(&self) -> &[BigUint] {
        &self.ns
    }

    /// The reference base-2 Fermat verdict of each number (`true`: probable prime).
    pub fn expected(&self) -> &[bool] {
        &self.expect
    }
}

/// Checks `cfg` on this adapter against the CPU references: chained Montgomery squarings against
/// the oracle, then Fermat verdicts for `bits`-bit numbers against `bigmont_cpu::fermat_base2`.
/// Errors start with the configuration (`{cfg:?}: ...`). Builds the [`KnownAnswers`] for `bits`;
/// use [`self_test_with`] to self-test several configurations at one length.
pub async fn self_test(gpu: &Gpu, cfg: KernelConfig, bits: u32) -> Result<(), String> {
    precheck(gpu, &cfg, bits).map_err(|e| named(&cfg, e))?;
    let answers = KnownAnswers::for_bits(bits).map_err(|e| named(&cfg, e))?;
    run_checks(gpu, cfg, &answers)
        .await
        .map_err(|e| named(&cfg, e))
}

/// [`self_test`] with known answers built by the caller.
pub async fn self_test_with(
    gpu: &Gpu,
    cfg: KernelConfig,
    answers: &KnownAnswers,
) -> Result<(), String> {
    precheck(gpu, &cfg, answers.bits).map_err(|e| named(&cfg, e))?;
    run_checks(gpu, cfg, answers)
        .await
        .map_err(|e| named(&cfg, e))
}

fn named(cfg: &KernelConfig, e: String) -> String {
    format!("{cfg:?}: {e}")
}

/// The cheap refusals, in the order the self-test has always applied them.
fn precheck(gpu: &Gpu, cfg: &KernelConfig, bits: u32) -> Result<(), String> {
    cfg.validate()?;
    gpu.check_health()?;
    if bits < MIN_SELF_TEST_BITS {
        return Err(too_small(bits));
    }
    if cfg.r_bits() < bits + 4 {
        return Err(format!(
            "{} limbs are too few for {bits}-bit numbers (need R > 16n)",
            cfg.limbs
        ));
    }
    Ok(())
}

async fn run_checks(gpu: &Gpu, cfg: KernelConfig, answers: &KnownAnswers) -> Result<(), String> {
    let limbs = cfg.limbs as usize;
    let scheme = cfg.scheme;

    // (a) squaring mode: R > 4n moduli, plus the all-ones modulus.
    let bits_sq = cfg.r_bits() - 3;
    let mut values = Batch::random_values(24, bits_sq, 0x5EED_0001);
    let all_ones = (BigUint::one() << bits_sq) - 1u32;
    values.push((all_ones.clone(), &all_ones - 1u32));
    let squarings = 3;
    let batch = Batch::from_values_cfg(&values, &cfg);
    let result = run_async(gpu, cfg, &batch, squarings, 1).await?;
    for (i, (n, x0)) in values.iter().enumerate() {
        let got_limbs = &result.x[i * limbs..(i + 1) * limbs];
        if !scheme.normalised(got_limbs) {
            return Err(format!("squaring instance {i}: limbs are not normalised"));
        }
        let got = scheme.unpack(got_limbs);
        if got >= n * 2u32 {
            return Err(format!("squaring instance {i}: result is not below 2n"));
        }
        if &got % n != scheme.chain(n, x0, squarings, limbs) {
            return Err(format!("squaring instance {i}: wrong value"));
        }
    }

    // (b) Fermat ladder: composites, probable primes and the all-ones number, in several chunks.
    let mut runner = Runner::new_async(gpu, cfg, answers.bits, 8).await?;
    let verdicts = runner.fermat_async(gpu, &answers.ns).await?;
    for (i, (got, want)) in verdicts.iter().zip(&answers.expect).enumerate() {
        if got != want {
            return Err(format!(
                "Fermat candidate {i}: GPU says {got}, CPU says {want}"
            ));
        }
    }
    let counted = &verdicts[..answers.counted];
    if !counted.iter().any(|&v| v) || counted.iter().all(|&v| v) {
        return Err("self-test is vacuous".into());
    }
    Ok(())
}
```

Then register it in `crates/megamath/src/lib.rs`: add `pub mod validate;` at the end of the module list, and this bullet to
the crate doc:

```rust
//! - [`validate`]: checking a kernel configuration against known answers (`self_test`).
```

- [ ] **Step 5: Run the tests**

```bash
cargo test -p megamath --test validate -- --test-threads=1 2>&1 | grep -E '^test |test result'
```

Expected: 3 passed. The GPU test needs an adapter with subgroups; elsewhere use `BIGMONT_ALLOW_SKIP=1` and it is skipped.

- [ ] **Step 6: Check the browser build still compiles**

```bash
cargo check -p bigmont-oracle -p bigmont-cpu -p megamath -p bigmont-wasm --target wasm32-unknown-unknown
```

Expected: `Finished`. Then `cargo build --workspace` updates `Cargo.lock` with the new dependency edge, so commit the lock too.

- [ ] **Step 7: Commit**

```bash
cargo fmt --all
cargo clippy --workspace --all-targets --all-features -- -D warnings
git add -A
git commit -m "feat: async self-test in megamath::validate, with per-call known answers

The self-test's reference set is a KnownAnswers value built by the caller instead of a
process-wide memo.

Assisted-by: <tool/model>"
```

---

### Task 3: `tune` module in the library

**Interfaces:**
- Consumes:
  - `megamath::observe::{Event, Observer}`;
  - `megamath::validate::{self, KnownAnswers}`;
  - `megamath::runner::DEFAULT_CAPACITY`;
  - `megamath::gpu::{Batch, Gpu, SquaringKernel}`.
- Produces: `megamath::tune`, with the signatures in the Interfaces section above.

- [ ] **Step 1: Write the failing tests**

Append to `crates/megamath/tests/tune.rs` (from Task 1):

```rust
use megamath::gpu::Gpu;
use megamath::tune::{self, Cache, MemoryCache, SchemeChoice::Auto};

#[test]
fn a_memory_cache_returns_what_was_stored_and_replaces_a_key() {
    let c = MemoryCache::new();
    assert_eq!(c.lookup("k"), None);
    c.store("k", "v1");
    c.store("j", "v2");
    c.store("k", "v3");
    assert_eq!(c.lookup("k").as_deref(), Some("v3"));
    assert_eq!(c.lookup("j").as_deref(), Some("v2"));
}

#[test]
fn cache_lookup_resolves_a_value_to_one_of_the_candidates_only() {
    let fused = KernelConfig::for_bits_scheme(LimbScheme::Limb32, 2029, 4, 128, Variant::Unrolled);
    let sym = fused.with_squaring(megamath::kernel::Squaring::Symmetric);
    assert_eq!(tune::cache_lookup("unrolled32 4 128|5", &[fused, sym]), Some((fused, 5.0)));
    assert_eq!(tune::cache_lookup("unrolled32sym 4 128|6", &[fused, sym]), Some((sym, 6.0)));
    assert_eq!(tune::cache_lookup("unrolled32sym 4 128|6", &[fused]), None);
    assert_eq!(tune::cache_lookup("unrolled64 4 128|6", &[fused, sym]), None);
    assert_eq!(tune::cache_lookup("garbage", &[fused, sym]), None);
}

#[test]
fn autotune_reports_timings_and_serves_the_second_call_from_a_memory_cache() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            common::skip(format!("no adapter: {e}"));
            return;
        }
    };
    let bits = tune::class_bits(tune::limb_class(1019));
    let cands = tune::candidates(&gpu, bits, Auto);
    if cands.is_empty() {
        common::skip("no subgroup candidates on this adapter".to_string());
        return;
    }
    let cache = MemoryCache::new();
    let rec = Recorder::default();
    let first =
        pollster::block_on(tune::autotune(&gpu, 1019, Some(&cache as &dyn Cache), false, Auto, &rec))
            .expect("autotune");
    assert!(!first.from_cache);
    assert!(cands.contains(&first.cfg));
    let timed = rec.0.lock().unwrap().iter().filter(|e| e.starts_with("Timed")).count();
    assert!((1..=cands.len()).contains(&timed), "{timed} timed of {}", cands.len());
    assert!(
        cache.lookup(&tune::cache_key(&gpu, 1019, Auto)).is_some(),
        "the winner is stored under the Auto key"
    );

    let rec2 = Recorder::default();
    let second =
        pollster::block_on(tune::autotune(&gpu, 1019, Some(&cache as &dyn Cache), false, Auto, &rec2))
            .expect("autotune from cache");
    assert!(second.from_cache);
    assert_eq!(second.cfg, first.cfg);
    assert!(
        rec2.0.lock().unwrap().iter().all(|e| !e.starts_with("Timed")),
        "a cache hit times nothing"
    );
}
```

- [ ] **Step 2: Run them and watch them fail**

```bash
cargo test -p megamath --test tune -- --test-threads=1 2>&1 | tail -n 15
```

Expected: `unresolved import megamath::tune`.

- [ ] **Step 3: Copy the CLI tuner into the library**

```bash
cp crates/bigmont-cli/src/tune.rs crates/megamath/src/tune.rs
```

The CLI copy stays until Task 4, so the workspace keeps building. Now edit **`crates/megamath/src/tune.rs`** only, as follows.

**3a.** Replace lines 1 to 13 (the module doc and the `use` block) with:

```rust
//! Autotuning: every candidate kernel configuration for an adapter and size is timed, the fastest
//! one that passes the self-test ([`crate::validate`]) wins, and the winner is remembered per
//! adapter and size class in a [`Cache`].
//!
//! Async (a browser cannot block); native callers block with `pollster::block_on`. Nothing here
//! prints: progress goes to an [`Observer`].

use crate::gpu::{Batch, Gpu, SquaringKernel};
use crate::kernel::{KernelConfig, Packing, Squaring, Variant};
use crate::observe::{Event, Observer};
use crate::runner::DEFAULT_CAPACITY;
use crate::scheme::LimbScheme;
use crate::validate::{self, KnownAnswers};
use bigmont_oracle::{LIMB_BITS, limbs_for_bits};
use std::collections::HashMap;
use std::sync::Mutex;
```

**3b.** Replace:

```rust
const MEASURE_INSTANCES: u32 = crate::engine::DEFAULT_CAPACITY;
```

with:

```rust
const MEASURE_INSTANCES: u32 = DEFAULT_CAPACITY;
```

and in the doc comment above it, change `(`Options::capacity`)` to `([`DEFAULT_CAPACITY`])`.

**3c.** Delete everything from `/// Fermat test inputs for `bits`-bit moduli with their reference verdicts` (the `FermatSet` struct)
down to and including the closing `}` of `fn self_test_inner`. That covers `FermatSet`, `small_primes`, `fermat_set`,
`self_test` and `self_test_inner`, which now live in `validate`. Also delete the constant `MIN_SELF_TEST_BITS` and its doc
comment. `validate` owns it now.

**3d.** Make `measure` async. Change its signature line:

```rust
pub fn measure(gpu: &Gpu, cfg: KernelConfig) -> Result<f64, String> {
```

to:

```rust
pub async fn measure(gpu: &Gpu, cfg: KernelConfig) -> Result<f64, String> {
```

and inside it make these three replacements:
- `pollster::block_on(SquaringKernel::new_async(gpu, cfg))?` becomes `SquaringKernel::new_async(gpu, cfg).await?`
- `pollster::block_on(kernel.run_async(gpu, &batch, squarings, 1))?.best_secs` becomes
  `kernel.run_async(gpu, &batch, squarings, 1).await?.best_secs`
- `pollster::block_on(kernel.run_async(gpu, &batch, squarings, 1))?` becomes `kernel.run_async(gpu, &batch, squarings, 1).await?`

**3e.** Directly after `pub struct Tuned { ... }`, insert the cache trait and the in-memory cache:

```rust

/// Where tuning results are remembered: a key (adapter, driver, scheme choice, measurement
/// generation, size class; see [`cache_key_text`]) maps to a value ([`cache_value`]). Keys and
/// values never contain a newline. A cache is an optimisation: a failed store must not fail the
/// caller, so `store` returns nothing and an implementation reports its own errors.
///
/// The library ships [`MemoryCache`]. The CLI keeps a file; a browser can use localStorage.
pub trait Cache {
    /// The stored value for `key`, if any.
    fn lookup(&self, key: &str) -> Option<String>;
    /// Stores `value` for `key`, replacing any earlier value for that key.
    fn store(&self, key: &str, value: &str);
}

/// A [`Cache`] in memory, for one process or one page.
#[derive(Debug, Default)]
pub struct MemoryCache {
    entries: Mutex<HashMap<String, String>>,
}

impl MemoryCache {
    pub fn new() -> MemoryCache {
        MemoryCache::default()
    }
}

impl Cache for MemoryCache {
    fn lookup(&self, key: &str) -> Option<String> {
        let entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        entries.get(key).cloned()
    }

    fn store(&self, key: &str, value: &str) {
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        entries.insert(key.to_string(), value.to_string());
    }
}
```

**3f.** Replace the whole `cache_lookup` function (its doc comment included) with:

```rust
/// The candidate a cached `value` (`cache_value` text) names, with the cached rate: the value's
/// scheme, squaring, packing, tpi and workgroup must all match one of `cands`, so a value naming a
/// scheme the adapter cannot run (a 32-bit value on a device without int64), a scheme the choice
/// forbids, or a shape that is no longer offered is a miss. Returns the candidate (not a config
/// rebuilt from the text), so corrupt cache text never reaches `KernelConfig` arithmetic.
#[doc(hidden)]
pub fn cache_lookup(value: &str, cands: &[KernelConfig]) -> Option<(KernelConfig, f64)> {
    let (scheme, squaring, packing, tpi, wg, rate) = parse_value_shape(value)?;
    cands
        .iter()
        .find(|c| {
            c.scheme == scheme
                && c.squaring == squaring
                && c.packing == packing
                && c.tpi == tpi
                && c.wg == wg
        })
        .map(|&cfg| (cfg, rate))
}
```

**3g.** Delete `fn read_cache` and `pub fn write_cache` with their doc comments. They move to the CLI in Task 4.

**3h.** Replace `pub fn store(...)` with:

```rust
/// Records `cfg` as the best configuration for the limb class of `bits`-bit numbers on this adapter
/// under `choice` (a forced choice has its own entry, see `cache_key_text`).
pub fn store(
    gpu: &Gpu,
    bits: u32,
    choice: SchemeChoice,
    cfg: &KernelConfig,
    squarings_per_sec: f64,
    cache: &dyn Cache,
) {
    cache.store(
        &cache_key(gpu, bits, choice),
        &cache_value(cfg, squarings_per_sec),
    );
}
```

**3i.** Delete `pub struct CacheEnv`, its `impl`, `pub fn default_cache_path` and `pub fn resolve_cache`, with their doc
comments. They move to the CLI in Task 4.

**3j.** Replace `pub fn first_verified(...)` (doc comment included) with:

```rust
/// The fastest of `timed` (configurations with their measured rates) that passes `check`, trying
/// them fastest first; an exact tie keeps the order of `timed` (the sort is stable). `check` returns
/// `Err((device_failed, message))`: a device failure stops at once and is returned as `Err`; any other
/// failure is pushed onto `reasons`, reported as [`Event::Skipped`], and the next candidate is
/// tried. `Ok(None)` when none passes.
#[doc(hidden)]
pub async fn first_verified(
    mut timed: Vec<(KernelConfig, f64)>,
    reasons: &mut Vec<String>,
    observer: &dyn Observer,
    mut check: impl AsyncFnMut(KernelConfig) -> Result<(), (bool, String)>,
) -> Result<Option<Tuned>, String> {
    timed.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (cfg, rate) in timed {
        match check(cfg).await {
            Ok(()) => {
                return Ok(Some(Tuned {
                    cfg,
                    squarings_per_sec: rate,
                    from_cache: false,
                }));
            }
            Err((true, e)) => return Err(e),
            Err((false, e)) => {
                observer.event(&Event::Skipped { reason: &e });
                reasons.push(e);
            }
        }
    }
    Ok(None)
}
```

**3k.** In `autotune`'s doc comment, change `[`self_test`]` to `[`validate::self_test`]`. Then replace the function itself, from
`pub fn autotune(` to its closing `}`, with:

```rust
pub async fn autotune(
    gpu: &Gpu,
    bits: u32,
    cache: Option<&dyn Cache>,
    retune: bool,
    choice: SchemeChoice,
    observer: &dyn Observer,
) -> Result<Tuned, String> {
    gpu.check_health()?;
    let bits = class_bits(limb_class(bits));
    let cands = candidates(gpu, bits, choice);
    if cands.is_empty() {
        let why = no_candidates_reason(gpu, bits, choice);
        return Err(format!(
            "no usable kernel configuration on {} ({why})",
            gpu.describe()
        ));
    }
    // One reference set for every self-test of this call (class_bits is at least 48, so this
    // never refuses).
    let answers = KnownAnswers::for_bits(bits)?;
    let key = cache_key(gpu, bits, choice);
    if let (Some(cache), false) = (cache, retune)
        && let Some((cfg, rate)) = cache.lookup(&key).and_then(|v| cache_lookup(&v, &cands))
    {
        match validate::self_test_with(gpu, cfg, &answers).await {
            Ok(()) => {
                return Ok(Tuned {
                    cfg,
                    squarings_per_sec: rate,
                    from_cache: true,
                });
            }
            Err(e) if gpu.check_health().is_err() => return Err(e),
            Err(e) => observer.event(&Event::CachedFailed {
                cfg: &cfg,
                reason: &e,
            }),
        }
    }
    let mut reasons = Vec::new();
    let mut timed: Vec<(KernelConfig, f64)> = Vec::new();
    for cfg in cands {
        match measure(gpu, cfg).await.map_err(|e| format!("{cfg:?}: {e}")) {
            Ok(rate) => {
                observer.event(&Event::Timed {
                    cfg: &cfg,
                    squarings_per_sec: rate,
                });
                timed.push((cfg, rate));
            }
            Err(e) if gpu.check_health().is_err() => return Err(e),
            Err(e) => {
                observer.event(&Event::Skipped { reason: &e });
                reasons.push(e);
            }
        }
    }
    let best = first_verified(timed, &mut reasons, observer, async |cfg| {
        validate::self_test_with(gpu, cfg, &answers)
            .await
            .map_err(|e| (gpu.check_health().is_err(), e))
    })
    .await?;
    let best = best.ok_or_else(|| {
        format!(
            "no kernel configuration passed the self-test on {}: {}",
            gpu.describe(),
            reasons.join("; ")
        )
    })?;
    if let Some(cache) = cache {
        store(gpu, bits, choice, &best.cfg, best.squarings_per_sec, cache);
    }
    Ok(best)
}
```

**3l.** Check that no forbidden calls are left:

```bash
grep -nE 'pollster|std::fs|std::env|std::process|eprintln!|PathBuf|Path\b' crates/megamath/src/tune.rs
```

Expected: no output. Fix anything that prints. If the build then reports a missing `BigUint`, `One`, `Zero` or `Arc`, the
item that used it was not fully deleted in 3c. Delete the rest of it rather than adding the import back.

**3m.** Register the module: in `crates/megamath/src/lib.rs` add `pub mod tune;` in alphabetical position (after
`mod signal;`, before `mod unrolled;`), and this crate-doc bullet:

```rust
//! - [`tune`]: the autotuner (candidates, timing, the `Cache` trait, `autotune`).
```

- [ ] **Step 4: Run the library tests**

```bash
cargo test -p megamath --test tune --test validate -- --test-threads=1 2>&1 | grep -E '^test |test result'
cargo check -p bigmont-oracle -p bigmont-cpu -p megamath -p bigmont-wasm --target wasm32-unknown-unknown
```

Expected: all tests pass and the wasm32 check finishes. The CLI still uses its own copy and is unaffected.

- [ ] **Step 5: Commit**

```bash
cargo fmt --all
cargo clippy --workspace --all-targets --all-features -- -D warnings
git add -A
git commit -m "feat: the autotuner in megamath::tune, async, over a Cache trait

The CLI still uses its own copy; the next commit switches it over.

Assisted-by: <tool/model>"
```

---

### Task 4: The CLI uses the library tuner

**Interfaces:**
- Consumes: all of Tasks 1 to 3.
- Produces: `bigmont_cli::cache::{FileCache, write_cache, CacheEnv, default_cache_path, resolve_cache}` and
  `bigmont_cli::log::StderrObserver`.

- [ ] **Step 1: Write the failing file-cache test**

Append to `crates/bigmont-cli/tests/tune.rs`:

```rust
#[test]
fn a_file_cache_serves_the_first_line_of_its_key_and_round_trips_a_store() {
    // Pure, no GPU.
    use bigmont_cli::cache::FileCache;
    use megamath::tune::Cache;
    let dir = std::env::temp_dir().join(format!("bigmont-file-cache-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let path = dir.join("tune.cache");
    let c = FileCache::new(&path);
    assert_eq!(c.lookup("k"), None, "a missing file is a miss");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        &path,
        "other|key|unrolled 8 64|1\nk|unrolled32 8 64|9\nk|unrolled 8 64|3\n",
    )
    .unwrap();
    assert_eq!(c.lookup("k").as_deref(), Some("unrolled32 8 64|9"));
    assert_eq!(c.lookup("other|key").as_deref(), Some("unrolled 8 64|1"));
    assert_eq!(c.lookup("missing"), None);
    c.store("k", "unrolled 4 64|7");
    assert_eq!(c.lookup("k").as_deref(), Some("unrolled 4 64|7"));
    assert_eq!(c.path(), path.as_path());
    let _ = std::fs::remove_dir_all(dir);
}
```

Run `cargo test -p bigmont-cli --test tune a_file_cache -- --test-threads=1`. Expected: compile error, no module
`bigmont_cli::cache`.

- [ ] **Step 2: Create `crates/bigmont-cli/src/cache.rs`**

This is today's `read_cache`, `write_cache`, `CacheEnv`, `default_cache_path` and `resolve_cache` from the CLI's
`src/tune.rs`, unchanged, plus `FileCache`:

```rust
//! The tuning cache as a file, and where that file lives. The tuner itself is
//! `megamath::tune`; this is the shell's side of its `Cache` seam (files and environment).

use megamath::tune::Cache;
use std::path::{Path, PathBuf};

/// A [`Cache`] in one text file of `key|value` lines. Several processes can share it (see
/// [`write_cache`]).
#[derive(Clone, Debug)]
pub struct FileCache {
    path: PathBuf,
}

impl FileCache {
    pub fn new(path: impl Into<PathBuf>) -> FileCache {
        FileCache { path: path.into() }
    }

    /// The file this cache reads and writes.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Cache for FileCache {
    /// The value of the first line that starts with `key|`; a missing or unreadable file is a miss.
    fn lookup(&self, key: &str) -> Option<String> {
        let prefix = format!("{key}|");
        read_cache(&self.path)
            .into_iter()
            .find_map(|l| l.strip_prefix(&prefix).map(str::to_string))
    }

    fn store(&self, key: &str, value: &str) {
        write_cache(&self.path, key, value);
    }
}

fn read_cache(path: &Path) -> Vec<String> {
    std::fs::read_to_string(path)
        .map(|s| s.lines().map(str::to_string).collect())
        .unwrap_or_default()
}
```

Then, below that, paste these items **verbatim** from `crates/bigmont-cli/src/tune.rs`, doc comments included:
`pub fn write_cache`, `pub struct CacheEnv`, `impl CacheEnv`, `pub fn default_cache_path`, `pub fn resolve_cache`.

- [ ] **Step 3: Create `crates/bigmont-cli/src/log.rs`**

```rust
//! Printing the library's events: the CLI's stderr lines, unchanged from when the tuner printed
//! them itself.

use megamath::observe::{Event, Observer};

/// Prints each [`Event`] as one stderr line.
#[derive(Clone, Copy, Debug, Default)]
pub struct StderrObserver;

impl Observer for StderrObserver {
    fn event(&self, event: &Event<'_>) {
        match event {
            Event::Timed {
                cfg,
                squarings_per_sec,
            } => eprintln!("tune {cfg:?}: {squarings_per_sec:.0} squarings/s"),
            Event::Skipped { reason } => eprintln!("skip {reason}"),
            Event::CachedFailed { cfg, reason } => {
                eprintln!("cached {cfg:?} failed its self-test ({reason}); retuning")
            }
            other => eprintln!("bigmont: {other:?}"),
        }
    }
}
```

- [ ] **Step 4: Switch the CLI library over and delete its tuner**

```bash
git rm crates/bigmont-cli/src/tune.rs
```

Replace `crates/bigmont-cli/src/lib.rs` with:

```rust
//! Driver library for the bigmont binary.

pub mod cache;
pub mod canary;
pub mod early_exit;
pub mod engine;
pub mod formats;
pub mod log;
```

In `crates/bigmont-cli/src/engine.rs`:

1. Replace `use crate::tune;` with:

   ```rust
   use crate::cache::FileCache;
   use crate::log::StderrObserver;
   use megamath::tune::{self, Cache};
   use megamath::validate;
   ```

2. Replace:

   ```rust
   /// The default [`Options::capacity`]. The autotuner times every GPU candidate on this many instances,
   /// so it measures the batch size the runner will really use.
   pub const DEFAULT_CAPACITY: u32 = 16384;
   ```

   with:

   ```rust
   /// The default [`Options::capacity`] (the library's; the autotuner times every GPU candidate on
   /// this many instances).
   pub use megamath::runner::DEFAULT_CAPACITY;
   ```

3. In `retarget_check`, replace `let outcome = tune::self_test(gpu, *cfg, test_bits);` with:

   ```rust
   let outcome = pollster::block_on(validate::self_test(gpu, *cfg, test_bits));
   ```

   Also change the comment `(see `tune::self_test`)` to `(see `validate::self_test`)`.

4. In `try_gpu`, replace:

   ```rust
                   let tuned = tune::autotune(
                       gpu,
                       bits,
                       self.opts.cache.as_deref(),
                       self.opts.retune,
                       self.opts.scheme,
                   )
                   .map(|t| t.cfg);
   ```

   with:

   ```rust
                   let file = self.opts.cache.as_ref().map(FileCache::new);
                   let tuned = pollster::block_on(tune::autotune(
                       gpu,
                       bits,
                       file.as_ref().map(|c| c as &dyn Cache),
                       self.opts.retune,
                       self.opts.scheme,
                       &StderrObserver,
                   ))
                   .map(|t| t.cfg);
   ```

In `crates/bigmont-cli/src/main.rs`:

1. Replace `use bigmont_cli::{formats, tune};` with:

   ```rust
   use bigmont_cli::cache::{self as file_cache, FileCache};
   use bigmont_cli::formats;
   use megamath::tune;
   use megamath::validate;
   ```

2. Replace `&tune::CacheEnv::from_process(),` with `&file_cache::CacheEnv::from_process(),`, and
   `a.opts.cache = tune::resolve_cache(` with `a.opts.cache = file_cache::resolve_cache(`.

3. In `cmd_tune`, directly after `let cands = tune::candidates(&gpu, bits, choice);` and its `if cands.is_empty() { ... }` block,
   add:

   ```rust
       // One reference set for every row's self-test (bits is a class representative, at least 48).
       let answers = validate::KnownAnswers::for_bits(bits).map_err(|e| format!("bigmont: {e}"))?;
   ```

   Then replace:

   ```rust
           match tune::self_test(&gpu, cfg, bits).and_then(|()| tune::measure(&gpu, cfg)) {
   ```

   with:

   ```rust
           let outcome = pollster::block_on(validate::self_test_with(&gpu, cfg, &answers))
               .and_then(|()| pollster::block_on(tune::measure(&gpu, cfg)));
           match outcome {
   ```

   and replace `tune::store(&gpu, bits, choice, &cfg, rate, path);` with
   `tune::store(&gpu, bits, choice, &cfg, rate, &FileCache::new(path));`.

In `crates/bigmont-cli/examples/fermat_stats.rs`:

1. Replace `use bigmont_cli::tune::SchemeChoice;` and `use bigmont_cli::{formats, tune};` with:

   ```rust
   use bigmont_cli::formats;
   use bigmont_cli::log::StderrObserver;
   use megamath::tune::{self, SchemeChoice};
   ```

2. Replace `let tuned = tune::autotune(&gpu, bits, None, true, choice).expect("autotune");` with:

   ```rust
   let tuned = pollster::block_on(tune::autotune(&gpu, bits, None, true, choice, &StderrObserver))
       .expect("autotune");
   ```

- [ ] **Step 5: Update the CLI tests**

**`crates/bigmont-cli/tests/tune.rs`**, in this order:

1. Rewrite the calls (run before adding the helpers in item 3, so the helpers are not rewritten too):

   ```bash
   f=crates/bigmont-cli/tests/tune.rs
   sed -i 's/tune::autotune(/autotune(/g; s/tune::self_test(/self_test(/g' "$f"
   sed -i 's/tune::write_cache(/file_cache::write_cache(/g; s/tune::CacheEnv/file_cache::CacheEnv/g' "$f"
   sed -i 's/tune::default_cache_path(/file_cache::default_cache_path(/g; s/tune::resolve_cache(/file_cache::resolve_cache(/g' "$f"
   ```

2. Replace the `use` block at the top of the file (lines 1 to 8, from `use bigmont_cli::tune::{` to
   `use std::path::{Path, PathBuf};`) with:

   ```rust
   use bigmont_cli::cache::{self as file_cache, FileCache};
   use megamath::gpu::Gpu;
   use megamath::kernel::{KernelConfig, Packing, Squaring, Variant};
   use megamath::observe::Silent;
   use megamath::scheme::LimbScheme::{Limb13, Limb32};
   use megamath::tune::{
       self, Cache,
       SchemeChoice::{self, Auto, Only},
   };
   use megamath::validate;
   use std::path::{Path, PathBuf};
   ```

3. Directly after `mod common;`, add the blocking helpers the tests now call:

   ```rust
   /// `tune::autotune` on a file cache at `cache` (or none), blocking, without printing.
   fn autotune(
       gpu: &Gpu,
       bits: u32,
       cache: Option<&Path>,
       retune: bool,
       choice: SchemeChoice,
   ) -> Result<tune::Tuned, String> {
       let file = cache.map(FileCache::new);
       pollster::block_on(tune::autotune(
           gpu,
           bits,
           file.as_ref().map(|c| c as &dyn Cache),
           retune,
           choice,
           &Silent,
       ))
   }

   /// `validate::self_test`, blocking.
   fn self_test(gpu: &Gpu, cfg: KernelConfig, bits: u32) -> Result<(), String> {
       pollster::block_on(validate::self_test(gpu, cfg, bits))
   }
   ```

4. `cache_lookup` now takes a value, not file lines and a key (decision 8). Edit the three tests that call it:

   - In `a_candidate_list_without_32_bit_configs_never_matches_a_32_bit_cache_line`:
     - delete the two lines `let key = ...;` and `let line = |text: &str| ...;`;
     - in every remaining call, `tune::cache_lookup(&line(X), key, Y)` becomes `tune::cache_lookup(X, Y)`;
     - delete the `other|key` assertion and the final `both` block, including its `assert_eq!`. File-level behaviour is now
       covered by `a_file_cache_serves_the_first_line_of_its_key_and_round_trips_a_store`.
     - change the comment `// Other keys, unknown words and non-candidate shapes are misses; the first matching line wins.` to
       `// Unknown words and non-candidate shapes are misses.`
   - In `symmetric_cache_values_round_trip_and_older_readers_see_a_miss`, replace:

     ```rust
     let key = "k";
     let line = vec![format!("{key}|unrolledsympairs 8 64|3")];
     assert_eq!(
         tune::cache_lookup(&line, key, &[sym13]),
     ```

     with:

     ```rust
     let line = "unrolledsympairs 8 64|3";
     assert_eq!(
         tune::cache_lookup(line, &[sym13]),
     ```

     and `tune::cache_lookup(&line, key, &[sym13, pairs13])` with `tune::cache_lookup(line, &[sym13, pairs13])`.
   - In `a_cached_fused_or_symmetric_winner_resolves_to_its_own_candidate`, delete the `key` and `line` bindings, and in each call
     `tune::cache_lookup(&line(X), key, Y)` becomes `tune::cache_lookup(X, Y)`.

5. `first_verified` is async and takes an observer. In
   `the_fastest_candidate_that_passes_the_self_test_wins_and_only_it_and_faster_ones_are_tested`, rewrite each of the three
   calls like the first one shown here. Wrap it in `pollster::block_on`, add `&Silent` as the third argument, and turn the
   closure into an `async` closure:

   ```rust
       let got = pollster::block_on(tune::first_verified(
           timed.clone(),
           &mut reasons,
           &Silent,
           async |cfg| {
               tried.push(cfg);
               if cfg == b {
                   Err((false, "b: wrong value".to_string()))
               } else {
                   Ok(())
               }
           },
       ))
       .expect("no device failure")
       .expect("a candidate passes");
   ```

   The other two become `async |cfg| Err((false, format!("{}x{}", cfg.tpi, cfg.wg)))` and
   `async |_| { tried += 1; Err((true, "device lost".to_string())) }`, wrapped the same way.

**`crates/bigmont-cli/tests/engine.rs`:**

```bash
sed -i 's/bigmont_cli::tune/megamath::tune/g' crates/bigmont-cli/tests/engine.rs
```

Then replace the one direct self-test call:

```rust
        tune::self_test(&gpu, tuned, CLASS_REP).unwrap_or_else(|e| panic!("{e}"));
```

with:

```rust
        pollster::block_on(megamath::validate::self_test(&gpu, tuned, CLASS_REP))
            .unwrap_or_else(|e| panic!("{e}"));
```

**`crates/bigmont-cli/tests/cli.rs`:** replace `bigmont_cli::tune::parse_value_shape` with `megamath::tune::parse_value_shape`.

Then find anything left over:

```bash
grep -rn 'bigmont_cli::tune\|crate::tune' crates   # must print nothing
```

- [ ] **Step 6: Build and run the whole suite**

```bash
cargo build --workspace --all-targets --all-features
cargo test --workspace --no-fail-fast -- --test-threads=1 2>&1 | grep -E '^test result|FAILED|panicked'
```

Expected:
- every `test result:` line says `0 failed`;
- the CLI's `tests/tune.rs` has one more test than before (the file-cache test);
- `megamath`'s `tests/tune.rs` and `tests/validate.rs` are new.

If a test about stderr text fails, compare `StderrObserver`'s lines with the old `eprintln!` lines. They must be identical.

- [ ] **Step 7: Check the binary end to end**

```bash
cargo run --release -q -p bigmont-cli --bin bigmont -- tune --bits 1019 --cache "$TMPDIR/t.cache"
cargo run --release -q -p bigmont-cli --bin bigmont -- tune --bits 1019 --cache "$TMPDIR/t.cache"
cat "$TMPDIR/t.cache"
```

Expected (on a machine with a GPU):
- both runs print the adapter, one row per candidate with `ok` or `FAILED`, `best: ...` and `cached in ...`;
- the cache file holds one `...|any|m2|79|<word> <tpi> <wg>|<rate>` line.

Without a GPU, the run fails with `bigmont: no GPU: ...`, as before.

- [ ] **Step 8: Commit**

```bash
cargo fmt --all
cargo clippy --workspace --all-targets --all-features -- -D warnings
git add -A
git commit -m "refactor!: the CLI uses megamath::tune; the file cache and stderr logging stay in the shell

BREAKING CHANGE: bigmont_cli::tune is gone. The tuner is megamath::tune (async;
takes Option<&dyn Cache> and an Observer), the self-test is megamath::validate,
and the file cache is bigmont_cli::cache::FileCache.

Assisted-by: <tool/model>"
```

---

### Task 5: Docs, changelog, full verification and the pull request

- [ ] **Step 1: `AGENTS.md` and `README.md` crate tables**

In both tables, the `megamath` row gains the autotuner and the `bigmont-cli` row loses it:

```markdown
| `crates/megamath` | the library: kernel generators (`unrolled.rs`, `limb32.rs`), `Runner`, device handling, the autotuner (`tune`) and self-test (`validate`) |
| `crates/bigmont-cli` | the `bigmont` binary: file formats, the tuning-cache file, the engine |
```

Keep each table's existing wording for the other rows.

- [ ] **Step 2: Changelog**

Under `## [Unreleased]` → `### Changed`, add after the PR 1 rename bullet:

```markdown
- **Breaking (library API):** the autotuner moves from `bigmont-cli` into the library as `megamath::tune`, and the self-test into `megamath::validate`. Both are async (`autotune`, `measure`, `self_test`; block with `pollster::block_on`). `autotune` takes `Option<&dyn tune::Cache>` instead of a file path (the library ships `MemoryCache`, the CLI `bigmont_cli::cache::FileCache`) and reports progress to a `megamath::observe::Observer` instead of printing. `self_test_with` reuses one `validate::KnownAnswers` across configurations, replacing a process-wide memo. The cache file's format, the candidates, the timing and the CLI's output are unchanged.
```

- [ ] **Step 3: Every local check**

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --no-fail-fast -- --test-threads=1 2>&1 | grep -E '^test result|FAILED|panicked'
cargo doc --workspace --no-deps --all-features 2>&1 | grep -E 'warning|error'; echo "(none above = clean)"
cargo check -p bigmont-oracle -p bigmont-cpu -p megamath -p bigmont-wasm --target wasm32-unknown-unknown --locked
```

- [ ] **Step 4: Browser run**

`megamath` changed, so run `rust.html` as described in `web/README.md` ("The Rust engine in the browser"):
`http://localhost:8765/rust.html?bits=255,1019,2029&tpi=8`, and the same with `&gec=1`. Every verdict must match. Record the
browser, version and OS, or mark Browser "not tested".

- [ ] **Step 5: Timing sanity check (report it, do not invent it)**

The self-test set is now built per `autotune` call instead of once per process. Time one CLI engine run on a 2,029-bit
candidate file before (on `main`) and after (this branch), on the same machine, and put both numbers in the PR description:

```bash
cargo run --release -q -p bigmont-cli --example make_candidates -- --bits 2029 4096 7 "$TMPDIR/cand.bin"
time cargo run --release -q -p bigmont-cli --bin bigmont -- --no-cache "$TMPDIR/cand.bin" "$TMPDIR/v.bin"
```

- [ ] **Step 6: Push and open the PR (after the human's OK)**

```bash
git push -u origin refactor/tuner-into-library
```

PR description, with the template kept whole:
- **What and why:** "Step 2 of `docs/library-structure.md` section 14. The tuner and self-test move into `megamath`, async,
  behind a `Cache` trait and an `Observer`. The CLI keeps the file cache and the stderr lines. No behaviour change except
  decision 8 in `docs/plans/megamath-phase1/README.md`." Add the timing numbers from Step 5.
- **Tested on:** per vendor, what you ran (model, driver, OS/backend); Browser per Step 4.
