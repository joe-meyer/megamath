# Step 5a: CPU executor (record of what was done)

Like `pr4-reference-split.md`, this records the work as implemented (commit `refactor!: the CPU backend moves into megamath...` on
`refactor/megamath-phase1`), not a plan to follow. Roadmap: `README.md` in this folder, section "PR 5".

**Spec:** `docs/library-structure.md` sections 4 (layout), 5 (levels) and 8 (executors); step 5 of section 14.

## What moved where

`bigmont-cpu` (one 638-line `lib.rs`) is deleted. Its contents, unchanged in behaviour:

| Old item | New home |
|---|---|
| `Mont` (CIOS Montgomery context), `mac`, the `Kernel` choice, the `adx` assembly module, `addmul_row*`, `ge`, `sub_in_place`, `to_limbs`, the `MontOps` trait and its impl, the x86-64 assembly-vs-portable unit test | `megamath::arith::montgomery::cpu` (`arith/montgomery/cpu.rs`) |
| `fermat_base2`, `ladder_step`, `fermat_base2_gec`, `fermat_base2_gec_with` | `megamath::ntheory::modexp` (`ntheory/modexp.rs`) |
| `fermat_batch`, `fermat_batch_gec` | `megamath::executor::cpu` (`executor/cpu.rs`) |
| `Checked`, `From<Checked> for Verdict` | gone: the CPU path returns `primality::Verdict` |
| `tests/cpu.rs`, `examples/rate.rs` | `megamath/tests/cpu.rs`, `megamath/examples/cpu_rate.rs` |
| `tests/verdict.rs` (the `Checked` conversion) | deleted with `Checked` |

The new modules were generated from the old file by line markers, then adjusted: `Checked::{Composite, Prp, Alarm}` became
`Verdict::{Composite, ProbablePrime, Retest}`, and `to_limbs` became `pub(crate)` because the ladder now lives in another module.

## Decisions

1. **A move first, a redesign later.** The spec's `ntheory::modexp` is generic exponentiation with a Gerbicz mode, and
   `primality::Fermat` is built on it. That needs the GPU side too, so it belongs to step 5c. Here the base-2 ladder moves as it
   is, with its Fermat-specific names (`fermat_base2`, ...), into `ntheory::modexp`, so the hot loop and the ADX assembly are
   byte-for-byte what they were.
2. **Results are `Verdict`s.** `fermat_base2_gec` and both batch functions return `Verdict` (an alarm is `Retest`), and
   `fermat_batch` returns `Vec<Verdict>`, like the GPU's `fermat_async`. `fermat_base2(&BigUint) -> bool` stays for the callers
   that want a scalar (`make_candidates`, the CLI's file tests).
3. **One batch helper, and inline when one worker is enough.** The two batch functions were copies of each other. `map_batch`
   now serves both; with a single worker it maps inline instead of spawning one thread. On wasm32 the worker count is always 1
   (`SINGLE_THREADED = cfg!(target_arch = "wasm32")`), so nothing there calls `std::thread::spawn`, which traps (issue #48).
   `worker_count(len, threads, available)` is a pure function, unit-tested natively (bounds, `0` = every core, never zero).
4. **What cannot be tested here.** No wasm test runner is set up, so the wasm32 path is compile-checked
   (`cargo check -p megamath -p bigmont-wasm --target wasm32-unknown-unknown`) but not run, and `bigmont-wasm`'s `Engine` does not
   call the CPU path yet. The changelog says "compile-checked for wasm32, not run in a browser".

## Callers changed

- `bigmont-cli`: `engine.rs` calls `megamath::executor::cpu::{fermat_batch, fermat_batch_gec}` directly (the `Verdict::from`
  and `from_prp` mapping is gone); the `bigmont-cpu` dependency is removed; `examples/make_candidates.rs` and `tests/cli.rs` use
  `megamath::ntheory::modexp::fermat_base2`.
- CI: the wasm check lists `-p megamath -p bigmont-wasm`. The Tested-on checker's test fixtures used `crates/bigmont-cpu/src/lib.rs`
  as "a behaviour-affecting file that does not reach a browser"; they now use `crates/bigmont-cli/src/engine.rs`.
- `AGENTS.md` and `README.md` drop the `bigmont-cpu` row and describe the CPU backend under `megamath`.

## Verified

- `cargo fmt --check`, clippy `-D warnings`, `cargo doc` (no warnings), the wasm32 check, the Python checker tests (36).
- The moved CPU tests (15, including every single-fault Gerbicz case and the thread-count order checks), the assembly row against
  the portable row on this CPU (BMI2 and ADX present), and the three new `executor::cpu` unit tests.
- The full suite on the commit: see the report.

## Lessons

- **Do not edit the working tree while `cargo test` runs.** The PR 4 full run was started, then the `bigmont-cpu` directory
  was deleted for this step before the run reached it. Cargo runs each test binary with the crate directory as its working
  directory, so that crate's four targets "never executed" ("The directory name is invalid"). Nothing was wrong with the code, but
  that run no longer vouched for the CPU crate's tests at the PR 4 commit; this step's full run covers the same tests.
