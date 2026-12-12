# megamath phase 1 (consolidation): roadmap

**Spec:** [`docs/library-structure.md`](../../library-structure.md). Read it before any plan here: the plans argue from it.

**Baseline:** `main` at `22ba038` (PR #50, symmetric squaring, merged). The spec's sequencing condition ("step 1 starts from
`main` after that PR merges") is met.

**Status: done.** PRs 1 to 4, steps 5a to 5d, a reduced PR 6, PR 7, a reduced PR 8 and a reduced PR 9 were built as 26 commits on one
branch (decision 10) and merged as one squashed PR, #53, followed by the repository, binary and environment-variable rename in #54.
PRs 1 to 3 have detailed task-by-task plans; PR 4 and steps 5a to 9 have a record of what was done
([pr4-reference-split.md](pr4-reference-split.md), [pr5a-cpu-executor.md](pr5a-cpu-executor.md),
[pr5b-gpu-kernel.md](pr5b-gpu-kernel.md), [pr5c-fermat-method.md](pr5c-fermat-method.md),
[pr5d-hybrid-policy.md](pr5d-hybrid-policy.md), [pr6-schedule-search.md](pr6-schedule-search.md), [pr7-io-batch-results.md](pr7-io-batch-results.md), [pr8-public-surface.md](pr8-public-surface.md), [pr9-shells-and-suites.md](pr9-shells-and-suites.md)).
The plans and records use the names and paths of their day (`bigmont-core`, `crates/`, `BIGMONT_*`, `web/`); the current ones are
`megamath`, `megamath-cli`, `megamath-wasm`, `MEGAMATH_*`, `megamath/`, `shells/cli`, `tests/support` and `tests/browser`.

## What is left

Each record's "Not done" section has the detail; collected here:

- **The CLI still holds logic** (PR 9): `early_exit.rs` (`run_waves` over `Search`) and `canary.rs` belong in the library, and the CLI's
  integration tests should then move to a `tests/cli` suite. This changes the library's public API and the tests together.
- **GPU work** (PRs 5c, 6, 8): the GPU ladder assembled inside `ntheory::modexp`; numbers uploaded once with waves selected by an index
  buffer; submit/collect overlap on the GPU executor; `Fixed` against `Adaptive` wave plans measured on at least two vendors before
  the default is reconsidered. Each changes kernel inputs or timing, so each needs differential tests, a browser run and numbers.
- **Data** (PR 7): the optional `serde` feature, group boundaries read from the `Batch` by the driver (it still reads a separate
  `G2S1` sizes file), and no converter from `G2C1`/`G2V1` (decided: consumers adapt).
- **Policy** (PR 5d): a `Hybrid` built on the `Fermat` method instead of its own runners.
- **CI** (PRs 8, 9): a `perf_guard` job, and a browser run. `perf_guard`'s CPU row is keyed by thread count only; it should include
  the CPU model, or a baseline from another CPU compares meaningfully with nothing.
- **Architecture debt** (phase 2): four entries in `KNOWN_INVERSIONS`, all from `Verdict` living in `primality`.
- **Testing breadth:** Intel, Apple, other browsers and operating systems, a Radeon 780M (not visible to Vulkan on the machine used),
  and `main` against the branch on NVIDIA were not run; llvmpipe fails 23 tests on the strict subgroup check (subgroups of 8 against
  TPI 16 and 32), not compared with the code before the refactor.
- **Issues** touched by the work: #48 (the wasm32 single-thread CPU path is done; exporting the CPU path to the browser engine is
  not) and #44 (`Batch::random_values` is still public).

| # | PR | Branch | Depends on | Plan |
|---|---|---|---|---|
| 1 | Rename `bigmont-core` to `megamath` | `refactor/megamath-rename` | main | [pr1-rename.md](pr1-rename.md) |
| 2 | Tuner into the library | `refactor/tuner-into-library` | 1 | [pr2-tuner-into-library.md](pr2-tuner-into-library.md) |
| 3 | One primality `Verdict` | `refactor/primality-verdict` | 2 | [pr3-primality-verdict.md](pr3-primality-verdict.md) |
| 4 | Reference split | `refactor/reference-split` | 3 | [pr4-reference-split.md](pr4-reference-split.md) (record) |
| 5 | Executors and methods (four sub-PRs, 5a to 5d) | `refactor/executor-*` | 4 | 5a: [pr5a-cpu-executor.md](pr5a-cpu-executor.md), 5b: [pr5b-gpu-kernel.md](pr5b-gpu-kernel.md), 5c: [pr5c-fermat-method.md](pr5c-fermat-method.md), 5d: [pr5d-hybrid-policy.md](pr5d-hybrid-policy.md) (records) |
| 6 | Scheduling | `refactor/schedule-search` | 5 | [pr6-schedule-search.md](pr6-schedule-search.md) (record, reduced) |
| 7 | Data: `io::Batch`, `io::Results` | `refactor/io-batch-results` | 5 (6 if `Search` consumes `Batch`) | [pr7-io-batch-results.md](pr7-io-batch-results.md) (record) |
| 8 | Public surface and guards | `refactor/public-surface` | 6, 7 | [pr8-public-surface.md](pr8-public-surface.md) (record, reduced) |
| 9 | Shells and suites | `refactor/shells-and-suites` | 8 | [pr9-shells-and-suites.md](pr9-shells-and-suites.md) (record, reduced) |

Each PR starts from `main` after its predecessor merged. If a predecessor is still in review, branch from its branch and
rebase once it merges. Never stack more than two unmerged PRs. (PRs 1 to 4 were instead kept on one branch; decision 10.)

## Global constraints (every task in every plan)

*Written before the rename: read `BIGMONT_*` as `MEGAMATH_*`, `bigmont-wasm` as `megamath-wasm` and `web/` as `tests/browser`.*

These come from `AGENTS.md`, `AI_POLICY.md` and the spec. Every task implicitly includes them.

- **Shell:** commands are POSIX shell (Git Bash on Windows). Run them from the repository root.
- **Local checks before every commit that touches Rust:**
  - `cargo fmt --all`
  - `cargo clippy --workspace --all-targets --all-features -- -D warnings`
  - `cargo test --workspace --no-fail-fast -- --test-threads=1`
  - always `--test-threads=1`: the GPU tests share one adapter.
- **Docs build warning-free:** `cargo doc --workspace --no-deps --all-features`.
- **wasm32 compile check** (CI `wasm-check`): `cargo check -p bigmont-oracle -p bigmont-cpu -p megamath -p bigmont-wasm --target wasm32-unknown-unknown --locked`. Before PR 1 lands, the crate is `bigmont-core`.
- **GPU tests are strict.** A missing adapter fails them. `BIGMONT_ALLOW_SKIP=1` turns that into a counted skip. A new
  GPU-dependent test skips only through its crate's `tests/common/mod.rs` helper, never with an inline `eprintln!("SKIP ...")`.
- **Correctness beats speed.** Every kernel or arithmetic change gets a differential test against the CPU reference on the same
  inputs, including small moduli, limb-boundary values and carry paths.
- **The library is async-only.** No blocking twin of an async fn. Native callers use `pollster::block_on`. Outside
  `#[cfg(not(target_arch = "wasm32"))]` there are no blocking waits, threads or `std::time::Instant` (use `web_time`).
- **Device loss returns errors.** Never panic or hang on it.
- **No `unsafe`** (the one existing ADX routine in `bigmont-cpu` excepted).
- **No machine-identifying details** (hostnames, usernames, serials, local paths) in code, docs, results or commit messages.
  Name hardware by model only. **Never invent performance numbers.**
- **Commits:** small, Conventional Commits (`feat:`, `fix:`, `refactor:`, `test:`, `docs:`, `chore:`). Breaking changes use
  `feat!:`/`refactor!:` or a `BREAKING CHANGE:` footer. When an AI tool materially wrote the change, add the trailer
  `Assisted-by: <tool/model>`. The human running the tool is the author of record.
- **Do not** bump versions, edit released `CHANGELOG.md` sections, create tags, or touch `.github/workflows/release.yml`,
  `LICENSE`, or the version/license fields in `Cargo.toml`. Add user-visible changes under `## [Unreleased]`.
- **PRs** keep every section of `.github/pull_request_template.md` and tick one box per vendor under "Tested on". A PR touching
  `crates/*/src` or manifests needs at least one vendor "tested", or "n/a" everywhere for a pure refactor (CI flags that for a
  maintainer). If the change can reach a browser (`megamath`, `bigmont-wasm`, `web/`, the wgpu pin), run `web/rust.html` in a
  WebGPU browser with subgroup support (build steps in `web/README.md`). If you cannot, mark Browser "not tested", never "n/a".
- **Results stay correct and deterministic** at every PR. Byte layouts and the CLI may change, and each such change goes in the
  changelog.

## Decisions made while planning (deviations from or additions to the spec)

These are recorded so a reviewer can overrule them before the code exists.

1. **Name: `megamath`, not `meganum`.** The spec is updated. `megamath`, `mega-math` and `mega_math` are free on crates.io
   (checked 2026-11-29). The binary `bigmont`, the `BIGMONT_*` environment variables and the repository name stay unchanged in
   phase 1 until PR 9 decides (spec section 15).
2. **The crate directory becomes `crates/megamath`** in PR 1. The spec's final layout (`megamath/src`, `shells/cli`, `tests/...`
   at the repository root) arrives in PR 9.
3. **`Observer` lives at `megamath::observe`**, a top-level module the spec's layout does not place. PR 2 adds it with the tuner's
   events. PR 5d adds the engine's events (device lost, recheck, alarm).
4. **PR 2 kept `bigmont-cpu` as the self-test's reference**, which added a `megamath -> bigmont-cpu` dependency. PR 4 replaced
   it with `num-bigint`'s `modpow` (the spec's order) and removed the edge. PR 5a then folds `bigmont-cpu` into `megamath`.
5. **PR 3 could not make `bigmont-cpu` return `Verdict`** while `megamath` depended on `bigmont-cpu` (a cycle), so PR 3 put
   `From<bigmont_cpu::Checked> for Verdict` in `megamath`. **Revised in PR 4:** the review found that PR 4 as first planned (the
   Gerbicz constants move into `megamath`, which `bigmont-cpu` needs) would have created `bigmont-cpu -> megamath ->
   bigmont-cpu`. PR 4 therefore reverses the edge: `bigmont-cpu` depends on `megamath`, and the `From<Checked>` impl moved into
   `bigmont-cpu` (allowed, because `Checked` is local to it). The CPU crate's `bool`/`Checked` disappear when PR 5a merges it.
6. **`tune::candidates` stays synchronous.** It does no GPU work. `measure`, `self_test` and `autotune` become async.
7. **The process-wide self-test memo goes away** (spec section 9, "no process-wide mutable state"). `validate::KnownAnswers` is
   built once per `autotune` call and passed to each self-test.
8. **The file cache reads the first line for a key.** Before, the lookup skipped a first line that did not parse, or parsed but
   named a shape that is not a current candidate (a 32-bit line on a device without int64), and served a later line for the
   same key. Now the first line decides: if it does not resolve to a candidate, the class is tuned again. The cache writer never
   produces two lines for one key, so only a hand-edited file can reach this. The changelog says so.
9. **PR 5 is split into four PRs** (5a CPU executor, 5b GPU `Kernel`, 5c `modexp` and `primality::Fermat`, 5d `policy::Hybrid`).
   The spec's step 5 is too large to review as one change.
10. **PRs 1 to 4 are one branch, `refactor/megamath-phase1`,** by the maintainer's choice. The commits keep their step
    boundaries so a reviewer can read them one at a time (`git log --oneline origin/main..HEAD`); a combined PR needs one
    description and one Browser row. `main` squash-merges, so a single PR lands as one commit. To get separate PRs later, cut
    the branch at the commits `24e1d33` (PR 1), `95e2fda` (PR 2), `4b943ca` (PR 3) and `95d6463` (PR 4).
11. **The reference code exists twice, on purpose.** `megamath::reference` (private) is what the tuner and the self-test check
    kernels against at run time; `megamath-support` is what the test suites use. `megamath-support` cannot depend on `megamath`
    (it is a dev-dependency of it), and a shared copy would let one bug hide in both. `megamath/tests/reference_matches_support.rs`
    pins the two together (random streams, chains, verdicts).
12. **The known answers cost more.** The self-test's probable primes now come from `num-bigint`'s `modpow` instead of the CPU
    backend: 0.53 s instead of 0.15 s for the 2,029-bit class (2,037 bits), release build, AMD Ryzen 7 5800X, once per `autotune`.

## PR 4: Reference split (spec section 4, step 4): implemented

Detailed record: [pr4-reference-split.md](pr4-reference-split.md). In short:
- production helpers moved from `bigmont-oracle` to `megamath::arith::montgomery` (limb constants, packing, the Montgomery
  factors, the Gerbicz block constants);
- the runtime's own trusted references (RNG, squaring chain, Fermat through `modpow`) are the private `megamath::reference`;
- ground truth for tests is the unpublished `crates/megamath-support`; `bigmont-oracle` is deleted;
- `megamath` no longer depends on `bigmont-cpu`; `bigmont-cpu` depends on `megamath` (decision 5).

## PR 5: Executors and methods (spec sections 5 to 8, step 5), as four PRs

**5a, CPU executor (implemented: [pr5a-cpu-executor.md](pr5a-cpu-executor.md)).**
- `bigmont-cpu`'s `Mont` and the ADX routine move to `megamath::arith::montgomery::cpu`. Its ladder moves to `ntheory::modexp`
  (CPU half), with the `MontOps` trait kept as the seam (renamed `ModArith` only in phase 2).
- `executor/cpu` runs batches with `std::thread` natively and single-threaded on `wasm32` via `cfg(target_arch)`. This fixes
  issue #48 (threads trap on wasm32). Add a wasm32 test.
- Delete the `bigmont-cpu` crate. `megamath` now produces `Verdict` on the CPU path directly; remove `Checked` and the
  `From<Checked> for Verdict` impl that lives in `bigmont-cpu` since PR 4.

**5b, GPU `Kernel` (implemented: [pr5b-gpu-kernel.md](pr5b-gpu-kernel.md)).**
- `executor/gpu` owns the device (`gpu.rs` moves there).
- One `Kernel` type compiled once per (configuration, mode, device). Modes: squarings, Fermat ladder, Gerbicz multiply.
- `gpu::SquaringKernel` and the `Runner`'s internal pipelines become `Kernel`s.
- Running a `Kernel` on a different `Gpu` than it was compiled on is an `Err` asking for a recompile.
- The tuner's timing runs, `validate`'s self-test and the method share the compiled kernel. Assert in a test that the tuner
  compiles each candidate exactly once.

**5c, `modexp` and `Fermat` (implemented in reduced form: [pr5c-fermat-method.md](pr5c-fermat-method.md); the GPU ladder assembly in `ntheory::modexp` is deferred to phase 2).**
- `ntheory::modexp` assembles the WGSL ladder from `arith`'s generator fragments. The Gerbicz check is a mode of it, not a
  decorator.
- `primality` gains the `PrimalityTest` trait (`async fn verdicts(&mut self, ns: &[BigUint]) -> Result<Vec<Verdict>, Error>`),
  `Fermat::on(Executor)` and `AnyPrimalityTest` (an enum, not a boxed trait object; spec section 7).
- Introduce a real error type `megamath::Error` here instead of `String`: device-level versus ordinary, which today is inferred by
  `gpu.check_health()`.

**5d, `policy::Hybrid` (implemented: [pr5d-hybrid-policy.md](pr5d-hybrid-policy.md)).**
- `bigmont-cli/src/engine.rs` becomes `megamath::policy::Hybrid`: bucket by size, GPU first, CPU re-check, fallback on device
  loss.
- `eprintln!` calls become `observe::Event` variants: device lost, recheck, disagreement, alarm, retarget self-test.
- `Options::inject_*` and `Gpu::inject_*` move behind a `fault-injection` cargo feature, which the tests enable.
- The CLI keeps a thin `Engine` wrapper or calls `Hybrid` directly.
- **Environment seam** (spec section 9; no earlier PR covers it): `AdapterSelector::from_env`, `gpu::instance_backends` and
  `poll_timeout_from_env` (`BIGMONT_INSTANCE_BACKENDS`, `BIGMONT_POLL_TIMEOUT_MS`) leave the library, and so does the
  `eprintln!` in `gpu.rs` that warns about a bad `BIGMONT_INSTANCE_BACKENDS`: shells read the environment and pass values, and
  the warning becomes an `observe::Event`.

**Done when (all four):**
- every engine test passes against `Hybrid`;
- the `devloss` tests pass with the feature on;
- with the feature off, no public item mentions injection;
- `rust.html` passes.

## PR 6: Scheduling (spec section 10, step 6; implemented in reduced form: [pr6-schedule-search.md](pr6-schedule-search.md))

- `schedule::Search::new(batch, plan, rule)` with `async fn step(&mut self, test) -> Result<Option<Wave>, Error>` and
  `finish(self) -> Outcome`.
- `RetireRule` trait (spec open question: trait from the start; the plan takes the spec's assumption) with `primality::FirstHit`.
- `WavePlan` with `Fixed { chunk, growth }` (today's `early_exit::schedule`) and `Adaptive { target_batch }`.
- **New:** numbers are uploaded once per search, and each wave selects positions by an index buffer. This changes the kernel's
  inputs, so it needs differential tests and a browser run.
- `bigmont-cli`'s `early_exit::run_waves` becomes a caller of `Search`. The existing `tests/early_exit.rs` fixtures (byte-identical
  output to the CUDA driver) must still pass unchanged.
- Measure `Fixed` against `Adaptive` on at least two vendors. Pick the default from your measurements and record the numbers
  under `docs/results/`.

## PR 7: Data (spec section 11, step 7; implemented: [pr7-io-batch-results.md](pr7-io-batch-results.md))

- **Decide first** (spec section 15, open):
  - one container for all limb widths or one per width;
  - the hash function;
  - whether results carry timing.
  Record the answers in the spec before writing code.
- `io::Batch` and `io::Results` encode to and decode from bytes (no filesystem). Header: magic `MEGAMATH`, format version, record
  kind, number width, count, checksum. Results link to their batch by its hash. Statuses `Skipped` and `Failed` sit alongside the
  problem's outcomes. Each problem supplies a codebook (`primality/v1`).
- An optional `serde` feature.
- **Also decide** whether the CLI keeps reading Beacon's `G2C1`/`G2V1` (the README promises drop-in compatibility today, and the
  spec's principle says consumers adapt). The CLI does the file I/O; `Verdict::byte` moves into the primality codebook.
- **Done when:** round-trip and corruption tests (bad magic, wrong checksum, mismatched hash) pass, and the CLI's file tests are
  updated, with every format change listed in the changelog.

## PR 8: Public surface and guards (spec sections 7 and 8, step 8; implemented in reduced form: [pr8-public-surface.md](pr8-public-surface.md))

- `megamath::prelude`. `Fermat::tuned(&gpu, bits, &cache)`. Documented areas (math, runtime, io) in the crate docs.
- GPU executor: `submit` split from `collect`, so several dispatches can be in flight. A preparation phase (conversion, upload)
  separate from the run, so a caller can lock only the GPU phase. The spec suspects `fermat_async` awaits each dispatch; confirm
  in `runner.rs` first.
- **Architecture test:** a test that reads `src/**/*.rs` and fails if a module imports from a level above it (spec section 4's
  direction).
- **Performance guards:** one benchmark example per method that writes throughput per device, plus a comparison against a stored
  baseline with a stated margin. Report regressions; do not fail CI on a noisy runner.

## PR 9: Shells and suites (spec section 4, step 9)

- Layout:
  - `crates/megamath` becomes `megamath/`;
  - `bigmont-cli` becomes `shells/cli` (arguments, files, locks, printing only);
  - `megamath-support` becomes `tests/support`;
  - `tests/cli` runs the real binary;
  - `tests/browser` replaces `web/` and `bigmont-wasm`: an unpublished wasm-bindgen harness with kernels generated at test time
    instead of committed. It covers what `index.html`, `fermat.html` and `rust.html` cover today.
- Decide the binary, environment-variable and repository renames (spec section 15).
- Update CI paths, `check_tested_on.py` patterns, `AGENTS.md`, `README.md` and `web/README.md`'s successor.
