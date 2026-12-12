# PR 5d: `policy::Hybrid`, the environment seam and the fault-injection feature (record of what was done)

Like `pr5a` to `pr5c`, this records the work as implemented: two commits on `refactor/megamath-phase1`.

**Spec:** `docs/library-structure.md` sections 4, 7 ("Policies decide between executors", "Decorator or mode?") and 9 (no
environment in the library), step 5 of section 14. Roadmap: `README.md` in this folder, "5d".

## Commit 1: the environment seam (`refactor!: the library no longer reads the environment`)

The shells read the variables and pass values in:

| Removed from `megamath` | Now |
|---|---|
| `AdapterSelector::from_env`, `Gpu::new` | `bigmont_cli::env::{selector_from_env, open_gpu}` for the binary and its tests; `crates/megamath/tests/common/gpu_env.rs` for the library's tests and examples (a second, test-only copy of about 25 lines) |
| `poll_timeout_from_env`, `parse_poll_timeout_ms` | `bigmont_cli::env::{poll_timeout_from_env, parse_poll_timeout_ms}` (the parser's tests moved with it); `Gpu` starts with `DEFAULT_POLL_TIMEOUT` |
| `instance_backends()` (and its `eprintln!` warning for a bad list) | `bigmont_cli::env::instance_backends_from_env` prints the warning; the library keeps the pure parser `parse_instance_backends` and the constant `DEFAULT_INSTANCE_BACKENDS` |

`AdapterSelector` gains `instance_backends: Option<wgpu::Backends>`; the process keeps one wgpu instance per distinct set (it was one
`OnceLock`), so the old "first call wins" silence is gone. `Gpu::list_adapters_async` takes the instance backends.
`crates/megamath/src` contains no `std::env`.

## Commit 2: `policy::Hybrid` and the `fault-injection` feature

`bigmont-cli/src/engine.rs` (775 lines plus tests) moved into `crates/megamath/src/policy.rs`, ported rather than redesigned:

- `Backend`, `Options` (without the cache path), `Report` (was `EngineReport`), `Hybrid`. `Hybrid::open(opts, cache, observer).await`
  takes the tuning `Cache` and a boxed `Observer`; `verdicts` is the `PrimalityTest` impl, so `Hybrid` also joins
  `AnyPrimalityTest`. Degenerate inputs (below 2, even, 2) are answered, not refused. A demanded-but-missing GPU is
  `Error::Failed`.
- Async throughout; the `pollster::block_on` calls became `.await`; `Instant` is `web_time`; `Gpu::open` natively and
  `Gpu::open_async` on wasm32. The module compiles for wasm32 (checked, not run).
- Every `eprintln!` is an `observe::Event` variant: `Alarms { count, of, bits, source: AlarmSource }`, `Disagreement`, `DeviceFailed`,
  `ReopenFailed`, `ReopenedUnusable`, `DifferentAdapter`, `Reopened`, `CpuOnly`, `Unavailable`, `RetargetFailed`, `GpuUnusable`,
  `GpuBucketFailed`. `bigmont_cli::log::line` renders each with the exact wording the engine printed (unit-tested), so the
  driver's stderr is unchanged.
- `bigmont_cli::engine::Engine` stays as a blocking wrapper (`pollster::block_on`) that builds the `FileCache` and the
  `StderrObserver`, copies the options, and returns verdict bytes. The CLI keeps its own `Options` (with `cache: Option<PathBuf>`)
  so no test or call site changed shape; `EngineReport` is `policy::Report`.
- Feature `fault-injection` on `megamath` (forwarded by `bigmont-cli`): `Gpu::inject_poll_panic`, `Gpu::wait_with`,
  `Gpu::leaks_on_drop`, `Kernel::compile_with_source_async`, `Runner::new_with_source_async`, `Runner::enable_gec_with_source_async`,
  `Options::inject_loss_on_open`, `Hybrid::inject_{device_loss,poll_panic,adapter_change}`, `Event::Injected`, and the CLI's `Engine`
  hooks. Off by default. The crates' own tests turn it on with a dev-dependency on themselves (so `cargo test -p megamath`
  alone works); `cargo clippy --all-features` and CI's nextest `--all-features` turn it on too. With it off no public item
  mentions injection (checked in the generated docs).
- The engine's unit tests moved with the code (the integrity pass, the re-open rules, the retarget self-test, the CPU re-check).
  New `crates/megamath/tests/hybrid.rs`: the CPU policy as an `AnyPrimalityTest`; the GPU policy against the exact reference with
  the observer seeing the tuning timings; a destroyed device reported through `DeviceFailed`, `Injected` and `Reopened` and the
  bucket redone; a demanded GPU that is missing is an error.

## Decisions

1. **Ported, not redesigned.** `Hybrid` keeps its own per-length `Runner` map and the engine's rules (a failed runner sends that
   length to the CPU for good; the retarget self-test; the re-open budget). The spec's picture of `Hybrid` holding two `Fermat`
   instances is a later refinement: `Fermat` rebuilds a failed runner on the next call, which would change behaviour.
2. **The cache and the observer are arguments of `open`, not fields of `Options`**, so `Options` stays `Clone + Debug` and the
   library takes no stance on how a cache is stored.
3. **Two copies of the environment reading** (the binary's and the tests'): the library tests cannot depend on `bigmont-cli`.
4. **A dev-dependency on the crate itself** enables the feature for its own tests. It adds one line each to `Cargo.lock`.
5. **The timed-out-wait message no longer names `BIGMONT_POLL_TIMEOUT_MS`**: the library does not know the variable.

## Verified

- `cargo fmt --check`, `cargo clippy --workspace --all-targets` with and without `--all-features` (`-D warnings`),
  `cargo doc` (no warnings; with the feature off, no item mentions injection),
  `cargo check -p megamath -p bigmont-wasm --target wasm32-unknown-unknown --locked`, `cargo check --workspace --locked`.
- Full suite: 36 test binaries, 315 passed, 0 failed, 0 ignored (26 min 37 s, one AMD GPU only).

## Not done

- No browser run (`rust.html`); `megamath` changed, so a PR needs one. The wasm32 build of `policy` is compile-checked only.
- `Fermat::tuned` and the idea of `Hybrid` composing two `Fermat` instances (see decision 1).
- The `Error` type is used at `Hybrid`'s boundary only; the lower layers still return `String`.
- The architecture test and performance guards belong to PR 8.
