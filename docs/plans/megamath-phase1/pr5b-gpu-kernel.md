# PR 5b: The GPU executor and one `Kernel` (record of what was done)

Like `pr4` and `pr5a`, this records the work as implemented (two commits on `refactor/megamath-phase1`), so the next PRs and a
reviewer can see what moved and why.

**Spec:** `docs/library-structure.md` sections 5 and 7 ("Generating, compiling and running are three steps") and step 5 of
section 14. Roadmap: `README.md` in this folder, "5b, GPU `Kernel`".

## Commit 1: the move (`refactor!: the GPU executor moves under executor::gpu`)

A pure move, kept apart so the second commit's diff is only the new behaviour:

| Before | After |
|---|---|
| `megamath::gpu` (`src/gpu.rs`) | `megamath::executor::gpu` (`src/executor/gpu/mod.rs`) |
| `megamath::runner` (`src/runner.rs`) | `megamath::executor::gpu::runner` (`src/executor/gpu/runner.rs`) |

57 lines changed, all of them import paths, doc links and the checker fixture's path. The `Runner` moves with the device because
the spec puts "today's runner" in `executor/gpu`; 5c replaces it with `primality::Fermat` over the same executor.

## Commit 2: one `Kernel` for every mode

New file `crates/megamath/src/executor/gpu/kernel.rs`:

- `Mode { Squaring, Fermat, Multiply }`: the three pipelines have different bindings (4, 6 and 5), so each is its own kernel.
- `Kernel { cfg, mode, device, pipeline }`, `Clone` (the pipeline is a handle; a clone shares the compilation).
  - `Kernel::compile_async(gpu, cfg, mode)` always compiles; `compile_with_source_async` is the fault-injection seam (the
    `Runner::*_with_source_async` functions use it, and such kernels are never shared).
  - `expect(gpu, mode)`: a kernel in the wrong mode, or on another device than it was compiled on ("compile it again"), is an `Err`.
  - `run_squarings_async` and `run_multiplies_async` run a kernel (what `SquaringKernel::run_async` and the one-shot
    `run_mul_async` did; the free functions `run_async` and `run_mul_async` stay as compile-and-run wrappers).
- `Gpu` gains a per-device cache: `Gpu::kernel_async(cfg, mode)` compiles a `(configuration, mode)` once and returns clones;
  `Gpu::compile_counts()` lists how often each was compiled (every compile counts, shared or not); `Gpu::retain_kernels(keep)`
  releases what the cache holds. The cache belongs to the `Gpu`, so a reopened device starts empty and device-loss recovery
  recompiles, as the spec says.

Callers:

- `tune::measure` takes its squaring kernel from `kernel_async`; `validate::run_checks` takes the same one, and the self-test's
  `Runner::new_async` takes the Fermat kernel from the same cache. `autotune` releases the squaring (and any Fermat) kernels of
  the candidates that lost, so a tuned class keeps only the winner's.
- `Runner` keeps a `Kernel` instead of a `ComputePipeline`; `Gec` keeps the multiply `Kernel`. New
  `Runner::new_with_kernel_async` and `Runner::enable_gec_with_kernel_async` take a kernel; `new_async` and `enable_gec_async`
  get theirs from the cache.
- `SquaringKernel` is removed.

## Decisions

1. **The cache lives in `Gpu`, not in the caller.** The spec called a per-device cache "optional later", but it is the only way the
   tuner, the self-test and the method share a kernel without every caller (CLI engine, tests, wasm) passing one around. It is
   per device by construction, and the counts it keeps are what the "compiled once" test asserts.
2. **Eviction is explicit and narrow.** Holding every candidate's kernel for the life of the device would keep about two dozen
   pipelines alive (more on a software rasteriser), so `autotune` releases only the candidates of its own call that lost. Kernels
   other callers share are untouched. Handed-out clones stay valid.
3. **The free functions still compile on every call.** `run_async` and `run_mul_async` are one-shot harnesses (the differential
   tests); making them use the cache would change what those tests exercise.
4. **Check order is preserved.** `Kernel::check` applies what each entry point applied before, in the same order (configuration,
   capabilities, subgroups, health). The Fermat mode always needs subgroups; the other modes only where the configuration does.
5. **Not done here: the engine's per-class winner is not pre-built.** The runner for the winner gets its Fermat kernel from the
   cache the self-test filled, so nothing compiles twice; but a device reopened after a loss starts with an empty cache, which is
   the intended recompile.

## Verified

- `cargo fmt --check`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`, `cargo doc` (no warnings),
  `cargo check -p megamath -p bigmont-wasm --target wasm32-unknown-unknown --locked`, the Python checker tests.
- New tests: `chain.rs` (`a_shared_kernel_is_compiled_once`, `a_kernel_refuses_another_mode`, and the existing
  other-device test now on `Kernel`), `devloss.rs` (a cached kernel on a destroyed device still gives "device lost"),
  `tune.rs` (`autotune_compiles_each_kernel_once_and_the_winners_runner_reuses_it`: every kernel compiled once, one squaring
  compile per candidate, and the winner's `Runner` compiles nothing).
- Full suite on `55335d2`: 34 test binaries, 298 passed, 0 failed, 0 ignored (20 min 31 s, one AMD GPU only). That is 5a's 295 plus
  the three new tests.

## Not done

- No browser run: `megamath` changed, so a PR needs `rust.html`; none was run. The wasm32 build is compile-checked only.
- Only an AMD RX 6700 XT was available. The compile-count saving matters most on a software rasteriser, which was not timed
  after this change; do not quote a figure from it.
- `Kernel` is not yet used by an `Err` type of its own: errors are still `String` (5c introduces `megamath::Error`).
