# PR 5c: The `PrimalityTest` trait, `Fermat` and `megamath::Error` (record of what was done)

Like `pr5a` and `pr5b`, this records the work as implemented (one commit on `refactor/megamath-phase1`). It is a **reduced** 5c:
the roadmap's first bullet (assembling the GPU ladder in `ntheory::modexp`) is deferred, see "Not done".

**Spec:** `docs/library-structure.md` sections 6 (`Verdict`, `PrimalityTest`), 7 (executors, factories, `AnyPrimalityTest`) and
step 5 of section 14. Roadmap: `README.md` in this folder, "5c".

## What was added

| Item | Where |
|---|---|
| `Error { Device, Invalid, Failed }` (`#[non_exhaustive]`), `Error::classify(&Gpu, String)`, `is_device`, `message`, `Display`, `std::error::Error` | `megamath::Error` (`src/error.rs`) |
| `Executor { Cpu { threads }, Gpu(KernelConfig) }` (`Copy`) | `megamath::executor::Executor` |
| `trait PrimalityTest { async fn verdicts(&mut self, ns: &[BigUint]) -> Result<Vec<Verdict>, Error> }` | `megamath::primality` (`primality.rs` became `primality/mod.rs`) |
| `Fermat`: `cpu(threads)`, `gpu(Arc<Gpu>, shape)`, `on(Executor, Option<Arc<Gpu>>)`, `with_gerbicz`, `with_capacity`, `executor()` | `primality/fermat.rs` |
| `AnyPrimalityTest` (`#[non_exhaustive]` enum, one variant today, `From<Fermat>`) | `primality/fermat.rs` |

`Fermat` takes odd numbers of any mix of bit lengths (`Error::Invalid` for an even number or one below 3, naming its index).
CPU: `executor::cpu::fermat_batch` or `fermat_batch_gec`. GPU: the numbers are grouped by bit length, `shape.retarget(bits)` gives
the configuration for each length, one `Runner` per length is built on first use and kept (with `enable_gec_async` when the
Gerbicz check is on), kernels come from `Gpu::kernel_async`, and the verdicts go back in the order of the input. A non-device error
drops that length's runner (its buffers may be in an unknown state); a device error leaves everything to the caller.

## Decisions

1. **`Fermat::on` takes the device as a second argument.** The spec writes `Fermat::on(Executor::Gpu(config))`, but a
   `KernelConfig` names no device, and `verdicts(&mut self, ns)` has none to pass. `Fermat` holds an `Arc<Gpu>`; `Executor` stays a
   small `Copy` value the tuner can return. `Fermat::cpu` and `Fermat::gpu` are the plain constructors.
2. **`Error` classifies at the new boundary only.** `executor::gpu`, `tune` and `validate` still return `Result<_, String>`:
   converting them would change every test that does `err.contains("device lost")` and every engine call site, for no new
   behaviour. `Error::classify` applies the engine's existing rule (`gpu.check_health().is_err() || is_device_error(msg)`), so
   5d's `Hybrid` can use `Error` end to end and the lower layers can migrate then.
3. **Three kinds, by what the caller does.** `Device` (reopen), `Invalid` (fix the input; the same request fails again), `Failed`
   (the device is healthy but this method cannot do it: fall back).
4. **`async fn` in a public trait** needs `#[allow(async_fn_in_trait)]`: the futures are not `Send` on purpose (a browser's GPU
   handles are not), and the trait serves both targets.
5. **`Fermat` does no self-test and no retarget check.** Those are policy (the engine's `retarget_check`); `Hybrid` in 5d owns
   them. `Fermat` runs the shape it is given.

## Verified

- `cargo fmt --check`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`, `cargo doc` (no warnings),
  `cargo check -p megamath -p bigmont-wasm --target wasm32-unknown-unknown --locked`.
- New `crates/megamath/tests/fermat_method.rs` (7 tests): the CPU method equals the exact reference on mixed lengths (threads
  0, 1, 3, with and without the Gerbicz check); invalid numbers are refused with their index; `AnyPrimalityTest` dispatches; an
  executor value builds the method; the GPU method equals the reference on mixed lengths with a capacity that splits dispatches,
  keeps the order (also for a reordered subset), and builds and compiles nothing on a second call; invalid numbers are refused
  before the device is touched; a destroyed device is `Error::Device`, not a panic, and a healthy rejection is `Error::Failed`.
- Full suite: 35 test binaries, 305 passed, 0 failed, 0 ignored (23 min 28 s, one AMD GPU only): 5b's 298 plus the seven new tests.

## Not done

- **The GPU ladder is not assembled in `ntheory::modexp`.** The roadmap's first 5c bullet (the ladder built from `arith`'s WGSL
  fragments, the Gerbicz check as a mode of it) is a large move of the kernel generators (`unrolled*.rs`, `limb32*.rs`,
  `kernel.rs`) with no change to any result or API. It is deferred until the arithmetic seam is named (`ModArith`, phase 2), so the
  generators are moved once. The CPU side already has the Gerbicz check as a mode of `ntheory::modexp`
  (`fermat_base2_gec_with`).
- `Fermat::tuned(&gpu, bits, &cache)` (spec section 7) is not added; it composes `tune::autotune` with `Fermat::gpu` and belongs
  with `Hybrid` in 5d.
- The `bigmont` engine does not use `Fermat` yet (5d).
- No browser run (`rust.html`): `megamath` changed, so a PR needs one. Only an AMD RX 6700 XT was tested.
