# PR 8: public surface and guards (record of what was done, reduced)

Like `pr5a` to `pr7`, this records the work as implemented: one commit on `refactor/megamath-phase1`. The prelude, the factory, the host
half of a chunk, the architecture test and the performance guard are in; the overlap of several dispatches is not.

**Spec:** `docs/library-structure.md` sections 7 and 8 and step 8 of section 14. Roadmap: `README.md` in this folder, "PR 8".

## What was added

- **`megamath::prelude`**: `Error`, `Executor`, `AdapterSelector`, `Gpu`, `Batch`, `Entry`, `Results`, `KernelConfig`, `Event`, `Observer`,
  `Silent`, `Backend`, `Hybrid`, `AnyPrimalityTest`, `Fermat`, `FirstHit`, `PrimalityTest`, `PrimalityV1`, `Verdict`, `Search`, `WavePlan`,
  `Cache`, `MemoryCache`, `SchemeChoice`. Names that would be ambiguous at the root (`policy::Options`, `policy::Report`) stay in their modules.
- **Crate docs** (`lib.rs`): the areas math (`arith`, `ntheory`, `primality`), runtime (`executor`, `kernel`, `tune` and `validate`,
  `policy`, `schedule`, `observe`) and data (`io`), a first test as a doctest, and the rules the library keeps.
- **`Fermat::tuned(gpu, bits, cache)` and `Fermat::tuned_with(gpu, bits, cache, choice, retune, observer)`**: the tuner's winner for the
  adapter, applied at each number's length. They are inherent methods of `Fermat` that live in `tune.rs` (an `impl Fermat` block), because
  the tuner is a layer above the problem: the first version in `primality/fermat.rs` made `primality` import `tune` and `observe`, and the
  architecture test caught it.
- **The host half of a chunk**: `Runner::prepare(&self, ns) -> Prepared` (validation and the Montgomery inputs; takes no `Gpu`, so it can
  run on another thread or outside the lock that guards the device), `Runner::fermat_prepared_async` and `fermat_checked_prepared_async`
  (upload, ladder, read-back). `fermat_async` and `fermat_checked_async` use the same two halves per chunk, so behaviour and the stats are
  unchanged. `Prepared<'a>` borrows the numbers.
- **`tests/architecture.rs`**: reads `src/**/*.rs` (no comments, nothing after the first `#[cfg(test)]`), finds every `crate::module` named,
  and checks the layers in `RANKS` (arith, reference and signal; scheme; the kernel generators; ntheory; executor; error; primality and io;
  observe, tune, validate and schedule; policy; prelude). It fails for a module with no layer, for an import that points up and is not in
  `KNOWN_INVERSIONS`, and for a `KNOWN_INVERSIONS` entry that no longer exists (so the list only shrinks). Four inversions are registered:
  `executor::cpu`, `executor::gpu` and `ntheory` import `primality::Verdict`, and `primality` imports `policy` (the `Hybrid` variant of
  `AnyPrimalityTest`). A fifth (`primality` importing `schedule` for `FirstHit`'s rule) was removed by moving that impl into `schedule`.
- **`examples/perf_guard.rs` and `docs/results/perf-baseline.tsv`**: Fermat on the CPU (all cores) and on the GPU (tuned) at 2,029 bits,
  best of three after a warm-up, as tests per second per device; `--baseline` reports `REGRESSION`, `ok`, `faster`, `new` or `skipped` (a
  different batch size) against a margin (default 15%), and exits 0 unless `--strict`. The baseline was measured once on an AMD Radeon RX
  6700 XT (Vulkan, driver 26.10.1) and a 16-thread CPU: Fermat/cpu 5,765.2 tests/s (256 numbers), Fermat/gpu 41,084.1 tests/s (16,384 numbers).

## Decisions

1. **The architecture test records the real graph instead of an idealised one.** The spec's order (problems over `ntheory` over `arith`,
   executors under problems) is not what the code does today, because the executors and `ntheory` answer with `primality::Verdict`. The test
   pins the order the code can keep, lists what breaks it, and makes the list shrink-only; removing an inversion means moving `Verdict`
   (or the functions that return it) down, which is phase 2 work.
2. **The performance guard reports, it does not gate.** Rates from a shared runner are noisy, and the tuned GPU shape differs between runs.
3. **The baseline holds numbers I measured, with the hardware named**, and says it is only valid there.

## Not done

- **Submit and collect split on the GPU executor** (several dispatches in flight). `fermat_async` awaits every dispatch (confirmed in
  `runner.rs`: `ladder_segments` submits one segment and awaits `wait_async` before sizing the next, which is how the segment length adapts
  to `target_secs`). Overlapping dispatches needs a different way to size segments and measurements on several devices; it is a
  performance change, not a restructuring, and was not attempted blind.
- **Uploading the numbers once with an index buffer per wave** (PR 6's deferred item): kernel inputs change; needs differential tests and a
  browser run.
- A baseline for other vendors, and a CI job that runs the guard (it would need a stable runner).
- The prelude does not re-export the `io` or `schedule` helper types beyond those listed.

## Verified

`cargo fmt --check`, clippy `-D warnings` with all features, `cargo doc` (no warnings), the wasm32 check, the full suite on the final tree (39 test binaries,
345 passed, 0 failed, 24 min 33 s, one AMD GPU), and `rust.html` in the built-in browser pane (Chromium 156, Windows 11): `tpi=8`, `tpi=8&gec=1`,
`tpi=8&squaring=symmetric` and `tpi=4&wg=128&squaring=symmetric-pairs&gec=1` at 255, 1019 and 2029 bits, all `PASS` with 0 mismatches and 0 alarms.
