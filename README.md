# megamath

A portable GPU engine for batched base-2 Fermat probable-prime tests of large integers (tested up to about 2,000
bits), on any GPU that [wgpu](https://wgpu.rs) supports, with a pure-Rust CPU fallback and kernels written so they can
also run in a browser through WebGPU. It was built for prime-gap searches, but the engine itself is generic: it takes
a list of odd integers and returns one verdict each.

The repository was renamed from `bigmont-wgpu` to `megamath`, after its library, and the command-line tool, the `BIGMONT_*`
environment variables and the tuning-cache folder were renamed with it (see the changelog). GitHub redirects the old
repository address.

**Status: experimental.** Verdicts are checked against independent references, but performance is still being tuned,
some platforms are untested, and the evidence behind several design choices is thin. Known gaps are tracked in the
[issue tracker](../../issues).

## Why this exists: compatibility first

The fastest implementations of this workload are usually written for one vendor, CUDA on NVIDIA for example, which
ties a search to specific hardware and an operating system. A search of this kind is a volunteer-scale job that can
use whatever hardware people already own: AMD and Intel cards, Apple silicon, laptops with integrated GPUs, and
eventually a browser tab.

This project exists to make that work run on all of them from one code base, and every design choice follows from it:

- **One kernel source, many backends.** The kernels are generated WGSL, run through wgpu on Vulkan, DX12 and Metal and
  through WebGPU in a browser, with no vendor-specific code paths.
- **Capabilities, not vendor names.** What a kernel needs (subgroups, 64-bit integers) is checked against what the
  adapter offers. The 32-bit-limb kernels need 64-bit integers, which WebGPU does not have, so they are native-only
  and the browser gets the 13-bit kernels instead.
- **Measured, not assumed.** Which kernel shape is fastest differs by GPU, driver and generation, so the autotuner
  measures on the actual device and verifies each candidate against a CPU reference before using it.
- **A CPU path that always works.** With no usable GPU the pure-Rust backend gives the same verdicts.
- **One documented file format.** The `megamath` driver reads candidate files and writes verdict files in the library's
  own container (`megamath::io`: `Batch` and `Results`, magic `MEGAMATH`, a checksum, and a hash that ties the verdicts to
  the candidates they answer). The `G2C1` and `G2V1` files of the CUDA-based pipeline this driver was first built to
  replace are no longer read or written, so that pipeline's feeders have to adapt (the verdict codes are unchanged:
  0 composite, 1 probable prime, 2 retest).

Raw speed matters, but it comes second: where portability and speed conflict, portability wins.

## What it does

- Also provides plain multi-limb multiply/add/subtract as embeddable WGSL (`megamath::kernel::limb_ops`) with a CPU twin, for kernels that need arithmetic next to the Fermat engine, and a multiply for integers of any size, hundreds of millions of digits included (`megamath::arith::hugeint`, on the CPU or on the GPU through `megamath::executor::gpu::hugemul`), and a GPU-resident squaring engine for Mersenne numbers `2^p - 1` (`megamath::executor::gpu::mersenne`, a weighted transform over GF(M31^2) and GF(M61^2) with a CPU twin in `megamath::arith::mersenne`; measured only on an NVIDIA GPU). Both use `SHADER_INT64` where the device has it and emulate 64-bit integers with pairs of 32-bit words where it does not, so they also run under WebGPU in a browser.
- The engine (`megamath`, `Runner::fermat_async`) takes plain big integers and returns Fermat verdicts. The `megamath`
  command-line driver is one ready-made front end on top of it.
- The driver also implements the in-driver early-exit interface (`--bins`, `--ee SIZES`, `--chunk`, `--growth`, `--lock`)
  of the existing CUDA pipeline's feeders: candidates are grouped into ks, tested in waves, and a k stops at its first
  probable prime; a position that was never tested has the status `Skipped` in the results (the old `--marker` byte is
  gone). Its verdicts equalled the CUDA driver's on that pipeline's own fixtures when it still wrote that pipeline's
  files (see [`docs/results/2026-11-25-early-exit-validation.md`](docs/results/2026-11-25-early-exit-validation.md));
  it is much slower at start-up for now (issue #21).
- Runs the base-2 Fermat test with cooperative Montgomery arithmetic: several GPU lanes share one number, using
  subgroup shuffles for the cross-lane work, written in WGSL.
- Measures instead of guessing. An autotuner tries every kernel shape the adapter can run (limb width, lanes per
  number, workgroup size), checks each one against a CPU reference on that adapter, and caches the fastest.
- Never trusts the GPU alone: every GPU probable prime is re-checked on the CPU, a sample of composites is
  re-checked too, and a device that is lost mid-run is re-opened (or the work moves to the CPU).

### Two limb schemes

| Scheme | Limbs | Needs | Runs in a browser |
|---|---|---|---|
| 13-bit | 13-bit limbs in `u32`, deferred carries | nothing optional; subgroups for the fast, cooperative form | yes |
| 32-bit | 32-bit limbs, `u64` products | subgroups and 64-bit integers in shaders (`SHADER_INT64`) | no (WGSL has no 64-bit integers there) |

Which one is faster depends on the GPU, so it is not hard-coded: `--limbs auto` (the default) measures both and keeps
the faster.

On an adapter without subgroups the 13-bit scheme runs with one lane per number instead, which needs no
cross-lane work. `--backend gpu` uses it; `--backend auto` keeps the CPU there, because one lane per number is not always
faster than the CPU: at 2,029 bits it reached 1.2 times a 16-thread CPU on one GPU and 0.16 times on another
([measurements](docs/results/2026-12-24-one-lane-without-subgroups.md)).

## Quick start

Requires a recent stable Rust (edition 2024) and a GPU with a Vulkan, DX12 or Metal driver. Without a usable GPU the
CPU backend runs instead.

```sh
cargo build --release

# Pick and verify the fastest kernel for this machine (writes a per-user cache)
target/release/megamath tune --bits 2029

# Test a candidate file; writes a verdict file
target/release/megamath cand.bin verdict.bin

# Same, with a known-answer check against an expected verdict file
target/release/megamath canary cand.bin expected.bin

# Make a candidate file of random odd 2,029-bit numbers plus a few probable primes
cargo run --release -p megamath-cli --example make_candidates -- --bits 2029 131072 7 cand.bin
```

Useful flags: `--backend auto|gpu|cpu`, `--adapter SUBSTR` and `--vk-backend SUBSTR` to pick a device, `--limbs
auto|13|32`, `--retune`, `--cache PATH | --no-cache`, `--verify-rate N`, `--capacity N`, `--gec`, `--sieve B`, `--repeat N`. Run `megamath` with no
arguments for the full usage. `--backend auto` uses the GPU when there is one, except for candidates of at most 64 bits, which
the CPU tests faster. The tuning cache lives at `$MEGAMATH_CACHE`, else `%LOCALAPPDATA%\megamath\tune.cache`
(Windows) or `$XDG_CACHE_HOME/megamath/tune.cache` / `~/.cache/megamath/tune.cache`.

## Sieving small factors

`--sieve B` (`policy::Options::sieve`) divides every odd candidate by the odd primes up to `B` on the CPU first, and
answers one with such a factor (other than itself, so a small prime is still tested) composite without a Fermat test.
It is off by default. It helps where the candidates were not sieved already; a feeder that sieves upstream leaves it
nothing to find.

**It changes one kind of verdict.** The Fermat test calls a base-2 pseudoprime a probable prime. If the pseudoprime has a
factor up to `B` (341 = 11 * 31), the sieve proves it composite: verdict 0, not 1. In early-exit mode such a number then no
longer retires its k. A canary's expected verdicts must therefore be made with the same `B`, or hold no such number.

Sieved candidates are counted as `sieved` in the summary line, not among the tests, the re-checks or the Gerbicz checks
(there is no exponentiation to check; the division runs on the CPU and is trusted, like the rest of the host's work).
Fewer candidates reach the GPU, and a group of equal-length candidates that the sieve leaves smaller than the GPU
threshold (64) runs on the CPU.

On 131,072 random odd 2,029-bit candidates `--sieve 10000` removed 87.7 % and cut the time from 1.74 s to 0.30 s, measured
on one machine (RTX 4070 Laptop, NVIDIA 620.73.04, Vulkan; Ryzen 7 7840HS); see
[the results](docs/results/2026-12-24-small-prime-sieve.md) for other bounds and the CPU backend.

## Error checking (Gerbicz)

`--gec` runs every Fermat test with the Gerbicz-Li error check, on the GPU and on the CPU. It is off by default, as
it is in the CUDA driver this one replaces, and with it off nothing changes. The ladder is split into blocks of 40 squarings; at each block boundary the
state is folded into two running products, and at the end one extra exponentiation checks that they agree mod n, so a
bit flipped anywhere in a block's computation is caught with overwhelming probability. The last `(bits - 1) % 40` iterations belong to no block, so
they are covered by recomputation instead: they are run twice, once on the ladder state and once on a copy taken at the
last block boundary, and the two results must agree. A candidate shorter than one block is covered entirely this way.

A candidate that fails either check gets **verdict byte 2** in the verdict file: neither composite nor probable
prime, a request to test it again (the same contract the CUDA driver has). It is counted in the summary line (`GEC
alarms`) and, with `--ee`, in the `gec_alarm=` field of the `g1_fermat[EE]` line, and a k with a verdict 2 is retired
like one with a probable prime, as the CUDA driver does. Clean runs never alarm, and their verdicts are byte-identical
to a run without `--gec`. Every probable prime is still re-checked on the CPU, as before; an alarm is not re-checked,
since the point of 2 is to leave the decision to the caller. The CPU runs the same check: buckets it answers
(`--backend cpu`, fewer candidates than the GPU threshold, or after a GPU error) and its re-checks of GPU verdicts are
checked too, so with `--gec` every Fermat verdict is either checked or 2. A re-check that alarms makes the candidate 2 as well,
since neither computation can then be trusted. On the CPU the check adds two multiplies per block of 40 squarings, about
40 squarings plus the `2^(sum V)` ladder per candidate, and runs the last `(bits - 1) % 40` iterations twice; its cost
was not measured.

How the detector is tested: the runner tests (`megamath/tests/gec.rs`) build the runner from mutated
kernel sources that simulate a faulty device, and the real runner, kernels and host comparison run on top of them. The
simulated faults are a flipped register mid-block and in the tail, a flipped bit arriving from a load at a dispatch
start, a faulty multiply unit, corrupted memory cells (the modulus, `-n^-1` and the exponent), and a modulus that is
wrong on every load while the buffer is intact. Each must alarm exactly the hit candidates, a hit probable prime
included, and a fault condition that never fires must leave the run clean. The algorithm is also checked against a CPU
model in `megamath-support`, and the engine's handling of an alarm (counted, never re-checked, never overruled) is
unit-tested without a GPU. The CPU check (`megamath::ntheory::modexp::fermat_base2_gec`) is written over a small arithmetic trait, and
its tests (`megamath/tests/cpu.rs`) run it on a wrapper of the real arithmetic that corrupts the output of one
chosen operation: in a block, at a block boundary, in either tail computation and in the final check. Every such fault
must alarm, a hit probable prime included, and a fault position past the end must leave the run clean.

What the check does not cover:

- Work done on the host. The Montgomery inputs (`R mod n`, `2R mod n`, `-n^-1`), the exponent sums and the final
  comparisons are computed on the CPU and are not checked. A fault on the device that keeps the identity intact is
  possible only with negligible probability. That includes a modulus that every kernel reads wrong: the check's products
  start from `R mod n`, computed on the host from the true `n`, so the identity fails for the wrong modulus (the tests
  confirm this). An unchecked run in the same situation gives a silent false composite. Only an independent computation
  catches errors outside the check: the CPU re-check of probable primes, `--verify-rate` samples, and Beacon's canary
  and notary.
- The final read of the result when no tail recomputation runs (a candidate whose `bits - 1` is a multiple of 40, for
  example 41 or 2,001 bits): the last block is covered by the identity, so a fault in the ladder itself still alarms,
  but the copy of the final value back to the host is not compared with anything. The window is narrow (corruption
  of the result after the last block, in device memory or on the read-back); the `--gec` help text says so too.

Cost: on 2,029-bit candidates the check lowered throughput by about 15 % (mean of three plain and three `--gec` runs of
100,003 candidates, 34,112 against 28,927 tests/s, each pair between 14.9 % and 15.4 %), measured on one AMD Radeon RX 6700 XT
(AMD proprietary driver 26.10.1, Vulkan, 13-bit limbs, TPI 8). The CUDA driver's kit notes report 514,850 to 581,795 tests/s with and without its check on an RTX 5090, about 11.5 %. Other GPUs
and drivers were not measured; see [the results](docs/results/2026-11-25-gerbicz-check.md).

## Measurements

Measurements, their methods and their limits are in
[`docs/results/`](docs/results/). They come from a handful of machines with one to three runs
per figure, so this README does not quote them.

## In a browser

`tests/browser/pages/fermat.html` runs the generated 13-bit Fermat kernels from JavaScript and checks every verdict against a BigInt
oracle. `rust.html` in the same folder does the same through the Rust engine itself: `megamath` compiles to wasm32 (async API,
13-bit scheme only, no autotuner yet) and `tests/browser` exposes it to the page, together with the CPU Fermat test, which runs there without WebGPU. The engine currently depends on wgpu at a trunk commit, because the
browser's `subgroups` feature is only exposed by wgpu's WebGPU backend since gfx-rs/wgpu#10265 (not in the 30.0.2 release). See [`tests/browser/README.md`](tests/browser/README.md).

## Layout

| Path | What |
|---|---|
| `tests/support` | ground truth for the tests: exact big-integer references and random generators (dev-only) |
| `megamath` | the library: kernel generators (`unrolled.rs`, `limb32.rs`), `Runner`, adapter and device handling, the autotuner (`tune`) and self-test (`validate`), and the pure-Rust 64-bit-limb Montgomery CPU backend (`arith::montgomery::cpu`, `ntheory::modexp`, `executor::cpu`) |
| `shells/cli` | the `megamath` driver: file formats, the tuning-cache file, the engine that buckets and cross-checks |
| `tests/browser` | the browser harness: test pages, a server that generates the kernels they run, and the wasm entry points |
| `docs/` | design document and measurements (`docs/results/`) |

## Testing

```sh
cargo test --release --workspace --no-fail-fast -- --test-threads=1
```

The GPU tests are strict: a missing adapter or capability fails the test. `MEGAMATH_ALLOW_SKIP=1` turns that into a
loud skip. `MEGAMATH_ADAPTER=SUBSTR` and `MEGAMATH_BACKEND=Vulkan|Dx12|...` pick the device. Run the suite in a single
process with `--test-threads=1`.

## Known gaps

Tracked as [issues](../../issues): performance against vendor-specific implementations, the evidence behind the limb
scheme choice, untested platforms, and missing features.

## Background and credits

The first use is prime-gap searching. The cooperative kernel design is shaped after NVIDIA's
[CGBN](https://github.com/NVlabs/CGBN) library; this repository contains none of its source files. The kernels are
generated WGSL; the tests compare them with independent big-integer references.

The `megamath` driver follows the contract of [Beacon](https://github.com/djuk8/beacon)'s `g1_fermat_v3` CUDA driver
(the exit codes, the verdict byte for a Gerbicz alarm, the early-exit flags), and Beacon's
implementation is the baseline we compare correctness and throughput against. Thanks to its author, djuk8, for
publishing it.

## License

[MIT](LICENSE).
