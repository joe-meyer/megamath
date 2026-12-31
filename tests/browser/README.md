# Browser harness

The pages in `pages/` run the library in a browser's own WebGPU (and, in `rust.html`, its CPU Fermat test in wasm) and check every result against a BigInt oracle. Nothing here runs in CI (CI only compiles `megamath` and this crate for wasm32); a person runs the pages in a WebGPU browser with subgroup support before a change that can reach one is proposed (see `AGENTS.md`). Tested on Chrome 156 and 159. Firefox 162 has no `subgroups` feature, so only `limb_ops.html`, `engines.html` and the TPI 1 kernels (`fermat.html`, and `rust.html` with `tpi=1`) run in it (see `docs/results/2026-12-25-platforms-and-browsers.md`). A page prints `SKIP` for a kernel the adapter cannot run.

The kernels the pages compile are **generated, not committed**: the `serve` binary answers `kernels/NAME.wgsl` and `kernels/matrix/NAME.wgsl` from `megamath`'s generators (`src/kernels.rs` lists the names and what each stands for), so a page can never run a kernel the generators no longer produce. The browser forms start with `enable subgroups;` and `diagnostic(off, subgroup_uniformity);` (see `docs/results/2026-11-24-browser-test.md` for why).

Serve the pages and open one in a WebGPU browser:

    cargo run --release -p megamath-wasm --bin serve          # http://localhost:8765/, localhost only; --port N, --pages DIR
    # http://localhost:8765/index.html?k=unrolled_tpi8_wg64
    # several at once: ?k=unrolled_tpi4_wg64,unrolled_tpi8_wg64,rolled_tpi8_wg64

## Squaring kernels (`index.html`)

`index.html` compiles a squaring-mode kernel, checks it against a BigInt oracle and times it. The page prepends the two browser lines itself. Results are shown in the page and kept in `window.__runs`.

## Fermat-ladder page (`fermat.html`)

`fermat.html` runs the Fermat ladder end to end: it compiles a kernel from `kernels/matrix/`, runs the base-2 Fermat test on a mixed batch on the GPU (random composites, probable primes, the all-ones number) and compares every verdict with a BigInt `2^(n-1) mod n == 1` oracle, then times a larger batch of random numbers (verdicts sampled against the oracle).

    http://localhost:8765/fermat.html?k=fermat_b2029_tpi8_wg64,fermat_b254_tpi4_wg64
    ...&compile=1      compile and create the pipeline only
    ...&count=32768    throughput batch size (0 skips it)

Names are `fermat_b<bits>_tpi<T>_wg<W>` (`tpi1` is the kernel for browsers without the `subgroups` feature: no prelude, no subgroup operation); a `sym_` prefix marks the 13-bit symmetric squaring kernel and `sympairs_` the same with packed operands. Names starting `limb32_` are the native-only 32-bit kernels: the page expects the browser to REJECT them (negative control, they use `u64`). The 32-bit scheme has no browser form: `dump_wgsl ... --scheme 32` with a `-browser` form exits 1 with the refusal. `dump_wgsl` (`cargo run --release -p megamath --example dump_wgsl`) prints any of these kernels to a file when one is wanted outside the harness. Results: `docs/results/2026-11-25-browser-fermat-validation.md`.

## The Rust engine and the CPU test in the browser (`rust.html`)

`rust.html` runs the real Rust Fermat runner (`megamath`, compiled to wasm32 by this crate's `src/wasm.rs`, which also exposes the huge multiply and the Mersenne engine to `engines.html`) on the page's WebGPU, for several sizes and kernel shapes, and compares every verdict with a BigInt oracle. Only the 13-bit limb scheme runs in a browser (no 64-bit shader integers), the kernel shape is chosen by the page (`?tpi=8&wg=64`; there is no autotuner in the browser yet), and nothing times out: a device that hangs without being lost keeps the page waiting, while a reported device loss rejects the call.

The page also runs the library's CPU Fermat test in the same wasm, which needs no WebGPU: `cpu_fermat_hex` (plain) and `cpu_fermat_checked_hex` (with the Gerbicz error check) each take one number of any size as hex and return the verdict byte (0 composite, 1 probable prime, 2 the check failed). Both run on every number the GPU gets, on every number below 4,096 and on numbers at the edges of the CPU's 64-bit limbs, and every verdict is compared with the same BigInt oracle; a check failure counts as a mismatch. They run on the page's thread, one number at a time, so they suit rare jobs (checking a GPU probable prime again, a browser without WebGPU), not throughput. Real threads and wasm SIMD are not used.

`window.__rust` holds the two parts apart, as `gpu` and `cpu` (each `ran`, `ok`, `error`), and `window.__rust.ok` is true only when both passed. In a browser without WebGPU, or without an adapter that fits, the CPU part still runs and the page says `GPU: NOT RUN; CPU: PASS` and ends in `INCOMPLETE`: that is a pass for the CPU test only, not for the Rust engine.

Build the wasm into `pages/pkg/` (ignored by git), then serve:

    rustup target add wasm32-unknown-unknown
    cargo install wasm-bindgen-cli --version 0.2.130 --locked     # must match the wasm-bindgen in Cargo.lock
    cargo build -p megamath-wasm --target wasm32-unknown-unknown --release --lib
    wasm-bindgen --target web --out-dir tests/browser/pages/pkg target/wasm32-unknown-unknown/release/megamath_wasm.wasm
    cargo run --release -p megamath-wasm --bin serve
    # then open http://localhost:8765/rust.html?bits=255,1019,2029&tpi=8
    # add &gec=1 to run with the Gerbicz error check (every verdict must still match, no alarms)
    # &squaring=symmetric or symmetric-pairs picks the symmetric squaring kernel

## The huge multiply and the Mersenne engine in the browser (`engines.html`)

`engines.html` uses the same `pkg/` as `rust.html`. It runs the GPU huge multiply and the GPU Mersenne engine on the page's WebGPU. A browser has no 64-bit shader integers, so both pick their emulated form (`megamath::kernel::Int64Mode::Emulated`, pairs of 32-bit words; the page prints which form ran). It checks against BigInt: products of random and all-ones operands up to 70,000 limbs, five squarings and one product modulo `2^p - 1` for `p` up to 86,243, and the Gerbicz-Li checked probable-prime test on Mersenne primes and composites up to `M9691`, and that test on `M4423` stopped after a block, its checkpoint put through IndexedDB, and continued. `?big=1` adds products of a million limbs each and `M44497`. Results are also in `window.__engines`.

    # http://localhost:8765/engines.html
    # http://localhost:8765/engines.html?big=1
    # http://localhost:8765/engines.html?run=44497&seconds=2

`?run=P` tests the one number `2^P - 1` in pieces of `&seconds=S` (default 5) and `&block=N` squarings a block (default 100), and keeps a verified checkpoint after each piece in the browser's IndexedDB. Stop it with its button, or reload or close the page at any moment: the next load continues from the last checkpoint kept (`runs[0].resumedAt` in `window.__engines`), and the checkpoint is deleted when the test ends. `&fresh=1` drops it and starts again, which a checkpoint the page refuses needs.

**Headless Chrome on Linux.** To run the pages without a display, start Chrome with `--headless=new --enable-unsafe-webgpu --enable-features=Vulkan --ignore-gpu-blocklist --use-angle=vulkan --enable-gpu` and read `window.__engines` (or `window.__rust`) over the DevTools protocol once its `done` is true. Without the last three flags, headless Chrome gives the CPU adapter SwiftShader instead of the GPU. On a machine with two GPUs, `--use-webgpu-power-preference=force-high-performance` (or `force-low-power`) picks one; read `(await navigator.gpu.requestAdapter()).info` to see which one ran. `--dump-dom` does not work here: it returns the page before the module script has run.

**wgpu is pinned to trunk for now.** The browser needs wgpu to map its `subgroups` feature to `wgpu::Features::SUBGROUP` ([gfx-rs/wgpu#10265](https://github.com/gfx-rs/wgpu/pull/10265), released in wgpu 31), and the native 32-bit kernels need `enable wgpu_int64;` ([gfx-rs/wgpu#11155](https://github.com/gfx-rs/wgpu/pull/11155), merged to trunk on 2026-12-08, after 31.0.1). So `megamath` and `megamath-cli` depend on wgpu at trunk commit `866211c6` (see the comment in their `Cargo.toml`), and the builds above need no patch. Switch back to a crates.io version as soon as a release contains #11155. Compiling for wasm32 does not depend on it; only running on the GPU does.

## What is tested automatically

`cargo test -p megamath-wasm` (native) checks that every kernel name the pages use generates a kernel, that the browser forms carry the prelude and the native 32-bit forms use `u64`, that bad names are refused, and that the server answers pages, generated kernels and 404s, and cannot be made to read outside `pages/`. Whether a browser accepts and runs the kernels is only checked by running the pages.
