# PR 9: shells and suites (record of what was done, reduced)

Like `pr5a` to `pr8`, this records the work as implemented: one commit on `refactor/megamath-phase1`. The directory layout, the browser
harness with generated kernels and the CI path updates are in; moving logic out of the CLI and splitting the CLI tests into `tests/cli`
are not, and the renames were decided as "keep".

**Spec:** `docs/library-structure.md` sections 4 and 15 and step 9 of section 14. Roadmap: `README.md` in this folder, "PR 9".

## What was done

- **Layout** (`git mv`, so history follows): `crates/megamath` is `megamath/`; `crates/bigmont-cli` is `shells/cli`;
  `crates/megamath-support` is `tests/support`; `crates/bigmont-wasm` and `web/` are `tests/browser` (pages in `tests/browser/pages/`).
  `crates/` and `web/` no longer exist. Package, binary and library names are unchanged, so no `use` line changed; only the relative
  paths in four `Cargo.toml` files and one `#[path]` did. `Cargo.lock` is unchanged.
- **`tests/browser` (package `bigmont-wasm`, now `publish = false`)** is the harness:
  - `src/kernels.rs`: `generate(name)` maps a requested kernel name to the kernel it stands for (`rolled_`/`unrolled_tpi<T>_wg<W>`,
    `fermat_tpi8_wg64`, and `matrix/[sym_|sympairs_|limb32_native_]fermat_b<B>_tpi<T>_wg<W>` and `squarings_...`), and `all_names()`
    lists the 57 names the pages use.
  - `src/http.rs` and `src/bin/serve.rs`: a localhost-only, GET-only file server (`cargo run --release -p bigmont-wasm --bin serve`)
    that serves `pages/` and answers `kernels/...wgsl` from `generate`. `respond` is a pure function and is unit-tested; a path cannot
    leave `pages/`.
  - `src/wasm.rs`: the former `bigmont-wasm` entry points (`Engine`), unchanged, wasm32 only.
  - `web/kernels/` (52 committed WGSL files) is deleted. Before deleting, every one of the 57 names was compared with its committed
    file: the 52 Fermat and matrix kernels were byte-identical; the five squaring-mode kernels (`rolled_tpi8`, `unrolled_tpi4/8/16/32`)
    differed only in two comment lines (`= 160` against `= number of limbs`, `= 20 steps` against `<= 20 steps`) that an older generator
    wrote. The generated form is the canonical one now.
- **CI and tooling paths**: `check_tested_on.py` patterns (`megamath/src`, `shells/*/src`, `tests/browser/src`, Cargo manifests,
  `tests/browser/pages/` non-markdown), its tests, the PR template, `ci.yml` comment, `.gitignore` (`tests/browser/pages/pkg/`),
  `AGENTS.md`, `README.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, the page texts and `tests/browser/README.md` (the old `web/README.md`).
  `wasm-check` runs the same command (`-p megamath -p bigmont-wasm`).

## Decisions

1. **The names stay.** The `bigmont` binary, the `BIGMONT_*` environment variables, the repository name and the package names
   `bigmont-cli` and `bigmont-wasm` are unchanged. A rename of the binary and the variables breaks every user's scripts and CI, and the
   repository name is not something a branch can change; the spec's question (section 15) is still open and is now cheap to answer
   later, because no path depends on it except `Cargo.toml` package names and the `BIGMONT_*` reads in `env`.
2. **The harness is a server, not a headless browser.** "Kernels generated at test time" is met by generating them when a page asks. A
   test that drives a browser needs a browser binary and a GPU in CI, which the project has not set up; the pages stay a manual,
   recorded step (`AGENTS.md`), and what is automated is everything up to the browser: names, generation, serving, path safety.
3. **`tests/support` and `tests/browser` stay workspace members with their package names**, so `-p megamath-support` and `-p bigmont-wasm`
   keep working in CI and in the docs.

## Not done

- **"The CLI holds no logic."** `shells/cli/src` still has `engine.rs` (a blocking wrapper over `policy::Hybrid`), `early_exit.rs`
  (`run_waves` over `Search`), `cache.rs`, `formats.rs`, `canary.rs`, `log.rs` and `env.rs`. Of these only the file formats, the
  cache file, the environment and the printing are shell work in the spec's sense; `early_exit.rs` and `canary.rs` carry policy that
  belongs in the library. Moving them changes the library's public API and the CLI's tests together, so it was left for a PR of its own.
- **`tests/cli`.** The CLI's integration tests stay in `shells/cli/tests` (they run the real binary through `CARGO_BIN_EXE_bigmont`,
  which only the package that owns the binary can use without extra tooling). They move with the logic above.
- **A browser run in CI**, and a browser run of anything but Chrome 156 on Windows 11 with one AMD GPU.
- **Renames** (decision 1).

## Verified

`cargo fmt`, clippy `-D warnings` with all features, `cargo doc` (no warnings), the wasm32 check (`-p megamath -p bigmont-wasm`), the Python tests of
`check_tested_on.py`, the full suite on the final tree (40 test binaries, 353 passed, 0 failed, 31 min 5 s, one AMD GPU; 8 of the passes are the
new harness tests), and `Cargo.lock` unchanged. In the built-in browser pane (Chrome 156, Windows 11, AMD RX 6700 XT) with kernels served by the
new `serve` binary: `rust.html` (`bits=255,1019,2029&tpi=8&gec=1`) PASS with 0 mismatches and 0 alarms; `fermat.html` PASS for
`fermat_b2029_tpi8`, `sym_fermat_b1019_tpi16`, `sympairs_fermat_b254_tpi4` and `fermat_b64_tpi32`, with the `limb32_native` control rejected as
expected; `index.html` PASS for `unrolled_tpi8_wg64` and `rolled_tpi8_wg64`. Not run: the other pages' full matrix, `rust.html` with the symmetric
squarings after the move (the Rust code is unchanged), other browsers and GPUs.
