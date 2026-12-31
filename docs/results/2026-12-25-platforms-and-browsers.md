# Platforms and browsers (2026-12-25)

What was run for issue #7, and what still has not been. Correctness only: other jobs shared the machine, so the times
below show orders of magnitude at most.

Laptop: RTX 4070 Laptop (NVIDIA 620.73.04), Radeon 780M (RADV, Mesa 26.2.4), llvmpipe (Mesa 26.2.4, LLVM 22.1.2), Ubuntu
26.04.1, kernel 7.0.0. Browser runs used the pages of this change with the library of commit `6d7c1b1`, unless a row
says otherwise.

## Browsers

Every page compares its results with a BigInt oracle. "Fermat matrix" is `fermat.html?count=0` over 64, 254, 1,019 and
2,029 bits, TPI 4, 8, 16 and 32, workgroup 64, for the fused, `sym_` and `sympairs_` kernels: 48 kernels.

| page | Chrome 159, RTX 4070 Laptop and Radeon 780M | Chrome 159, SwiftShader (CPU) | Firefox 162, Linux |
|---|---|---|---|
| `rust.html`, TPI 8: fused, `gec=1`, `symmetric`, `symmetric-pairs` | pass | refused: subgroup size 4 | not possible: no subgroups |
| `rust.html`, TPI 4 | pass | pass, also with `gec=1` | not possible: no subgroups |
| Fermat matrix | 48 pass | 12 pass (TPI 4), 36 skipped | skipped: no subgroups |
| native 32-bit kernels (must be rejected) | both rejected | both rejected | not run |
| `index.html` | 5 kernels pass | TPI 4 passes (`count=512`) | skipped: no subgroups |
| `limb_ops.html` | pass | pass | pass |
| `engines.html` | pass | multiplies pass, then the device is lost | pass, one size not run |
| `engines.html?big=1` | pass | device lost | not run |

The builds were Chrome 159.0.8154.58 and Firefox 162.0, both headless. The two GPUs gave the same
results: every page passed on each.

### Firefox

- WebGPU works on Linux with the preferences `dom.webgpu.enabled` and `gfx.webgpu.ignore-blocklist` set to true. With
  neither set there is no `navigator.gpu`; each one alone was not tried. It does not offer the `subgroups` feature, and its compiler refuses
  `enable subgroups;` as not yet implemented. The Fermat kernels on `main` therefore cannot run in it.
- The kernel without subgroups from pull request #116 (commit `73b23a5`, TPI 1) does run. `fermat.html` passed at 64, 254,
  1,019 and 2,029 bits, and `rust.html?tpi=1` at 48, 255, 1,019 and 2,029 bits and, with `gec=1`, at 255 and 1,019 bits.
- It is very slow. 24 candidates took 25.7 s at 255 bits, 102.6 s at 1,019 bits and 204.4 s at
  2,029 bits: 101 ms for each of the `bits - 1` ladder iterations. Waiting for an empty
  submission (`onSubmittedWorkDone`) took 99 to 101 ms in 19 of 20 tries, and `mapAsync` on an idle buffer 99 to 102 ms in 20
  of 20. In Chrome on the Radeon 780M the same waits took 0.5 to 3.1 ms and at most 0.2 ms. The runner lengthens its
  dispatches only while they take less than 0.1 s, so in Firefox it most likely stays at one iteration each.
- Its BigInt holds at most 2^20 bits, so the oracle cannot check the 70,000 x 65,536 limb product. `engines.html` now skips
  that size and says so; before, it stopped there. The Mersenne tests up to M9691 passed.
- Firefox hides the adapter's name, so which of the laptop's GPUs it used is not known.

### Chrome's software adapter

Started with `--enable-unsafe-swiftshader --use-webgpu-adapter=swiftshader`. Subgroups are 4 wide, so only TPI 4 fits. The
Mersenne engine lost the device ("A valid external Instance reference no longer exists") at its first exponent, M89, in all
3 runs of `engines.html`; `?big=1` lost it as well. The cause was not looked into.

### Page defects found and fixed

- `fermat.html` and `index.html` ran kernels whose TPI does not fit the adapter's subgroups and reported wrong verdicts (on
  SwiftShader, every TPI above 4). The Rust engine refuses these shapes. The pages now apply the same rule and print `SKIP`.
- `engines.html` stopped at the first product larger than the browser's BigInt.

## Native

Full workspace suite, `cargo test --workspace --no-fail-fast -- --test-threads=1`, on the day's open pull requests:

| GPU | driver, backend | code | result |
|---|---|---|---|
| RTX 4070 Laptop | 620.73.04, Vulkan | #109 | 516 passed, 0 failed, 8 ignored |
| Radeon 780M | RADV, Mesa 26.2.4, Vulkan | #117 | 523 passed, 0 failed, 8 ignored |
| llvmpipe | Mesa 26.2.4, Vulkan | #117 | 523 passed, 0 failed, 8 ignored; 110 checks skipped |
| Quadro P4000 | 580.178.04, Vulkan | #108, `2c3ffdf` | 497 passed, 0 failed; one crash at exit, see below |

The 22 tests in the command line's `engine.rs` and `devloss.rs` ignore `MEGAMATH_ADAPTER` (fixed in #115) and used the
default GPU in these runs. On the 780M and llvmpipe they were run again with only that driver visible, and all passed.

On an RX 6700 XT (AMD driver 32.0.21045.16010, Windows 11) single test files ran, not the full suite. Under Vulkan and
under DX12 with `dxcompiler`, all passed: `hybrid` (#109), `hugemul` (#110), `limb32_wrap` (#111, the 32-bit kernels, so
`SHADER_INT64` under DX12 too), `mersenne_checkpoint` (#112), `fermat` (#115), `one_lane` (#116) and `runner` (#117).

On the P4000 the `validate` test process died with SIGSEGV after its three tests had passed. 162 further runs of that
binary ended normally. There is no backtrace, and the cause is unknown.

What the CI runners cover, from the logs of one run (#110, commit `b3aee93`):

| runner | adapter | result |
|---|---|---|
| macOS 26, arm64 | Apple Paravirtual device, Metal, subgroups 4 to 64 | 493 passed; 278 checks skipped |
| Windows Server 2025 | Microsoft Basic Render Driver (WARP), DX12, no subgroups | 494 passed; 484 checks skipped |
| Windows Server 2025 | llvmpipe (LLVM 23.1.4), Vulkan, subgroup size 8 | 494 passed; 106 checks skipped |
| Ubuntu 26.04 | llvmpipe (LLVM 22.1.2), Vulkan, subgroup size 8 | 494 passed; 106 checks skipped |

In the Windows llvmpipe row those 22 tests may have used another adapter. A skipped check counts as passed in CI. WARP offers no subgroups, so the DX12 runner tests almost nothing on the GPU. The
Metal device is virtual, and subgroups that can be 4 wide rule out every TPI above 4.

## Not covered

- Intel GPUs, Apple hardware, the full suite on a discrete GPU under Windows, and `SHADER_INT64` on Metal.
- Safari, Firefox and Chrome on Windows and macOS, and any phone or tablet.
- A browser's watchdog on long dispatches, and memory limits at large batches.
- How a web front end would verify results from untrusted volunteers.

On such a machine, please run these and report the adapter, driver, OS and output:

    cargo run --release -p megamath --example adapter_report
    cargo test --release --workspace --no-fail-fast -- --test-threads=1
    cargo run --release -p megamath-cli --bin megamath -- tune --bits 2029

For a browser, build the pages as `tests/browser/README.md` says, then open `rust.html?bits=255,1019,2029&tpi=8` (`tpi=4` if
that is refused), `limb_ops.html` and `engines.html`.
