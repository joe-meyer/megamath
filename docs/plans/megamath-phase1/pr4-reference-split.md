# PR 4: Reference split (record of what was done)

Unlike `pr1` to `pr3`, this is not a plan to follow: it records the work as implemented (commits `cb41ffe` and `95d6463` on
`refactor/megamath-phase1`), so the next PRs and a reviewer can see what moved where and why. The roadmap's first PR 4 sketch had
a flaw the review found (a dependency cycle through `bigmont-cpu`); this is the corrected design.

**Spec:** `docs/library-structure.md` sections 4 (where today's crates go) and 9, step 4 of section 14. Roadmap and decisions:
`README.md` in this folder (decisions 4, 5, 11 and 12 concern this PR).

## The problem the first sketch had

`bigmont-oracle` mixed three things: helpers the production code needs (limb packing, the Montgomery factors, the Gerbicz block
constants), ground truth for tests (random generators, reference chains, the Gerbicz model), and a few functions the tuner uses at
run time. The first sketch moved the production helpers into `megamath` and deleted the oracle. But `bigmont-cpu` needs the
Gerbicz constants, and PR 3 had made `megamath` depend on `bigmont-cpu` (for `From<Checked> for Verdict` and the self-test's
reference). `bigmont-cpu -> megamath -> bigmont-cpu` is a cycle, which cargo rejects.

## The design

| Item | Where it ended up |
|---|---|
| `LIMB_BITS`, `LIMB_MASK`, `LIMBS`, `R_BITS`, `limbs_for_bits`, `pack_limbs[_n]`, `unpack_limbs`, `pack_u32_limbs`, `unpack_u32_limbs`, `neg_inv_limb`, `neg_inv_u32`, `GEC_BLOCK`, `gec_blocks`, `gec_window_sum_words` | `megamath::arith::montgomery` (public) |
| `XorShift64`, `random_bits`, `random_odd_modulus`, `random_below`, `inv_mod_pow2`, `mont_square_chain_bits`, plus a new `fermat_base2` through `num-bigint`'s `modpow` | `megamath::reference` (`pub(crate)`, runtime only: the tuner, `Batch::random_values`, `LimbScheme::chain`, the self-test) |
| the same generators and chains, `mont_mul_bits`, `random_prp`, `fermat_base2`, `gec_window_sum`, `gerbicz_model`, `GecModel` | the new unpublished crate `crates/megamath-support`, a dev-dependency of `megamath`, `bigmont-cpu` and `bigmont-cli` |
| `From<bigmont_cpu::Checked> for Verdict` | `bigmont-cpu` (orphan rule allows it: `Checked` is local to that crate) |
| `bigmont-oracle` | deleted |

Dependency directions after the PR:
- `megamath` depends on no other `bigmont-*` crate (`cargo tree -p megamath --edges normal` shows only itself);
- `bigmont-cpu` depends on `megamath` (for `arith::montgomery` and `primality::Verdict`). This is transitional: PR 5a folds
  `bigmont-cpu` into `megamath`;
- `megamath-support` depends only on `num-bigint` and `num-traits`, so making it a dev-dependency of the crates under test cannot
  form a cycle.

Why the reference code is duplicated (`megamath::reference` and `megamath-support`): the support crate cannot depend on
`megamath` without a cycle, and a shared copy would let one bug hide in both the library's self-test and the test suites.
`crates/megamath/tests/reference_matches_support.rs` pins them together: the known answers draw from the same random stream,
`Batch::random_values` follows the same generators, `LimbScheme::chain` equals the ground-truth chain, and the self-test's
verdicts equal the ground truth's.

## What changed, by commit

`cb41ffe` (library side):
- new `crates/megamath/src/arith/{mod,montgomery}.rs` and `crates/megamath/src/reference.rs`, generated from the oracle's source
  by line markers (no retyping), then wired in: `gpu.rs`, `kernel.rs`, `runner.rs`, `scheme.rs`, `tune.rs`, `validate.rs`;
- `validate.rs` finds its probable primes and its verdicts with `modpow`; the known answers are otherwise the same 14 random
  numbers, 3 probable primes and the all-ones number from the same seeds;
- `bigmont-cpu`: `Cargo.toml` depends on `megamath`; `src/lib.rs` imports the Gerbicz constants from it and gains
  `impl From<Checked> for megamath::primality::Verdict`; new `tests/verdict.rs` for the conversion;
- `megamath/tests/primality.rs` loses the `Checked` test (it moved to `bigmont-cpu/tests/verdict.rs`);
- new `megamath/tests/montgomery.rs`: the oracle's tests of the production helpers.

`95d6463` (test side):
- new `crates/megamath-support` (`src/lib.rs` from the oracle, `tests/support.rs` from the oracle's ground-truth tests);
- `bigmont-oracle` deleted (`git rm -r`); every `bigmont_oracle` import in tests, examples and the engine's unit tests is now
  `megamath_support`, with explicit `use megamath::arith::montgomery::{...}` lines where a test used a production helper through the
  old glob import (`chain.rs`, `scheme.rs`, `sizes.rs`, `gec.rs`, `cpu.rs`, `spike.rs`, the CLI's `tune.rs`);
- new `megamath/tests/reference_matches_support.rs`;
- `.github/workflows/ci.yml` (wasm-check no longer lists the oracle), `.github/scripts/check_tested_on.py` (the browser patterns
  no longer name it), `AGENTS.md`, `README.md`, two comments in `web/*.html`, `CHANGELOG.md`.

## Method that worked (for the same kind of move later)

1. Generate the new module from the old source by markers, never by retyping; the oracle files had CRLF line endings in the
   working tree, so normalise `\r\n` first.
2. Switch the library's own imports first, build the library alone, then the tests; the compiler lists every test that used a
   moved name through a glob import, and each gets an explicit import.
3. Keep the old crate alive until the library no longer needs it, delete it in the next commit, so each commit builds.

## Verified

- `cargo fmt --check`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`, `cargo doc` (no warnings),
  `cargo check -p bigmont-cpu -p megamath -p bigmont-wasm --target wasm32-unknown-unknown --locked`, the Python checker tests (36).
- the full suite on `95d6463`: see the report for the counts (run on one AMD GPU only).
- measured: building the known answers at 2,037 bits (the 2,029-bit tuning class) takes 0.53 s with `modpow` against 0.15 s with
  the old CPU Montgomery search, release build, AMD Ryzen 7 5800X. The README's earlier estimate of "about 340 modpows" matches:
  the search is dominated by the Fermat tests on sieved candidates.

## Not done

- The browser run (`rust.html`): `megamath` changed, so a PR needs one; none was run.
- `bigmont-cpu` still exists as a separate crate (PR 5a).
- `megamath-support` is still under `crates/`; it moves to `tests/support` in PR 9.
