# Huge multiply: measured results (2026-12-05)

What was run, on what, and what it shows. Everything below was measured in this work, not estimated.

## Hardware and software

- GPU: AMD Radeon RX 6700 XT, driver 32.0.21045.16010 (as reported by Windows), Vulkan backend (`SHADER_INT64` available). Windows 11. wgpu pinned trunk `60cef2be`.
- CPU: AMD Ryzen 7 5800X, one thread (the CPU methods here are single-threaded).
- Second machine, for the NVIDIA runs and the CPU split run: NVIDIA GeForce RTX 4070 Laptop GPU, driver 615.71.09, Vulkan
  backend (`SHADER_INT64` available), Ubuntu 26.04; CPU AMD Ryzen 7 7840HS, one thread. The same wgpu pin. Its storage
  binding is 128 MiB too, so `max_product_limbs` is 2^25 there as well.
- Not run: any other GPU vendor (Intel, Apple), a software rasteriser, DX12 for the multiply itself (that
  backend of the same GPU has no `SHADER_INT64`; only the refusal path was run there), any browser (the huge multiply
  is native-only: it needs `SHADER_INT64`, which WebGPU does not offer).

## Correctness runs

- `cargo test -p megamath --lib arith::hugeint`: 13 passed. NTT, Karatsuba and the ladder against `num-bigint` at every size
  boundary (powers of two and their neighbours up to 2^10, 1 limb against many, unequal pairs, 5000-limb operands), with
  all-ones, lone-top-bit, alternating and random operands; `HugeInt` conversions, sign and two's complement.
- `cargo test -p megamath --test hugemul -- --test-threads=1`: 9 passed, 3 ignored (the manual runs below), on both GPUs. GPU against
  `num-bigint` at the same kinds of boundaries (convolution lengths around every power of two from 2^2 to 2^12), all-ones
  carry chains up to 100,000 limbs, 1e6 decimal digits (103,810 limbs) random and all-ones, GPU against the CPU transform
  at 65,536 limbs, the refusal of a product over the device's limit, the automatic CPU/GPU choice on both sides of every
  threshold, and the overloaded front door.
- Manual, `--ignored --release`: operands checked by residues modulo 2^64 - 1, 2^64 + 1, 2^61 - 1 and two other moduli
  (`num-bigint` is too slow at this size): random 1e8 decimal digits (10,381,026 limbs each) in 1.30 s; all-ones 1e8
  digits in 1.23 s (the longest carry chains); all-ones 2^24 limbs each in 1.33 s (the largest the binding admits; its
  coefficients reach 2^88 against a prime product of about 2^90.47). All passed. These times are wall time of
  `mul_limbs_async`: upload, three primes of transforms, reconstruction, carry resolve, readback.
- The same manual run on the RTX 4070 Laptop (Vulkan): random 1e8 digits in 0.54 s, all-ones 1e8 digits in 0.50 s, all-ones
  2^24 limbs each in 0.55 s. All passed.
- Manual, exact (no second implementation, no residues), on both GPUs, `the_largest_products_are_exact`: all-ones operands
  square to the closed form `(2^(32 n) - 1)^2 = 2^(64 n) - 2^(32 n + 1) + 1`, compared limb by limb, at n = 10,381,026
  (1e8 digits) and n = 2^24 (1.31 s and 1.33 s on the RX 6700 XT; 0.50 s and 0.55 s on the RTX 4070). And random
  operands satisfy `(a + b)^2 = a^2 + 2ab + b^2` limb for limb (four GPU multiplies each), at n = 10,381,026 and
  n = 2^24 - 2 (about 1.6e8 digits): 5.1 s and 4.2 s on the RX 6700 XT, 2.1 s and 2.2 s on the RTX 4070.
- Manual, CPU past one transform, `a_product_beyond_one_cpu_transform_is_split_and_checked` (RTX 4070 machine's CPU, one
  thread): operands of 2^25 + 1 limbs (about 3.2e8 digits each), one point over the largest transform, so `mul_limbs`
  splits the longer operand. All-ones: exact closed form, 107 s. Random: residues modulo the five moduli all agree, 124 s.
  The GPU was not run at this size (the product is over its limit); no CPU-against-GPU factor is claimed from it.
- A residue check is strong evidence, not a proof: a wrong product would have to agree with the right one modulo all five.

## Crossovers (`cargo run --release -p megamath --example hugemul_probe`, best of several runs)

Operands of the same length, in limbs. Times in ms.

| limbs each | schoolbook | Karatsuba (cut-off 64) | CPU transform | GPU transform |
|---|---|---|---|---|
| 128 | 0.011 | 0.008 | 0.023 | 2.15 |
| 1,024 | 0.657 | 0.266 | 0.679 | 2.37 |
| 4,096 | 11.24 | 2.39 | 3.21 | 2.57 |
| 8,192 | 44.5 | 7.20 | 6.92 | 2.82 |
| 65,536 | - | 203 | 67.8 | 2.59 |
| 1,048,576 | - | 17,185 | 1,352 | 26.4 |
| 4,194,304 | - | - | 6,156 | 178 |
| 10,381,026 (1e8 digits) | - | - | - | 1,280 |

- Karatsuba cut-off 64 beat 32 (by about 25%) and 128 at every size from 128 limbs up.
- The CPU transform first beats Karatsuba at 8,192 limbs; the GPU first beats the best CPU method at 8,192 limbs. The GPU has
  about 2 ms of fixed cost per call (buffers, bind groups, waits, readback), so below that size the CPU is faster.
- These first became `Thresholds::default()` (`karatsuba` 64, `ntt` 8,192, `gpu` 8,192). **Superseded on 2026-12-06:** see "CPU middle band and the ladder's thresholds" below, where `num-bigint` beats the Karatsuba and transform columns above at every size up to about 2^18 limbs.
- The CPU numbers above 2^20 limbs for Karatsuba and the CPU transform above 2^22 were not measured (they take too long).
  No CPU time at 1e8 digits was measured, so no GPU-over-CPU factor is claimed there.

## Design notes that came out of the work

- A radix-2 transform in global memory (`n/2` butterflies per dispatch, no transpose, no bit reversal) is enough: the
  1e8-digit multiply takes about 1.3 s. A radix-4 or shared-memory variant would be faster; it was not tried.
- Workgroup shared memory is 16 KiB on the adapters measured, so a 2^25-point transform cannot be done in a few
  shared-memory passes; this is why the four-step decomposition of the design spec was not used.
- Limit: a product of `la + lb` limbs needs a buffer of that many words, and one storage binding is 128 MiB (2^25 words) on
  every adapter measured, so `la + lb <= 2^25`. The design spec's 2^25-limb operands would need a 2^26-point transform and
  sliced bindings; not built.
- Not built from the spec: a device Karatsuba, device-resident handles for chains of multiplies, `tune`-managed crossovers
  (the probe example records them instead), a `validate` self-test for the huge path, and fault-injection tests of the new
  runner.

## CPU middle band and the ladder's thresholds (2026-12-06)

`cargo run --release -p megamath --example hugemul_probe -- middle` and `-- crossover`. One thread. Operands of equal
length, in `u32` limbs, times in ms (best of several runs) unless marked. Every column was checked against `num-bigint`
before it was timed. "`num-bigint`" includes the conversion to and from `u32` limbs (under 2% of the multiply at 256
limbs and above). The u64 column is a throwaway portable `u128` Karatsuba in the example (no ADX assembly, best cut-off
of 16, 32 and 64 u64 limbs), kept only to ask whether a 64-bit-limb base case in this crate would help.

Machines: AMD Ryzen 7 5800X (Windows 11), and Intel Xeon E5-2690 v2 (Ivy Bridge-EP, 3.0 GHz) in a container on a host that
was running other guests (load average about 5), so its absolute times are noisy. GPU: AMD Radeon RX 6700 XT, Vulkan,
same driver and wgpu pin as above.

| limbs each | CPU | Karatsuba/64 (old ladder) | CPU transform | `num-bigint` | u64 Karatsuba prototype |
|---|---|---|---|---|---|
| 256 | 5800X | 0.026 | 0.113 | 0.009 | 0.011 |
| 256 | Xeon | 0.138 | 0.659 | 0.046 | 0.049 |
| 1,024 | 5800X | 0.252 | 0.700 | 0.070 | 0.110 |
| 1,024 | Xeon | 0.440 | 1.087 | 0.132 | 0.173 |
| 8,192 | 5800X | 7.19 | 7.07 | 1.57 | 3.09 |
| 8,192 | Xeon | 13.1 | 11.5 | 3.15 | 5.2 |

- `num-bigint` was about 3 to 4.6 times faster than the old Karatsuba from 256 to 8,192 limbs on both CPUs (and 2.4 times
  at 64 limbs on the 5800X), and faster than the u64 prototype by 1.1 to 1.2 times at 256 limbs, growing to 1.6 to 2.0 times at 1,024 to 8,192. A u64 base case in this crate was
  therefore not built; on a 64-bit target the CPU middle band calls `num-bigint`. Not checked: which algorithm `num-bigint`
  uses at each size (its source was not read), and the effect of ADX assembly on the prototype.

`num-bigint` against the CPU transform (ms):

| limbs each | 5800X transform | 5800X `num-bigint` | Xeon transform | Xeon `num-bigint` |
|---|---|---|---|---|
| 65,536 | 67.7 | 36.2 | 116 | 75.5 |
| 131,072 | 144 | 97.1 | 240 | 203 |
| 262,144 | 302 | 274 | 524 | 568 |
| 524,288 | 646 | 809 | 1,126 | 1,596 |
| 1,048,576 | 1,613 | 2,360 | 2,563 | 4,894 |
| 2,097,152 | 3,199 | 6,360 | 5,203 | 11,937 |

The transform first wins between 131,072 and 524,288 limbs on both CPUs (within 10% either way at 262,144).

Small sizes (ns per multiply, 5800X; schoolbook, `num-bigint`, Karatsuba/64): 8 limbs 69, 171, 103; 16 limbs 176, 226,
212; 24 limbs 359, 299, 393; 32 limbs 612, 403, 646; 64 limbs 2,572, 1,034, 2,457; 96 limbs 5,798, 1,809, 5,084.
Schoolbook wins up to 16 limbs, `num-bigint` from 24, and Karatsuba was never clearly faster than schoolbook.

GPU against `num-bigint` (RX 6700 XT, 5800X; a 1.5 s warm-up first made no difference), ms:

| limbs each | `num-bigint` | GPU |
|---|---|---|
| 8,192 | 1.56 | 2.92 |
| 12,000 | 2.75 | 3.03 |
| 14,000 | 3.38 | 3.08 |
| 16,384 | 4.28 | 2.96 |
| 20,000 | 6.19 | 1.95 |
| 32,768 | 12.6 | 1.98 |
| 65,536 | 36.0 | 2.51 |

The GPU's time is about 2 to 3 ms whatever the size here, and not monotone (about 3.0 ms for 8,193 to 16,384 limbs, about
2.0 ms for 16,385 to 32,768, about 2.5 ms above): why was not investigated. The crossover with `num-bigint` is at about
13,000 limbs. Measured on one GPU only.

These became `Thresholds::default()` on 64-bit targets: `bigint` 20, `ntt` 262,144, `gpu` 12,288; `karatsuba` stays 64
but is above `bigint`, so Karatsuba is not reached unless a caller sets `bigint` higher.

### Unequal operands (2026-12-06)

`mul_limbs` picks its rung by the shorter operand only. `-- unbalanced` (Ryzen 7 5800X, one thread, 64-bit target):
`num-bigint` (with conversion) against one transform over the sum of the lengths, ms, checked equal first.

| short x long (limbs) | `num-bigint` | one transform | faster |
|---|---|---|---|
| 4,096 x 16,384 | 2.44 | 15.2 | `num-bigint` 6.2 times |
| 4,096 x 262,144 | 41.7 | 301 | `num-bigint` 7.2 times |
| 32,768 x 131,072 | 60.0 | 148 | `num-bigint` 2.5 times |
| 32,768 x 2,097,152 | 942 | 2,840 | `num-bigint` 3.0 times |
| 131,072 x 524,288 | 443 | 667 | `num-bigint` 1.5 times |
| 131,072 x 2,097,152 | 1,784 | 2,885 | `num-bigint` 1.6 times |
| 262,144 x 2,097,152 | 2,536 | 3,004 | `num-bigint` 1.2 times |

Below the `ntt` threshold an unequal pair therefore goes to `num-bigint`, and that is faster than the old routing (one
transform over the whole product) in every case measured. Not measured: shorter operands above 262,144 limbs against a long
one (the transform is used there, as before, and cutting the long operand into pieces as long as the short one was not
tried), and unequal operands on a 32-bit-pointer target.

### wasm32 (2026-12-06)

The same limb code (`limbs.rs`, `karatsuba.rs`, `ntt.rs` and the ladder in `hugeint/mod.rs`, included by path into a
throwaway crate outside the repository, with `num-bigint` 0.5) compiled for `wasm32-unknown-unknown` at opt-level 3 and
run under Node 24.13.0 (V8) on the Ryzen 7 5800X, one thread, best of batches for 300 ms; every method and ladder was
checked against `num-bigint` at sizes from 1 to 9,000 limbs first. Times in ms. Only this engine was measured: not
Firefox's or Safari's WebAssembly engines, and not an actual browser page.

| limbs each | Karatsuba/64 | `num-bigint` | CPU transform | old ladder | 64-bit defaults | new wasm32 defaults |
|---|---|---|---|---|---|---|
| 256 | 0.027 | 0.027 | 0.069 | 0.028 | 0.027 | 0.028 |
| 1,024 | 0.266 | 0.234 | 0.307 | 0.263 | 0.232 | 0.263 |
| 2,048 | 0.802 | 0.677 | 0.652 | 0.802 | 0.681 | 0.655 |
| 4,096 | 2.414 | 2.093 | 1.389 | 2.424 | 2.089 | 1.397 |
| 8,192 | 7.344 | 5.483 | 2.972 | 2.961 | 5.522 | 2.968 |
| 65,536 | 201 | 126 | 29.8 | 29.6 | 124 | 29.8 |
| 262,144 | - | 914 | 141 | 138 | 140 | 140 |

- With 32-bit digits `num-bigint` is only 1.0 to 1.4 times faster than Karatsuba, and the transform (all `u64`
  arithmetic) beats both from about 2,048 limbs. The 64-bit defaults would therefore have made wasm32 slower than the old
  ladder: 1.9 times at 8,192 limbs and 4.2 times at 65,536.
- On targets with pointers narrower than 64 bits `Thresholds::default()` is `karatsuba` 64, `bigint` never, `ntt` 2,048:
  the same as the old ladder from 8,192 limbs up, and up to 1.7 times faster at 2,048 to 4,096 limbs (1.40 ms against
  2.42 ms at 4,096).
- The wasm32 transform (2.97 ms at 8,192 limbs) is 2.4 times faster than the native one on the same CPU (7.19 ms, in the
  table above; the same code built natively for x86-64 gives the same 7.2 ms), and not the other way round as expected.
  Why was not found: turning off LLVM's loop and SLP vectorizers changed nothing (7.20 ms), while `-C target-cpu=native`
  (AVX2) made the native transform 1.7 times faster (4.20 ms at 8,192 limbs, 41 ms at 65,536, 199 ms at 262,144 against
  `num-bigint`'s 274 ms), which would put the native crossover with `num-bigint` between 2^16 and 2^17 limbs instead of near 2^18. The
  default build targets baseline x86-64 (SSE2); a transform that picks AVX2 at run time was not tried.
