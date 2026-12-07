# Mersenne engine measurements

## Hardware and software

- GPU: NVIDIA GeForce RTX 4070 Laptop GPU, driver 615.71.09, Vulkan backend
- CPU: AMD Ryzen 7 7840HS
- OS: Ubuntu 26.04
- GMP 6.3.0 (the distribution's `libgmp.so.10`), for the GMP rows of section 2
- wgpu: git rev `60cef2be828e03ba54e2e1598001b4625c0c2163` (crate version 30.0.0)
- Only this one GPU was run. AMD, Intel and Apple GPUs were not run, so none of the numbers below say anything about them.

## 1. Modular multiply throughput

Probe: `megamath/examples/field_probe.rs`. Each invocation runs a dependent chain of `k` multiplies
(`k` = 64 and 1088; 1,048,576 invocations); the rate is `invocations * (1088 - 64) / (t2 - t1)`,
best of 5 per chain length. The chain feeds its own result back in and the result is written to a
buffer, so it cannot be folded away. `t2 - t1` was clearly positive for every row and the rates are
plausible for this card, so `k2` was not raised. Printed output, verbatim:

```
adapter: NVIDIA GeForce RTX 4070 Laptop GPU [Vulkan, DiscreteGpu] subgroup 32..32
Montgomery 31-bit (today's multiply)         433695 M multiplies/s
GF(M31)                                      415327 M multiplies/s
GF(M61)                                      123729 M multiplies/s
GF(M31^2) complex multiply                   164671 M multiplies/s
GF(M61^2) complex multiply                    46263 M multiplies/s
```

Against the Montgomery row (one run; ratios are of the printed rates):

- GF(M31): 0.96x, about the same speed as the Montgomery multiply (4% slower).
- GF(M61): 0.29x, about 3.5x slower per multiply, but each multiply is a 61-bit field element rather than 31-bit.
- GF(M31^2) complex multiply: 0.38x, about 2.6x slower per complex multiply (one complex multiply is several base-field multiplies).
- GF(M61^2) complex multiply: 0.107x, about 9.4x slower per complex multiply.

## 2. PRP tests

Base-3 probable-prime tests of Mersenne numbers `2^p - 1`, all on the RTX 4070 Laptop GPU and the Ryzen 7 7840HS
listed above, with the `mersenne_prp` example (`--engine`, `--gpu`, `--cpu`) run from a release build. Every run
printed "probably prime" and the engine's `3^(2^p) mod N` came out as 9 (the other paths' `3^(N-1) mod N` as 1).
The engine does `p` squarings, the other paths `p - 1` squarings with a multiply by 3 each; "ms per squaring" is the
wall time over that count. "GPU multiply" is the old path (`--gpu`: the any-size `HugeMul` multiply with the
reduction folded on the host), forced on whatever the size.

| Number | Digits | Path | Wall time | ms per squaring |
|---|---|---|---|---|
| M110503 | 33,265 | GMP fold loop | 14.8 s | 0.134 |
| M110503 | 33,265 | GMP `mpz_powm` | 44.2 s | 0.400 |
| M110503 | 33,265 | CPU ladder (`--cpu`) | 45.4 s | 0.411 |
| M216091 | 65,050 | Mersenne engine (GPU) | 30.3 s | 0.140 |
| M216091 | 65,050 | GPU multiply (old path) | 161.5 s | 0.748 |
| M216091 | 65,050 | CPU ladder (`--cpu`) | 239.8 s | 1.110 |
| M216091 | 65,050 | GMP fold loop | 62.9 s | 0.291 |
| M216091 | 65,050 | GMP `mpz_powm` | 206.5 s | 0.955 |
| M756839 | 227,832 | Mersenne engine (GPU) | 174.8 s | 0.231 |
| M756839 | 227,832 | GPU multiply (old path) | 678.3 s | 0.896 |
| M756839 | 227,832 | GMP fold loop | 854.7 s | 1.129 |
| M756839 | 227,832 | GMP `mpz_powm` | 3170.5 s | 4.189 |

Rows not listed were not run: on M110503 only the three CPU paths ran (neither the engine nor the GPU multiply), and on
M756839 the CPU ladder did not run (the two GMP programs, the engine and the GPU multiply did).

The GMP and CPU-ladder rows are runs made earlier on 2026-12-06 on the same laptop, not re-run for this table: GMP 6.3.0
(the distribution's `libgmp.so.10`), `tools/cpu-baseline/gmp_mersenne.c` (`fold`: the same fold-by-`2^p = 1` algorithm as the
example; `powm`: `mpz_powm(3, N - 1, N)`, which does not use the form of `N`), and the example's `--cpu`
ladder. Three single-threaded programs ran at the same time on separate cores (the GMP fold loop, `mpz_powm` and the
megamath CPU ladder), so those rows may be slightly slower than an idle machine would give. The GPU rows ran
one at a time with nothing else on the GPU. The GPU rows are one run each.

Known answers through the example, engine on the same GPU: M9689 and M44497 probably prime (low 64 bits 9),
2^9691 - 1 composite; the old path on 2^9691 - 1 composite with low 64 bits `123c868e3be34089`, as the CPU path and GMP
printed.

The old-path rows were measured before `HugeMul` kept its buffers and bind groups between products of one size
(2026-12-07). With that change, M21701 on the old path takes 11.5 s instead of 14.7 s (0.530 against 0.678 ms per
squaring, one run each, same laptop), and the process exits when it prints the result: before, the NVIDIA driver spun
for 73.9 s at exit after that run (the times in the table exclude it; they are the example's own timer). M216091 and
M756839 were not re-run on the old path, so their rows are the slower code; the comparisons below use them as measured.

Against the old GPU-multiply path the engine is 5.3x faster on M216091 (30.3 s against 161.5 s) and 3.9x faster on M756839
(174.8 s against 678.3 s). Against GMP's fold loop, which is the better of the two GMP programs, it is 2.1x faster on
M216091 and 4.9x faster on M756839 (a single GMP thread on one core, so this compares one GPU with one CPU core, not
with a multi-core CPU), and it is 6.8x and 18.1x faster than `mpz_powm` and 7.9x faster than the megamath CPU ladder
on M216091. The old path is slower than GMP's fold loop on M216091 (161.5 s against 62.9 s) and faster on M756839
(678.3 s against 854.7 s). This is v1 and it is unfused: a squaring is `4 log2 n + 5` dispatches (each one a pass over
the whole array in global memory), which is what phase B attacks (fused tail kernels, higher radix, real-input packing).
No other GPU was run for this comparison: AMD, Intel and Apple GPUs are untested.
