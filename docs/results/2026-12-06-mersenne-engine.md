# Mersenne engine measurements

## Hardware and software

- GPU: NVIDIA GeForce RTX 4070 Laptop GPU, driver 615.71.09, Vulkan backend
- CPU: AMD Ryzen 7 7840HS
- OS: Ubuntu 26.04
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
