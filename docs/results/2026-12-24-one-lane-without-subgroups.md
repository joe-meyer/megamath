# One lane per number on devices without subgroups, against the CPU backend

Date: 2026-12-24. The 13-bit unrolled generator at TPI 1 (`kernel/unrolled.rs`), on devices opened without
`Features::SUBGROUP`, against the CPU backend of the same machine.

Hardware: RTX 4070 Laptop (NVIDIA 620.73.04, Vulkan) and Radeon 780M (RADV, Mesa 26.2.4, Vulkan), with a Ryzen 7
7840HS (16 threads) as the CPU, on Linux. One hold of an otherwise idle machine.

Command, for each size and adapter:

```sh
MEGAMATH_ADAPTER=4070 cargo run --release -p megamath --example perf_guard -- --no-subgroups \
    --bits 2029 --gpu-count 16384 --cpu-count 1024 --repeats 1
```

(254 bits: 65,536 numbers on both, 3 repeats. 510: 32,768 and 16,384, 3 repeats. 1,022: 16,384 and 4,096, 2 repeats.)

Base-2 Fermat tests per second, best of the repeats, tuning not timed:

| bits | RTX 4070, one lane | CPU in that run | GPU / CPU | Radeon 780M, one lane | CPU in that run | GPU / CPU |
|---|---|---|---|---|---|---|
| 254 | 2,480,137 | 603,613 | 4.1 | 1,259,183 | 793,067 | 1.6 |
| 510 | 782,912 | 195,471 | 4.0 | 341,627 | 200,563 | 1.7 |
| 1,022 | 133,197 | 30,862 | 4.3 | 56,443 | 28,200 | 2.0 |
| 2,029 | 5,529 | 4,580 | 1.2 | 689 | 4,422 | 0.16 |

For scale, the same command without `--no-subgroups` gave 78,577 tests/s at 2,029 bits on the RTX 4070 (the 32-bit
symmetric squaring at TPI 4, which needs 64-bit integers too).

- One lane holds the whole number: `x`, `n` and the accumulator are three registers per limb, 471 at 2,029 bits, more
  than either GPU gives an invocation. The likely reason for the collapse between 1,022 and 2,029 bits is spilling to
  memory, as measured for the earlier one-thread kernels (`2026-11-24-limb-scheme-experiment.md`); spills were not
  counted here.
- So whether the GPU wins depends on the size and the device. `Backend::Auto` therefore keeps the CPU on a device
  without subgroups, and `--backend gpu` runs these kernels.

Limits: both GPUs do have subgroups. No device that really lacks them was timed (older and mobile GPUs, DX12 without
the DXC compiler, Microsoft's software adapter), and those may do better or worse against their own CPU.
