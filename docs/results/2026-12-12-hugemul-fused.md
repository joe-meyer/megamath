# Huge multiply: fewer, fused dispatches (2026-12-12)

The GPU huge multiply (`executor::gpu::hugemul`) ran one dispatch per transform stage, per prime: `9 log2 n + 19`
dispatches and four waits a product (172 dispatches at `n = 2^17` points). This work brings that to 6 to 10
dispatches and one wait, in three steps, the same three that cut the Mersenne engine's squaring (see
`2026-12-12-mersenne-fields-one-dispatch.md`, `2026-12-12-mersenne-fused-tail.md` and
`2026-12-12-mersenne-fused-head.md`):

1. **Every prime in one dispatch**. One dispatch loads both operands modulo all three primes; each
   forward stage covers all six transforms (two operands, three primes), the pointwise product and each inverse
   stage the three primes. To stay within the default 8 storage bindings a stage, each prime's twiddles are two
   small tables (`w^k` and `w^(kT)`, `T` about `sqrt(n / 2)`), built on the host once per plan; a twiddle is
   their Montgomery product, the same canonical value as a full table's (unit test). The per-product twiddle
   builds are gone. `2 log2 n + 6` dispatches.
2. **Fused tail**. One dispatch per block of `2^11` points and prime runs the last 11 forward stages
   of both operands, the pointwise product and the first 11 inverse stages in a 16 KiB tile (one block of each
   operand). `2 log2 n - 16` dispatches, at least 6.
3. **Head passes**. The forward stages above the tail run in passes of up to 7 stages over tiles of
   `2^m` strided rows of `2^(12 - m)` consecutive points (rows of at least 32 words, whole 128-byte lines), all six
   transforms per dispatch; the inverse passes run in reverse on the three primes. 6 dispatches up to `n = 2^11`,
   8 up to `2^18`, 10 up to `2^25`.

A fourth step drops WGSL's workgroup-memory zero-fill from the tile stages (see the end); on the RX 6700 XT that
fill had cost a third of the GPU work at large sizes.

Device memory grows from about `7 n` to about `8 n` words (each operand keeps its own residues per prime, the
full twiddle tables are gone): about 1.07 GB at the largest transform, `n = 2^25`.

## Hardware and software

- NVIDIA GeForce RTX 4070 Laptop GPU (8 GB), driver 615.71.09, Vulkan backend, Ubuntu 26.04.1.
- AMD Radeon RX 6700 XT (12 GB), driver 32.0.21045.16010 (as reported by Windows), Vulkan backend, Windows 11
  (build 26200). Its DX12 backend has no `SHADER_INT64`, so the huge multiply does not run there.
- wgpu pinned trunk `866211c` on both.
- Not run: Intel, Apple, software rasterisers, any browser (the huge multiply needs `SHADER_INT64`, so it is
  native-only and never reaches a browser).

## Correctness

Each step was built and tested in its own tree and target directory, release mode, on both GPUs:

- `cargo test --release -p megamath --test hugemul -- --test-threads=1` at each of the three steps: 10 passed, 3
  ignored, each time, on each GPU. These compare the GPU with `num-bigint` at convolution lengths around every
  power of two from 2^2 to 2^12 (so every tail size and the first head pass), all-ones carry chains up to
  100,000 limbs, 1e6 decimal digits random and all-ones, and the GPU with the CPU transform at 65,536 limbs.
- `cargo test --release -p megamath --test hugemul -- --ignored --test-threads=1 --skip
  a_product_beyond_one_cpu_transform` at step 3: 2 passed on each GPU. These are the largest products the device
  admits: 1e8 decimal digits and 2^24 limbs each (`n = 2^25`, two head passes of 7 stages), all-ones against the
  exact closed form and random operands against residues. The skipped test is CPU-only (a product past one CPU
  transform) and runs no GPU code.
- `cargo test --workspace --no-fail-fast -- --test-threads=1` at step 3 on the RTX 4070: every test binary
  passed. Not run on the RX 6700 XT (the machine is kept free of long runs).
- `cargo test -p megamath --lib kernel::multiply`: the stages validate under naga, the two-level twiddles equal
  the full tables for every `log2 n` from 1 to 13 and all three primes, the head passes cover every stage above
  the tail for `log2 n` up to 26, and every stage fits the default binding and workgroup-memory limits.

## Speed

`cargo run --release -p megamath --example hugemul_probe -- split` (new in this work), two rounds per GPU, the
four builds alternating within each round. Operands of `2^k` limbs each. `wall` is `mul_limbs_async` (upload,
the GPU work, the waits, readback); `chain` is the product's dispatches replayed back to back, with a wait only
every 4,096 dispatches; `idle` is the same dispatches with every workgroup returning as soon as it starts (each
parameter block's count zeroed): the launch cost, plus whatever a workgroup does before its first branch.
Microseconds, the mean of the two rounds' medians. Steps 1, 2 and 3 are the commits above in order; `chain`
and `idle` are given before and after step 3.

(The replay first ran with no waits at all. Before the change, that queues 20,000 dispatches in 1,400
submissions at the smallest size, and the RX 6700 XT's driver lost the device, "out of memory". The wait every
4,096 dispatches fixed that; on the RTX 4070 the two methods agree within the noise.)

### RTX 4070 Laptop

| limbs each | points | dispatches (before / 1 / 2 / 3) | wall before | wall step 1 | wall step 2 | wall step 3 | wall speedup | chain before | chain after | idle before | idle after |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2^8 | 512 | 100 / 24 / 6 / 6 | 428 | 144 | 120 | 112 | 3.8x | 282 | 66 | 236 | 48 |
| 2^10 | 2,048 | 118 / 28 / 6 / 6 | 524 | 162 | 135 | 133 | 3.9x | 301 | 87 | 285 | 47 |
| 2^12 | 8,192 | 136 / 32 / 10 / 8 | 536 | 193 | 156 | 161 | 3.3x | 321 | 105 | 327 | 47 |
| 2^14 | 32,768 | 154 / 36 / 14 / 8 | 662 | 286 | 236 | 234 | 2.8x | 439 | 143 | 342 | 55 |
| 2^16 | 131,072 | 172 / 40 / 18 / 8 | 954 | 485 | 420 | 402 | 2.4x | 640 | 209 | 442 | 81 |
| 2^17 | 262,144 | 181 / 42 / 20 / 8 | 1,291 | 747 | 722 | 609 | 2.1x | 884 | 319 | 613 | 59 |
| 2^18 | 524,288 | 190 / 44 / 22 / 10 | 2,105 | 1,298 | 1,159 | 1,108 | 1.9x | 1,492 | 600 | 994 | 71 |
| 2^19 | 1,048,576 | 199 / 46 / 24 / 10 | 3,882 | 3,091 | 2,546 | 2,288 | 1.7x | 2,709 | 1,166 | 1,661 | 90 |
| 2^20 | 2,097,152 | 208 / 48 / 26 / 10 | 7,876 | 14,064 | 9,171 | 4,988 | 1.6x | 5,394 | 2,710 | 3,022 | 125 |
| 2^21 | 4,194,304 | 217 / 50 / 28 / 10 | 17,691 | 36,376 | 22,625 | 10,874 | 1.6x | 12,368 | 5,800 | 5,847 | 196 |
| 2^22 | 8,388,608 | 226 / 52 / 30 / 10 | 97,847 | 97,471 | 72,123 | 41,108 | 2.4x | 59,685 | 11,647 | 11,778 | 283 |

Cells whose two rounds differ by more than 10%: step 3 at 2^21 (11,396 and 10,352); before at 2^22 (91,482 and
104,212); step 2 at 2^22 (76,224 and 68,023). An earlier pair of rounds with no replay waits gave the same
picture (wall 419 / 110 us at 2^8, 923 / 390 at 2^16, 91.5 / 49.0 ms at 2^22).

### RX 6700 XT

| limbs each | points | dispatches (before / 1 / 2 / 3) | wall before | wall step 1 | wall step 2 | wall step 3 | wall speedup | chain before | chain after | idle before | idle after |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2^8 | 512 | 100 / 24 / 6 / 6 | 2,242 | 847 | 782 | 779 | 2.9x | 1,867 | 390 | 1,746 | 430 |
| 2^10 | 2,048 | 118 / 28 / 6 / 6 | 2,261 | 814 | 836 | 819 | 2.8x | 1,817 | 451 | 1,632 | 443 |
| 2^12 | 8,192 | 136 / 32 / 10 / 8 | 2,603 | 902 | 872 | 871 | 3.0x | 1,902 | 429 | 1,697 | 442 |
| 2^14 | 32,768 | 154 / 36 / 14 / 8 | 3,022 | 966 | 935 | 914 | 3.3x | 1,891 | 479 | 1,884 | 428 |
| 2^16 | 131,072 | 172 / 40 / 18 / 8 | 3,287 | 1,128 | 1,076 | 1,083 | 3.0x | 1,728 | 736 | 1,702 | 429 |
| 2^17 | 262,144 | 181 / 42 / 20 / 8 | 3,824 | 1,748 | 1,708 | 1,706 | 2.2x | 2,718 | 1,079 | 1,878 | 617 |
| 2^18 | 524,288 | 190 / 44 / 22 / 10 | 5,961 | 4,616 | 3,856 | 5,158 | 1.2x | 4,476 | 2,188 | 1,660 | 1,403 |
| 2^19 | 1,048,576 | 199 / 46 / 24 / 10 | 12,398 | 8,893 | 8,572 | 9,211 | 1.3x | 9,455 | 4,063 | 1,606 | 2,410 |
| 2^20 | 2,097,152 | 208 / 48 / 26 / 10 | 26,153 | 15,508 | 14,756 | 15,023 | 1.7x | 20,930 | 7,793 | 2,353 | 4,371 |
| 2^21 | 4,194,304 | 217 / 50 / 28 / 10 | 57,753 | 29,533 | 28,072 | 28,229 | 2.0x | 47,392 | 15,352 | 3,917 | 8,388 |
| 2^22 | 8,388,608 | 226 / 52 / 30 / 10 | 143,149 | 64,612 | 55,484 | 57,753 | 2.5x | 122,781 | 30,613 | 8,410 | 16,377 |

This GPU is the desktop the work was done on, so its timings are noisier: 14 cells differ between rounds by more
than 10%, most of them from 2^18 to 2^20 (step 3 at 2^18: 4,385 and 5,930; at 2^19: 8,770 and 9,652; at 2^20:
14,258 and 15,787).

The odd sizes (2^9, 2^11, 2^13, 2^15) were measured on both GPUs and sit between their neighbours.

### What it shows

- **The finished change is faster at every size on both GPUs.** On the RTX 4070: 3.3x to 3.9x on wall time up to
  8,192 limbs, 1.6x to 2.4x above. On the RX 6700 XT: 2.2x to 3.3x up to 262,144 limbs and 1.7x to 2.5x from
  2,097,152, with a dip to 1.2x to 1.3x at 524,288 and 1,048,576 limbs, where that machine's rounds were noisiest.
  The GPU work alone (`chain`) is 2x to 5x faster on both.
- **Launch cost all but disappears on the RTX 4070**: `idle` falls from 236 to 48 us at the smallest size and from
  11.8 ms to 0.28 ms at the largest. What remains at small sizes is mostly fixed: about 50 us of launches and
  submissions and about 45 us between `chain` and `wall` (upload, the wait and readback).
- **The RX 6700 XT has a larger fixed cost**: about 430 us of `idle` even at 6 dispatches (three submissions and a
  wait), and about 390 us more between `chain` and `wall`, so a 512-point product takes 779 us (was 2,242).
- **On the RX 6700 XT, `idle` grows with size after step 3** (0.43 ms to 16.4 ms, against 1.7 ms to 8.4 ms
  before), although step 3's grids are far smaller. The cause was wgpu's default zero-fill of workgroup memory:
  every tile workgroup cleared its 16 KiB before reaching the branch that returns. See step 4 below.
- **Step 1 alone is slower on large products on the RTX 4070** (from 2^20 limbs each: 14.1 ms against 7.9 ms
  at 2^20), but not on the RX 6700 XT (15.5 ms against 26.2 ms). The likely cause is cache: a stage of one
  prime touches one `n`-word buffer (8 MiB at `n = 2^21`), which fits the RTX 4070 Laptop's 32 MB L2 between
  stages, while a stage of all six transforms touches six (48 MiB), which does not; the RX 6700 XT's 96 MB
  Infinity Cache holds both. That fits both results but was not measured directly. Step 3 is faster than before
  at every size on both, and step 1 is not meant to ship alone.
- **At the largest size the host side dominates on the RTX 4070**: at 2^22 limbs each the GPU work is 11.6 ms
  against 59.7 ms before, but the wall time is 41 ms against 98 ms, most of it uploading 32 MiB of operands and
  reading back 32 MiB of product through a staging buffer.

## Step 4: no workgroup-memory zero-fill in the tile stages

WGSL zero-fills workgroup memory before a shader runs, and wgpu does it unless a pipeline asks otherwise. The
head passes and the tail store every tile word before they read it, so step 4 compiles those three pipelines
without the fill (`Program::compile_with_async`, `Stage::writes_workgroup_memory_first`).

Correctness, on both GPUs: `cargo test --release -p megamath --test hugemul` (10 passed, 3 ignored) and the two
largest products (`--ignored --skip a_product_beyond_one_cpu_transform`, 2 passed).

Speed: `hugemul_probe split`, three rounds, step 3 and step 4 alternating. Medians of the three rounds' medians,
microseconds.

| limbs each | RX 6700 XT wall, step 3 / 4 | chain, 3 / 4 | idle, 3 / 4 | RTX 4070 wall, step 3 / 4 | chain, 3 / 4 | idle, 3 / 4 |
|---|---|---|---|---|---|---|
| 2^8 | 770 / 700 | 388 / 375 | 402 / 372 | 112 / 111 | 67 / 67 | 48 / 50 |
| 2^12 | 862 / 888 | 427 / 424 | 427 / 392 | 161 / 160 | 105 / 105 | 47 / 47 |
| 2^16 | 1,044 / 1,070 | 695 / 538 | 394 / 222 | 396 / 400 | 213 / 212 | 53 / 72 |
| 2^17 | 1,639 / 1,692 | 1,028 / 768 | 575 / 202 | 628 / 616 | 329 / 319 | 69 / 68 |
| 2^18 | 5,652 / 4,894 | 2,150 / 1,276 | 1,324 / 206 | 1,136 / 1,111 | 605 / 597 | 77 / 69 |
| 2^19 | 10,207 / 7,736 | 3,922 / 2,309 | 2,298 / 221 | 2,291 / 2,377 | 1,164 / 1,159 | 95 / 86 |
| 2^20 | 14,481 / 15,392 | 7,684 / 4,562 | 4,328 / 270 | 4,935 / 5,011 | 2,698 / 2,704 | 120 / 127 |
| 2^21 | 28,081 / 29,610 | 15,238 / 9,492 | 8,319 / 346 | 10,120 / 10,411 | 5,773 / 5,939 | 199 / 180 |
| 2^22 | 56,988 / 45,737 | 30,466 / 19,679 | 16,241 / 457 | 44,094 / 41,337 | 11,455 / 11,521 | 293 / 240 |

- **On the RX 6700 XT the fill was most of the empty launches' cost and a third of the GPU work at large sizes**:
  `idle` at 2^22 limbs falls from 16.2 ms to 0.46 ms, and `chain` is 1.4x to 1.7x faster from 2^16 limbs up
  (30.5 to 19.7 ms at 2^22).
- **Its wall time follows only partly.** It improves at 2^22 (57.0 to 45.7 ms, all three rounds of each side
  within 1%) and at the smallest sizes (770 to 700 us), but at 2^20 and 2^21 it is about 5% worse in the median
  although `chain` fell by 3 to 6 ms: there the upload, waits and readback on this Windows machine vary by more
  than that (14.2 to 16.5 ms between rounds at 2^20). At 2^18 and 2^19 the rounds differ by up to 55%.
- **On the RTX 4070 nothing changes** beyond the noise (wall within 4% both ways, `chain` within 3%): the fill was
  already cheap there.

## Commands

```sh
cargo test --release -p megamath --test hugemul -- --test-threads=1
cargo test --release -p megamath --test hugemul -- --ignored --test-threads=1 --skip a_product_beyond_one_cpu_transform
cargo run --release -p megamath --example hugemul_probe -- split
```

with `MEGAMATH_ADAPTER=4070 MEGAMATH_BACKEND=Vulkan` or `MEGAMATH_ADAPTER=6700 MEGAMATH_BACKEND=Vulkan`.
