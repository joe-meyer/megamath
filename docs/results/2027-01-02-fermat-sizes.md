# Fermat engine: speed by size, limb scheme and batch (2027-01-02)

End-to-end speed from 32 to 3,000 bits, of mixed batches, and where the GPU overtakes the CPU (issues #41, #5), measured with
the new `bench` example on the engine of commit e062da7.

One laptop, Linux 7.0, on mains power with the "balanced" profile, clocks not locked, nothing else running:

- RTX 4070 Laptop GPU, Vulkan, NVIDIA 620.85.02 (power limit 120 W);
- Radeon 780M (integrated), Vulkan, RADV, Mesa 26.2.4;
- Ryzen 7 7840HS, 16 threads.

In short:

- The 4070 tests 14x as many 2,029-bit numbers as the CPU, the 780M twice as many. At 32 bits both are 1.2 to 1.4x the CPU, in
  batches of a million.
- 13-bit limbs are 1.5 to 2x faster on the 780M from 128 bits up. 32-bit limbs are faster on the 4070 from
  128 bits up, except in long runs at 3,000 bits, where the slow state below makes them even.
- On this driver the 4070 drops into a much slower state during long runs at 1,024 bits and above, and a short benchmark does not
  show it reliably. The cause is not known.

## Method

    S="--bits 32,64,128,256,512,1024,1536,2029,3000 --mix 64,128,256 --mix 512,1024,2029"
    MEGAMATH_ADAPTER=4070 bench $S --methods cpu,gpu,gpu-13,gpu-32 --rounds 7               # 3 processes
    MEGAMATH_ADAPTER=780M bench $S --methods gpu,gpu-13,gpu-32 --rounds 4                   # 3 processes
    MEGAMATH_ADAPTER=4070 bench $S --methods gpu,gpu-13,gpu-32 --rounds 1 --secs 30         # 3 processes
    MEGAMATH_ADAPTER=780M bench $S --methods gpu --rounds 3 --secs 30                       # 1 process
    bench --bits 32,64,96,128,192,256 --methods cpu,gpu --rounds 15 --count N               # N = 1024, 8192, 65536; each GPU

`gpu` is the limb scheme the tuner picks, `gpu-13` and `gpu-32` force one. Each sample follows two seconds of the same work, untimed.
A short sample lasts at least 0.25 s, a long one at least 30 s. Every process tunes for itself and shuffles its own order. Batches
are 1,048,576 numbers up to 128 bits, 524,288 at 256, 262,144 at 512, 131,072 up to 2,029 and 32,768 at 3,000; the CPU gets
fewer from 512 bits up. Rates are tests/s, median (min to max). All verdicts compared with the CPU's agreed.

## RTX 4070 Laptop

Long samples, 3 each (the CPU: 21 short ones). The last column is `gpu` over `cpu`.

| bits | cpu | gpu | gpu-13 | gpu-32 | ratio |
|---|---|---|---|---|---|
| 32 | 12.36M (9.70M to 12.89M) | 14.70M (14.62M to 14.75M) | 14.70M (14.46M to 14.85M) | 14.95M (14.93M to 15.07M) | 1.2x |
| 64 | 6.65M (5.65M to 6.95M) | 13.58M (12.96M to 13.61M) | 13.12M (11.81M to 13.83M) | 13.61M (13.60M to 13.79M) | 2.0x |
| 128 | 2.38M (1.98M to 2.44M) | 8.78M (8.77M to 8.79M) | 8.77M (8.69M to 8.77M) | 9.53M (9.51M to 9.54M) | 3.7x |
| 256 | 721k (627k to 762k) | 5.77M (5.76M to 5.81M) | 5.78M (5.78M to 5.81M) | 6.38M (6.29M to 6.43M) | 8.0x |
| 512 | 192k (184k to 194k) | 1.99M (1.97M to 2.00M) | 1.66M (1.66M to 1.66M) | 2.00M (1.99M to 2.00M) | 10.3x |
| 1,024 | 37.0k (33.1k to 37.4k) | 448k (420k to 454k) | 194k (190k to 213k) | 422k (422k to 423k) | 12.1x |
| 1,536 | 12.5k (11.1k to 12.9k) | 75.8k (74.0k to 159k) | 54.7k (53.0k to 56.8k) | 77.1k (73.1k to 80.7k) | 6.1x |
| 2,029 | 5,959 (5,716 to 6,010) | 85.3k (77.4k to 85.8k) | 19.2k (16.6k to 20.3k) | 85.7k (80.5k to 85.7k) | 14.3x |
| 3,000 | 1,877 (1,848 to 1,941) | 11.8k (11.4k to 25.0k) | 12.3k (11.8k to 12.3k) | 11.9k (11.8k to 25.0k) | 6.3x |
| 64+128+256 | 1.48M (1.21M to 1.56M) | 7.00M (6.92M to 7.01M) | 6.93M (6.92M to 6.94M) | 7.60M (7.60M to 7.61M) | 4.7x |
| 512+1,024+2,029 | 14.8k (12.8k to 15.1k) | 193k (189k to 193k) | 47.4k (44.4k to 63.5k) | 194k (190k to 194k) | 13.0x |

Short samples, 21 each:

| bits | gpu | gpu-13 | gpu-32 |
|---|---|---|---|
| 32 | 14.93M (14.05M to 17.25M) | 16.52M (14.05M to 17.45M) | 15.30M (11.60M to 17.74M) |
| 64 | 14.27M (9.39M to 16.11M) | 13.99M (10.00M to 14.43M) | 15.81M (12.63M to 16.16M) |
| 128 | 8.63M (8.46M to 8.88M) | 8.66M (8.49M to 8.93M) | 9.51M (8.93M to 9.63M) |
| 256 | 5.59M (5.43M to 5.63M) | 5.60M (5.52M to 5.66M) | 6.29M (6.25M to 6.37M) |
| 512 | 2.02M (1.95M to 2.06M) | 1.67M (1.60M to 1.68M) | 2.03M (1.98M to 2.06M) |
| 1,024 | 451k (427k to 455k) | 319k (44.4k to 325k) | 451k (427k to 460k) |
| 1,536 | 166k (96.3k to 168k) | 110k (22.8k to 112k) | 167k (130k to 168k) |
| 2,029 | 49.6k (48.6k to 88.1k) | 13.7k (13.5k to 50.1k) | 49.6k (49.1k to 87.7k) |
| 3,000 | 26.1k (19.0k to 26.6k) | 16.2k (5,196 to 16.4k) | 26.0k (16.2k to 26.5k) |
| 64+128+256 | 6.80M (6.48M to 7.05M) | 6.78M (6.49M to 6.91M) | 7.58M (7.38M to 7.73M) |
| 512+1,024+2,029 | 202k (73.4k to 209k) | 60.3k (16.3k to 123k) | 201k (74.1k to 204k) |

- At 32 and 64 bits the GPU ran at 390 to 2,460 MHz in the short samples and 450 to 1,035 MHz in the long ones, so the
  spread there is wide. From 256 bits up the long samples of a single length ran at 2,295 MHz or more.
- At 128 and 256 bits the tuner picked 13-bit limbs in all nine processes, because they win in its kernel measurement (5.5 to 5.6G
  against 4.7 to 4.8G squarings/s at 128 bits). End to end, forced 32-bit limbs were 8% and 10% faster. At 64 bits its picks were split
  between the schemes.

### The slow state

The two tables disagree at 1,536, 2,029 and 3,000 bits, in both directions. To see why, the seconds of every GPU submission of one
process per case were logged with a patched runner (not in the repository), next to `nvidia-smi` every 0.1 s, for about 45 to 57 s:

| case | time per ladder iteration, in order |
|---|---|
| 1,536 bits, 32-bit limbs | 121 µs for 8.6 s; one submission at 910 µs; about 310 µs, then 121 to 133 µs, for 3 s; 310 µs for the remaining 32 s |
| 2,029 bits, 32-bit limbs | 181 µs for 11.6 s; then one submission at 2,220 µs (up to 1.2 s long) every 5.8 s, five times; 430 to 730 µs for 0.6 s; 187 to 191 µs for the last 8 s |
| 2,029 bits, 13-bit limbs | 310 µs for 5 s, then one submission at 21,960 µs (up to 7.1 s long), over and over: 30 of 55 s |

- The engine sizes a submission to take 0.1 s. A slow one costs in proportion to its iterations, so it is not a fixed stall or a
  timeout.
- `nvidia-smi` showed nothing that explains it. Performance state (P0) and memory clock (8,001 MHz) never changed. During the
  submissions at 910 µs and above the median core clock was 2,445 to 2,460 MHz and the median power 90 to 113 W. In the long stretch at
  1,536 bits it was 2,325 MHz and 120 W, the limit, against 2,445 MHz and 116 W in the fast one: 5% less clock, 2.6x the time.
  No driver error was logged. It also happens with the benchmark's own clock readings turned off.
- A short sample at 2,029 bits takes about 1.5 s, so one slow submission decides whether it reads 50k or 86k. At 1,536 bits the state
  lasts, so short samples read 166k while five of six long ones (`gpu` and `gpu-32`) read 73k to 81k.
- 13-bit limbs suffer most on this card: the 19.2k at 2,029 bits is not what the kernel can do (the fastest sample was 50.1k). The
  tuner does not pick them there.
- It was not seen on the 780M. Whether the previous driver (620.73.04) had it is not known: the earlier measurements here ran for a
  few seconds.

## Radeon 780M

The first column is from 3 long samples, the others from 12 short ones. The last column is the first over the CPU above.

| bits | gpu, long | gpu | gpu-13 | gpu-32 | ratio |
|---|---|---|---|---|---|
| 32 | 17.39M (14.45M to 17.49M) | 17.54M (17.40M to 17.73M) | 17.52M (14.73M to 17.70M) | 14.96M (14.57M to 15.08M) | 1.4x |
| 64 | 11.54M (9.44M to 11.71M) | 11.25M (11.06M to 11.68M) | 11.30M (10.81M to 11.36M) | 13.05M (12.84M to 13.10M) | 1.7x |
| 128 | 5.64M (4.92M to 5.65M) | 5.07M (4.88M to 5.29M) | 5.14M (4.99M to 5.27M) | 3.08M (3.05M to 3.32M) | 2.4x |
| 256 | 2.16M (2.16M to 2.17M) | 2.11M (2.06M to 2.12M) | 2.11M (2.08M to 2.16M) | 1.03M (1.02M to 1.03M) | 3.0x |
| 512 | 480k (479k to 480k) | 492k (477k to 495k) | 490k (477k to 494k) | 249k (248k to 251k) | 2.5x |
| 1,024 | 90.9k (90.8k to 91.1k) | 92.1k (90.4k to 92.7k) | 91.0k (89.2k to 91.3k) | 46.7k (46.4k to 46.8k) | 2.5x |
| 1,536 | 31.1k (31.0k to 31.1k) | 31.5k (31.0k to 31.7k) | 31.2k (30.6k to 31.3k) | 15.8k (15.8k to 15.8k) | 2.5x |
| 2,029 | 12.2k (12.2k to 12.2k) | 12.2k (12.1k to 12.3k) | 12.2k (12.1k to 12.2k) | 8,368 (8,341 to 8,394) | 2.0x |
| 3,000 | 4,125 (4,123 to 4,126) | 4,274 (4,109 to 4,285) | 4,110 (4,106 to 4,123) | 2,107 (2,102 to 2,111) | 2.2x |
| 64+128+256 | 3.95M (3.95M to 3.96M) | 3.74M (3.26M to 3.89M) | 3.31M (3.20M to 3.83M) | 2.09M (2.08M to 2.10M) | 2.7x |
| 512+1,024+2,029 | 31.2k (31.2k to 31.3k) | 31.4k (31.2k to 31.7k) | 31.2k (30.9k to 31.8k) | 20.7k (20.7k to 20.7k) | 2.1x |

The tuner picked 13-bit limbs at every size. That is right except at 64 bits, where 32-bit limbs were 16% faster end to end.

## Where the GPU overtakes the CPU

Median rate of `gpu` over `cpu`, by numbers in the batch (15 short samples from one
process; the last column of each GPU is from the tables above):

| bits | 4070: 1,024 | 8,192 | 65,536 | 1,048,576 | 780M: 1,024 | 8,192 | 65,536 | 1,048,576 |
|---|---|---|---|---|---|---|---|---|
| 32 | 0.29 | 0.42 | 0.77 | 1.19 | 0.30 | 0.61 | 1.17 | 1.41 |
| 64 | 0.34 | 0.56 | 1.10 | 2.04 | 0.34 | 0.65 | 0.99 | 1.73 |
| 96 | 0.40 | 0.60 | 1.69 | | 0.52 | 0.94 | 1.35 | |
| 128 | 0.44 | 0.60 | 1.27 | 3.69 | 0.52 | 0.79 | 1.04 | 2.37 |
| 192 | 0.77 | 1.42 | 2.77 | | 0.61 | 0.90 | 1.37 | |
| 256 | 0.99 | 1.72 | 3.66 | 8.00 (524,288) | 0.48 | 1.17 | 1.88 | 3.00 (524,288) |

There is no single break-even size: it depends on the batch at least as much as on the length. `--backend auto` keeps candidates of up
to 64 bits on the CPU whatever the batch. That is right up to 8,192 numbers, mixed at 65,536 (0.77 to 1.17), and gives away up to half
the speed at a million. Above 64 bits it uses the GPU from 64 candidates up, which is slower than the CPU for small
batches. The small GPU batches ran at low clocks (210 to 1,830 MHz on the 4070, 800 MHz on most of the 780M's), as they would in use.

## Not measured

DX12 (issue #41 asks for it), a discrete AMD card, Intel, Apple, a browser; the same card with another driver; locked clocks; whether
shorter submissions avoid the slow state; the cause of the gap between the tuner's kernel rate and the end-to-end rate at 64 to 256 bits.
