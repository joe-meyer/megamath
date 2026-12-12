//! The multiply of two integers of up to ten million limbs (a hundred million decimal digits) on the
//! GPU: three number-theoretic transforms over 31-bit primes, reconstructed by the Chinese remainder
//! theorem and carried in parallel.
//!
//! The arithmetic is the CPU's [`crate::arith::hugeint::ntt`] step for step; the kernels are
//! [`crate::kernel::multiply`]. Per prime, the operands are loaded as residues, transformed forward
//! (decimation in frequency, `log2 n` dispatches of `n / 2` butterflies in global memory), multiplied
//! pointwise in bit-reversed order, and transformed back (decimation in time). The three residue
//! vectors are then combined position by position, and a hierarchical scan resolves the carries.
//!
//! **Limits.** One storage binding is at most `max_storage_buffer_binding_size` (128 MiB on every
//! adapter measured), which is 2^25 words there. The result has `la + lb` limbs and must fit one
//! binding, so two operands of 10,381,026 limbs (1e8 digits) fit, and two of 2^24 limbs do. Anything
//! longer is an error naming the limit. Device memory is about `7 n` words for a transform of `n`
//! points (about 940 MB at `n = 2^25`). That total is not checked up front, only the binding and
//! buffer sizes: an allocation the device refuses comes back as an `Err` (the buffers are created
//! under error scopes), but that path was not run on a small-memory adapter. Needs `SHADER_INT64`.

use super::compute::Program;
use super::{Gpu, guarded};
use crate::arith::hugeint::ntt::{self, Garner, NttPrime, PRIMES};
use crate::arith::hugeint::{HugeInt, Thresholds};
use crate::kernel::multiply::{CARRY_CHUNK, Stage, WORKGROUP, requires};
use std::num::NonZeroU64;
use std::sync::{Mutex, PoisonError};

/// Parameter blocks are laid out in one uniform buffer at this stride at least (the device's
/// `min_uniform_buffer_offset_alignment` when larger).
const SLOT_BYTES: u64 = 256;

/// The compiled stages of the huge multiply on one device.
///
/// It keeps the buffers and bind groups of the last product size it ran, so a chain of products of
/// one size (a squaring loop) builds them once. They hold the device memory of that product (about
/// `7 n` words for a transform of `n` points) until a product of another size replaces them or the
/// `HugeMul` is dropped.
pub struct HugeMul {
    stages: Vec<(Stage, Program)>,
    /// The plan of the last product size, taken out by a multiply while it runs.
    cached: Mutex<Option<Plan>>,
}

/// A recorded dispatch: the stage, the bindings after the parameters, the parameter slot and the
/// grid.
struct Step<'a> {
    stage: Stage,
    buffers: Vec<&'a wgpu::Buffer>,
    slot: (u64, u64),
    grid: (u32, u32),
}

/// Parameter blocks packed at the device's uniform alignment.
struct Slots {
    stride_words: usize,
    words: Vec<u32>,
}

impl Slots {
    fn new(alignment: u64) -> Slots {
        Slots {
            stride_words: (alignment.max(SLOT_BYTES) / 4) as usize,
            words: Vec::new(),
        }
    }

    /// Adds a block and returns its `(byte offset, byte size)`.
    fn push(&mut self, block: &[u32]) -> (u64, u64) {
        assert!(block.len() <= self.stride_words);
        let offset = (self.words.len() * 4) as u64;
        self.words.extend_from_slice(block);
        self.words.resize(
            self.words.len().div_ceil(self.stride_words).max(1) * self.stride_words,
            0,
        );
        (offset, (block.len() * 4) as u64)
    }
}

/// The workgroup grid for `threads` invocations: at most 65,535 workgroups along `x`.
fn grid(threads: u64) -> (u32, u32) {
    let groups = threads.div_ceil(u64::from(WORKGROUP)).max(1);
    let x = groups.min(65_535);
    (x as u32, groups.div_ceil(x) as u32)
}

impl HugeMul {
    /// Compiles the stages. An error when the device lacks `SHADER_INT64`.
    pub async fn new_async(gpu: &Gpu) -> Result<HugeMul, String> {
        let missing = gpu.caps().missing(requires());
        if !missing.is_empty() {
            return Err(format!(
                "the huge multiply needs {}, which the adapter lacks",
                missing.join(" and ")
            ));
        }
        let mut stages = Vec::new();
        for stage in Stage::ALL {
            let program = Program::compile_async(gpu, stage.name(), stage.source()).await?;
            stages.push((stage, program));
        }
        Ok(HugeMul {
            stages,
            cached: Mutex::new(None),
        })
    }

    /// The most limbs a product (`la + lb`) can have on this device: the largest power of two whose
    /// buffer fits one storage binding and one buffer, at most `ntt::MAX_LEN`. The transform needs
    /// `la + lb - 1` points and the result `la + lb` words, and both must fit one binding.
    pub fn max_product_limbs(gpu: &Gpu) -> usize {
        let limits = gpu.device.limits();
        let bytes = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let words = (bytes / 4).min(ntt::MAX_LEN as u64);
        1usize << words.max(1).ilog2()
    }

    fn program(&self, stage: Stage) -> &Program {
        &self
            .stages
            .iter()
            .find(|(s, _)| *s == stage)
            .expect("every stage is compiled")
            .1
    }

    /// The product of two integers, each given as anything that converts to a [`HugeInt`]: a `u32`
    /// or `u64`, a limb slice or vector, a `BigUint` or a `BigInt` (by value or reference).
    ///
    /// ```ignore
    /// let product = huge_mul.mul_async(&gpu, &a_bigint, 12345u32).await?;
    /// ```
    pub async fn mul_async(
        &self,
        gpu: &Gpu,
        a: impl Into<HugeInt>,
        b: impl Into<HugeInt>,
    ) -> Result<HugeInt, String> {
        let (a, b) = (a.into(), b.into());
        let product = self
            .mul_limbs_async(gpu, a.magnitude(), b.magnitude())
            .await?;
        Ok(HugeInt::from_product(
            a.is_negative() != b.is_negative(),
            product,
        ))
    }

    /// [`HugeMul::mul_async`] on the GPU when the shorter operand has at least `thresholds.gpu` limbs
    /// and the product fits the device, otherwise [`HugeInt::mul_with`] on the CPU.
    ///
    /// Only a product too long for the device's buffers falls back to the CPU; a device failure is
    /// still an `Err`, so a caller can reopen the device or choose to fall back itself. That CPU
    /// multiply is slow at this size (a single thread, the transform split into pieces beyond
    /// `ntt::MAX_LEN` points), so a caller with products near the device's limit may prefer to check
    /// [`HugeMul::max_product_limbs`] first.
    pub async fn mul_auto_async(
        &self,
        gpu: &Gpu,
        a: impl Into<HugeInt>,
        b: impl Into<HugeInt>,
        thresholds: &Thresholds,
    ) -> Result<HugeInt, String> {
        let (a, b) = (a.into(), b.into());
        let shorter = a.magnitude().len().min(b.magnitude().len());
        let width = a.magnitude().len() + b.magnitude().len();
        if shorter < thresholds.gpu || width > Self::max_product_limbs(gpu) {
            return Ok(a.mul_with(&b, thresholds));
        }
        self.mul_async(gpu, a, b).await
    }

    /// The product of `a` and `b` as `a.len() + b.len()` limbs (leading zero limbs kept), like
    /// [`crate::arith::hugeint::ntt::try_mul`] on the CPU.
    pub async fn mul_limbs_async(
        &self,
        gpu: &Gpu,
        a: &[u32],
        b: &[u32],
    ) -> Result<Vec<u32>, String> {
        let width = a.len() + b.len();
        if a.is_empty() || b.is_empty() {
            return Ok(vec![0; width]);
        }
        let max = Self::max_product_limbs(gpu);
        if width > max {
            return Err(format!(
                "a product of {} by {} limbs has {width} limbs, over the {max} limbs one of this device's storage bindings holds",
                a.len(),
                b.len()
            ));
        }
        gpu.check_health()?;
        self.run(gpu, a, b, (width - 1).next_power_of_two().max(2))
            .await
            .map_err(|e| gpu.explain(e))
    }

    async fn run(&self, gpu: &Gpu, a: &[u32], b: &[u32], n: usize) -> Result<Vec<u32>, String> {
        let lens = (a.len(), b.len());
        // A plan of another size is dropped before the new one is built, so the device never holds
        // both. A call that finds the slot empty (another call is using the plan) builds its own.
        let cached = self
            .cached
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let plan = match cached {
            Some(plan) if plan.lens == lens => plan,
            stale => {
                drop(stale);
                self.plan(gpu, lens, n).await?
            }
        };
        let queue = &gpu.queue;
        queue.write_buffer(&plan.buffers.input_a, 0, bytemuck::cast_slice(a));
        queue.write_buffer(&plan.buffers.input_b, 0, bytemuck::cast_slice(b));
        for submission in &plan.submissions {
            self.submit(gpu, &submission.dispatches)
                .map_err(|e| match submission.context {
                    Some(what) => format!("{what}: {e}"),
                    None => e,
                })?;
            if submission.wait {
                gpu.wait_async().await?;
            }
        }
        let n_pos = a.len() + b.len();
        let bytes = words(n_pos);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&plan.buffers.scratch, 0, &plan.buffers.staging, 0, bytes);
        queue.submit([enc.finish()]);
        let mut out = gpu.read_back_async(&plan.buffers.staging, bytes).await?;
        out.truncate(n_pos);
        // Only a multiply that finished puts its plan back: after an error it is dropped.
        *self.cached.lock().unwrap_or_else(PoisonError::into_inner) = Some(plan);
        Ok(out)
    }

    /// The buffers, parameter blocks and bind groups of a product of `lens` limbs on a transform of
    /// `n` points.
    async fn plan(&self, gpu: &Gpu, lens: (usize, usize), n: usize) -> Result<Plan, String> {
        let (device, queue) = (&gpu.device, &gpu.queue);
        let log2n = n.trailing_zeros();
        let n_pos = lens.0 + lens.1;
        // The parameter blocks below cast lengths to `u32`: `mul_limbs_async` bounds them by
        // `max_product_limbs`, at most `ntt::MAX_LEN`.
        debug_assert!(n_pos <= ntt::MAX_LEN && n <= ntt::MAX_LEN);
        let chunks = n_pos.div_ceil(CARRY_CHUNK as usize);
        let alignment = u64::from(device.limits().min_uniform_buffer_offset_alignment);
        let garner = Garner::new();

        // The parameter blocks of every dispatch, in the order the steps are recorded.
        let mut slots = Slots::new(alignment);
        let p_block = |count: usize, log2h: u32, prime: &NttPrime, len: usize, w: u32| {
            [
                count as u32,
                log2n,
                log2h,
                prime.p,
                prime.ninv,
                prime.r,
                len as u32,
                w,
            ]
        };
        struct PrimePlan {
            twiddles: [(u64, u64); 2],
            load: [(u64, u64); 2],
            dif: Vec<(u64, u64)>,
            pointwise: (u64, u64),
            dit: Vec<(u64, u64)>,
        }
        let mut plans = Vec::new();
        for prime in &PRIMES {
            let w = prime.root_of_unity(log2n);
            let w_inv = prime.pow(w, u64::from(prime.p) - 2);
            let half = n / 2;
            plans.push(PrimePlan {
                twiddles: [
                    slots.push(&p_block(half, 0, prime, 0, prime.to_mont(w))),
                    slots.push(&p_block(half, 0, prime, 0, prime.to_mont(w_inv))),
                ],
                load: [
                    slots.push(&p_block(n, 0, prime, lens.0, 0)),
                    slots.push(&p_block(n, 0, prime, lens.1, 0)),
                ],
                dif: (0..log2n)
                    .rev()
                    .map(|h| slots.push(&p_block(half, h, prime, 0, 0)))
                    .collect(),
                pointwise: slots.push(&p_block(n, 0, prime, 0, 0)),
                dit: (0..log2n)
                    .map(|h| slots.push(&p_block(half, h, prime, 0, 0)))
                    .collect(),
            });
        }
        let crt_slot = slots.push(&[
            n_pos as u32,
            n as u32,
            PRIMES[0].p,
            PRIMES[1].p,
            PRIMES[2].p,
            PRIMES[0].ninv,
            PRIMES[1].ninv,
            PRIMES[2].ninv,
            PRIMES[0].scale(log2n),
            PRIMES[1].scale(log2n),
            PRIMES[2].scale(log2n),
            garner.c1m,
            garner.p0m2,
            garner.c2m,
            garner.p01 as u32,
            (garner.p01 >> 32) as u32,
        ]);
        let carry_block = [chunks as u32, n_pos as u32, CARRY_CHUNK, 0];
        let carry_slots = [
            slots.push(&carry_block),
            slots.push(&carry_block),
            slots.push(&carry_block),
        ];

        let storage = wgpu::BufferUsages::STORAGE;
        let buffers = guarded(device, "huge multiply buffers", || {
            let make = |label: &str, w: usize, usage: wgpu::BufferUsages| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: words(w),
                    usage,
                    mapped_at_creation: false,
                })
            };
            let params = make(
                "params",
                slots.words.len(),
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            );
            queue.write_buffer(&params, 0, bytemuck::cast_slice(&slots.words));
            Buffers {
                params,
                input_a: make("a", lens.0, storage | wgpu::BufferUsages::COPY_DST),
                input_b: make("b", lens.1, storage | wgpu::BufferUsages::COPY_DST),
                residues: [
                    make("residues 0", n, storage),
                    make("residues 1", n, storage),
                    make("residues 2", n, storage),
                ],
                scratch: make(
                    "scratch and result",
                    n.max(n_pos),
                    storage | wgpu::BufferUsages::COPY_SRC,
                ),
                forward_table: make("forward twiddles", n / 2, storage),
                inverse_table: make("inverse twiddles", n / 2, storage),
                carries: make("carry bits", n_pos.div_ceil(32), storage),
                summaries: make("carry summaries", chunks, storage),
                staging: make(
                    "result staging",
                    n_pos,
                    wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                ),
            }
        })
        .await?;

        // The steps of every submission, in order. One submission per transform keeps every
        // submission short (no watchdog trips on a slow device), and a wait after each prime bounds
        // what is queued and surfaces a failure there.
        let mut recorded: Vec<(Vec<Step<'_>>, Option<&'static str>, bool)> = Vec::new();
        for (i, plan) in plans.iter().enumerate() {
            let res = &buffers.residues[i];
            let half = (n / 2) as u64;
            let half_grid = grid(half);
            let full_grid = grid(n as u64);
            recorded.push((
                vec![
                    Step {
                        stage: Stage::Twiddles,
                        buffers: vec![&buffers.forward_table],
                        slot: plan.twiddles[0],
                        grid: half_grid,
                    },
                    Step {
                        stage: Stage::Twiddles,
                        buffers: vec![&buffers.inverse_table],
                        slot: plan.twiddles[1],
                        grid: half_grid,
                    },
                    Step {
                        stage: Stage::Load,
                        buffers: vec![&buffers.input_a, res],
                        slot: plan.load[0],
                        grid: full_grid,
                    },
                    Step {
                        stage: Stage::Load,
                        buffers: vec![&buffers.input_b, &buffers.scratch],
                        slot: plan.load[1],
                        grid: full_grid,
                    },
                ],
                None,
                false,
            ));
            for (target, what) in [
                (res, "forward transform of a"),
                (&buffers.scratch, "forward transform of b"),
            ] {
                let steps = plan
                    .dif
                    .iter()
                    .map(|&slot| Step {
                        stage: Stage::Dif,
                        buffers: vec![target, &buffers.forward_table],
                        slot,
                        grid: half_grid,
                    })
                    .collect();
                recorded.push((steps, Some(what), false));
            }
            let mut steps = vec![Step {
                stage: Stage::Pointwise,
                buffers: vec![res, &buffers.scratch],
                slot: plan.pointwise,
                grid: full_grid,
            }];
            steps.extend(plan.dit.iter().map(|&slot| Step {
                stage: Stage::Dit,
                buffers: vec![res, &buffers.inverse_table],
                slot,
                grid: half_grid,
            }));
            recorded.push((steps, None, true));
        }

        let chunk_grid = grid(chunks as u64);
        recorded.push((
            vec![
                Step {
                    stage: Stage::Crt,
                    buffers: vec![
                        &buffers.residues[0],
                        &buffers.residues[1],
                        &buffers.residues[2],
                        &buffers.scratch,
                        &buffers.carries,
                    ],
                    slot: crt_slot,
                    grid: grid(n_pos as u64),
                },
                Step {
                    stage: Stage::CarryChunks,
                    buffers: vec![&buffers.scratch, &buffers.carries, &buffers.summaries],
                    slot: carry_slots[0],
                    grid: chunk_grid,
                },
                Step {
                    stage: Stage::CarryScan,
                    buffers: vec![&buffers.summaries],
                    slot: carry_slots[1],
                    grid: (1, 1),
                },
                Step {
                    stage: Stage::CarryApply,
                    buffers: vec![&buffers.scratch, &buffers.carries, &buffers.summaries],
                    slot: carry_slots[2],
                    grid: chunk_grid,
                },
            ],
            None,
            false,
        ));

        let submissions = guarded(device, "huge multiply bind groups", || {
            recorded
                .iter()
                .map(|(steps, context, wait)| Submission {
                    dispatches: steps
                        .iter()
                        .map(|step| {
                            (
                                step.stage,
                                self.bind_group(gpu, &buffers.params, step),
                                step.grid,
                            )
                        })
                        .collect(),
                    context: *context,
                    wait: *wait,
                })
                .collect::<Vec<_>>()
        })
        .await?;
        drop(recorded);
        Ok(Plan {
            lens,
            buffers,
            submissions,
            params: slots.words,
            stride_words: slots.stride_words,
        })
    }

    /// Timing only, for `examples/hugemul_probe.rs`: records the dispatches of `reps` products of
    /// `lens` limbs back to back, with no wait between them (a multiply waits after each prime), and
    /// waits once at the end. Nothing is uploaded or read back, so the result is meaningless. With
    /// `idle`, the first word of every parameter block (the count every stage bounds its work by) is
    /// zero for the run, so every workgroup returns at once: the same dispatches, grids and bind
    /// groups doing no work. Returns the dispatches of one product.
    #[doc(hidden)]
    pub async fn replay_async(
        &self,
        gpu: &Gpu,
        lens: (usize, usize),
        reps: usize,
        idle: bool,
    ) -> Result<usize, String> {
        let width = lens.0 + lens.1;
        if lens.0 == 0 || lens.1 == 0 || width > Self::max_product_limbs(gpu) {
            return Err(format!("no replay of {} by {} limbs", lens.0, lens.1));
        }
        let cached = self
            .cached
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let plan = match cached {
            Some(plan) if plan.lens == lens => plan,
            stale => {
                drop(stale);
                self.plan(gpu, lens, (width - 1).next_power_of_two().max(2))
                    .await?
            }
        };
        if idle {
            let mut words = plan.params.clone();
            for block in words.chunks_mut(plan.stride_words) {
                block[0] = 0;
            }
            gpu.queue
                .write_buffer(&plan.buffers.params, 0, bytemuck::cast_slice(&words));
        }
        // Wait whenever about REPLAY_QUEUE dispatches are in flight: thousands of queued submissions
        // ran an AMD Vulkan driver (RX 6700 XT, Windows) out of memory. At most one wait per that many
        // dispatches, so a few microseconds a product at the smallest sizes.
        const REPLAY_QUEUE: usize = 4096;
        let per: usize = plan.submissions.iter().map(|s| s.dispatches.len()).sum();
        let mut queued = 0;
        for _ in 0..reps {
            if queued > 0 && queued + per > REPLAY_QUEUE {
                gpu.wait_async().await?;
                queued = 0;
            }
            for submission in &plan.submissions {
                self.submit(gpu, &submission.dispatches)?;
            }
            queued += per;
        }
        if idle {
            gpu.queue
                .write_buffer(&plan.buffers.params, 0, bytemuck::cast_slice(&plan.params));
        }
        gpu.wait_async().await?;
        *self.cached.lock().unwrap_or_else(PoisonError::into_inner) = Some(plan);
        Ok(per)
    }

    /// The bind group of one step: its parameter slot, then its buffers in binding order.
    fn bind_group(&self, gpu: &Gpu, params: &wgpu::Buffer, step: &Step<'_>) -> wgpu::BindGroup {
        let layout = self.program(step.stage).pipeline().get_bind_group_layout(0);
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: params,
                offset: step.slot.0,
                size: NonZeroU64::new(step.slot.1),
            }),
        }];
        for (i, buffer) in step.buffers.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: i as u32 + 1,
                resource: buffer.as_entire_binding(),
            });
        }
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(step.stage.name()),
            layout: &layout,
            entries: &entries,
        })
    }

    /// Records `dispatches` in one compute pass and submits them.
    fn submit(&self, gpu: &Gpu, dispatches: &[Dispatch]) -> Result<(), String> {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for (stage, group, grid) in dispatches {
                pass.set_pipeline(self.program(*stage).pipeline());
                pass.set_bind_group(0, group, &[]);
                pass.dispatch_workgroups(grid.0, grid.1, 1);
            }
        }
        gpu.queue.submit([enc.finish()]);
        gpu.check_health()
    }
}

/// The size in bytes of `w` words (at least one word: a buffer is never empty).
fn words(w: usize) -> u64 {
    (w.max(1) * 4) as u64
}

/// One dispatch of a submission: the stage, its bind group and its grid.
type Dispatch = (Stage, wgpu::BindGroup, (u32, u32));

/// The work of one product size, built once and reused while the size repeats.
///
/// The bind groups are what matters: a multiply records `9 log2 n + 19` dispatches, each with its own
/// bind group. Creating and freeing that many per product made the NVIDIA Vulkan driver spin at process
/// exit, for longer than linearly in the number of products (16 s after 10,000 products of 679 limbs
/// on an RTX 4070); reused, they cost nothing there.
struct Plan {
    /// The operand lengths the plan was built for.
    lens: (usize, usize),
    buffers: Buffers,
    /// The submissions of one product, in order.
    submissions: Vec<Submission>,
    /// The parameter words as uploaded, every block at a multiple of `stride_words`.
    params: Vec<u32>,
    stride_words: usize,
}

/// One queue submission of a multiply.
struct Submission {
    dispatches: Vec<Dispatch>,
    /// What the submission does, for its error message.
    context: Option<&'static str>,
    /// Whether to wait for the device after it.
    wait: bool,
}

/// Every device buffer of one multiply.
struct Buffers {
    params: wgpu::Buffer,
    input_a: wgpu::Buffer,
    input_b: wgpu::Buffer,
    residues: [wgpu::Buffer; 3],
    /// The second operand's transform, then (after the reconstruction) the result.
    scratch: wgpu::Buffer,
    forward_table: wgpu::Buffer,
    inverse_table: wgpu::Buffer,
    carries: wgpu::Buffer,
    summaries: wgpu::Buffer,
    staging: wgpu::Buffer,
}
