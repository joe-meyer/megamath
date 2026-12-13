//! The Mersenne squaring engine: `x <- x^2 mod 2^p - 1`, repeated, with `x` resident on the GPU, by an
//! irrational-base discrete weighted transform over GF(M31^2) and GF(M61^2) ([`crate::kernel::mersenne`];
//! CPU twin [`crate::arith::mersenne`]). One squaring is a load with weights; the forward
//! transform's first `log2 n - b` radix-2 stages in passes of at most 7 stages, each pass one
//! dispatch in workgroup memory ([`head_passes`]); one dispatch that runs the remaining `b` forward
//! stages, the pointwise square and the first `b` inverse stages in workgroup memory, on blocks of
//! `2^b` points (`b = min(TAIL_LOG2B, log2 n) = min(10, log2 n)`); the inverse transform's last
//! `log2 n - b` stages in the same passes; then the unweighting, the reconstruction and two carry
//! passes. Every dispatch works in both fields at once: `2 ceil((log2 n - b) / 7) + 4` dispatches
//! (6 up to n = 2^17, 8 up to 2^23), all recorded once.
//! Many squarings go into one submission; the host reads the words back only when asked.
//!
//! Limits: `p` from 64 to about 2.6e8 (a transform of at most 2^23 points, so one GF(M61^2) vector fits
//! one 128 MiB storage binding; checked up to 2^23 points, see `tests/mersenne_engine.rs`). Device memory
//! is about 56.5 `n` bytes in all (words 4, the two field vectors 8 and 16, the four twiddle tables
//! 4 + 4 + 8 + 8 = 24, staging 4, the carries 0.5, per point).
//! Needs `SHADER_INT64`.

use super::compute::Program;
use super::{Gpu, guarded};
use crate::arith::gfq::{Complex, M31, M61};
use crate::arith::mersenne::{CARRY_CHUNK, Ibdwt, crt_inverse};
use crate::kernel::mersenne::{PARAM_BYTES, Stage, TAIL_LOG2B, WORKGROUP, head_passes, requires};
use num_bigint::BigUint;
use std::num::NonZeroU64;

/// Squarings between two reads of the words in [`prp3_async`] (each read also checks the carry flag).
pub const CHECKPOINT: u64 = 10_000;

/// The most dispatches one submission records. Keeps each submission to tens of milliseconds even
/// at the shortest transforms (where a squaring is many tiny dispatches), so no wait nears the poll
/// timeout on a slow adapter (a timed-out wait poisons the whole [`Gpu`]) and encoding stays small.
const DISPATCH_BUDGET: u64 = 1 << 14;

/// Parameter blocks sit at this stride at least (the device's uniform alignment when larger).
const SLOT_BYTES: u64 = 256;

/// The workgroup grid for `threads` invocations: at most 65,535 workgroups along `x`.
fn grid(threads: u64) -> (u32, u32) {
    let groups = threads.div_ceil(u64::from(WORKGROUP)).max(1);
    let x = groups.min(65_535);
    (x as u32, groups.div_ceil(x) as u32)
}

/// Bytes of the largest buffer the engine binds: the GF(M61^2) vector, 16 bytes a point.
fn largest_binding(t: &Ibdwt) -> u64 {
    16 * t.n() as u64
}

/// An error, before anything is allocated, if the largest buffer exceeds the adapter's limits (the
/// defaults allow 2^23 points exactly; some adapters allow less).
fn check_limits(limits: &wgpu::Limits, t: &Ibdwt) -> Result<(), String> {
    let need = largest_binding(t);
    let limit = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size);
    if need > limit {
        return Err(format!(
            "2^{} - 1 needs a transform of 2^{} points, whose GF(M61^2) vector is {need} bytes, but \
             the adapter binds at most {limit} bytes in one storage buffer",
            t.p(),
            t.log2n()
        ));
    }
    Ok(())
}

/// A dispatch recorded once and replayed by every squaring.
struct Recorded {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    grid: (u32, u32),
}

/// Every buffer of the engine.
struct Buffers {
    params: wgpu::Buffer,
    words: wgpu::Buffer,
    f31: wgpu::Buffer,
    f61: wgpu::Buffer,
    tables: [wgpu::Buffer; 4],
    carries: wgpu::Buffer,
    flag: wgpu::Buffer,
    staging_words: wgpu::Buffer,
    staging_flag: wgpu::Buffer,
}

/// Repeated squarings modulo one Mersenne number, resident on one device. Made by
/// [`MersenneEngine::new_async`]; it belongs to that [`Gpu`] and, after any error other than a refused
/// argument, refuses further work (its buffers are then in an unknown state).
pub struct MersenneEngine {
    device: wgpu::Device,
    t: Ibdwt,
    b: Buffers,
    iteration: Vec<Recorded>,
    failed: bool,
}

fn flatten32(v: &[Complex]) -> Vec<u32> {
    v.iter()
        .flat_map(|&(re, im)| [re as u32, im as u32])
        .collect()
}

fn flatten64(v: &[Complex]) -> Vec<u64> {
    v.iter().flat_map(|&(re, im)| [re, im]).collect()
}

impl MersenneEngine {
    /// An engine for `2^p - 1`, its transform chosen by [`Ibdwt::new`], its twiddle tables uploaded.
    pub async fn new_async(gpu: &Gpu, p: u32) -> Result<MersenneEngine, String> {
        let missing = gpu.caps().missing(requires());
        if !missing.is_empty() {
            return Err(format!(
                "the Mersenne engine needs {}, which the adapter lacks",
                missing.join(" and ")
            ));
        }
        let t = Ibdwt::new(p)?;
        check_limits(&gpu.device.limits(), &t)?;
        gpu.check_health()?;
        Self::build(gpu, t).await.map_err(|e| gpu.explain(e))
    }

    async fn build(gpu: &Gpu, t: Ibdwt) -> Result<MersenneEngine, String> {
        let (device, queue) = (&gpu.device, &gpu.queue);
        let (n, log2n) = (t.n(), t.log2n());
        let chunks = n.div_ceil(CARRY_CHUNK);
        let mut programs = Vec::new();
        for stage in Stage::ALL {
            programs.push((
                stage,
                Program::compile_with_async(
                    gpu,
                    stage.name(),
                    stage.source(),
                    !stage.writes_workgroup_memory_first(),
                )
                .await?,
            ));
        }
        let program = |s: Stage| &programs.iter().find(|(x, _)| *x == s).expect("compiled").1;

        // Parameter blocks, packed at the device's uniform alignment: one for `count = n` (the load),
        // one per head pass (`count` = tiles per field, `log2h` = the pass's lowest stage `lo`, `m` its
        // stages), one for the tail (`count` = blocks per field, `log2h` = the block's `log2b`), one
        // for the chunks.
        let stride = (u64::from(device.limits().min_uniform_buffer_offset_alignment)
            .max(SLOT_BYTES)
            / 4) as usize;
        let mut param_words: Vec<u32> = Vec::new();
        let mut slot = |count: usize, log2h: u32, m: u32| -> (u64, u64) {
            let offset = (param_words.len() * 4) as u64;
            param_words.extend_from_slice(&[
                count as u32,
                n as u32,
                log2n,
                log2h,
                t.p(),
                t.e(M31),
                t.e(M61),
                crt_inverse() as u32,
                m,
                0,
                0,
                0,
            ]);
            param_words.resize(param_words.len().div_ceil(stride) * stride, 0);
            (offset, PARAM_BYTES)
        };
        let full_slot = slot(n, 0, 0);
        let passes = head_passes(log2n);
        let pass_slots: Vec<(u64, u64)> = passes
            .iter()
            .map(|&(lo, m)| slot(n >> TAIL_LOG2B, lo, m))
            .collect();
        let log2b = TAIL_LOG2B.min(log2n);
        let tail_slot = slot(n >> log2b, log2b, 0);
        let chunk_slot = slot(chunks, 0, 0);

        // Millions of sequential multiplies on this thread at the largest lengths: fine natively, the
        // only target (the engine needs `SHADER_INT64`), but not a pattern for wasm-reachable code.
        let (t31, t61) = (t.twiddles(M31), t.twiddles(M61));
        let storage = wgpu::BufferUsages::STORAGE;
        let n64 = n as u64;
        let b = guarded(device, "mersenne engine buffers", || {
            let make = |label: &str, bytes: u64, usage: wgpu::BufferUsages| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: bytes.max(4),
                    usage,
                    mapped_at_creation: false,
                })
            };
            let upload = |label: &str, data: &[u8], usage: wgpu::BufferUsages| {
                let buffer = make(
                    label,
                    data.len() as u64,
                    usage | wgpu::BufferUsages::COPY_DST,
                );
                queue.write_buffer(&buffer, 0, data);
                buffer
            };
            Buffers {
                params: upload(
                    "mersenne params",
                    bytemuck::cast_slice(&param_words),
                    wgpu::BufferUsages::UNIFORM,
                ),
                words: make(
                    "mersenne words",
                    4 * n64,
                    storage | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                ),
                f31: make("mersenne f31", 8 * n64, storage),
                f61: make("mersenne f61", 16 * n64, storage),
                tables: [
                    upload(
                        "tw31 forward",
                        bytemuck::cast_slice(&flatten32(&t31.forward)),
                        storage,
                    ),
                    upload(
                        "tw31 inverse",
                        bytemuck::cast_slice(&flatten32(&t31.inverse)),
                        storage,
                    ),
                    upload(
                        "tw61 forward",
                        bytemuck::cast_slice(&flatten64(&t61.forward)),
                        storage,
                    ),
                    upload(
                        "tw61 inverse",
                        bytemuck::cast_slice(&flatten64(&t61.inverse)),
                        storage,
                    ),
                ],
                carries: make("mersenne carries", 8 * chunks as u64, storage),
                flag: make(
                    "mersenne flag",
                    4,
                    storage | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                ),
                staging_words: make(
                    "mersenne words staging",
                    4 * n64,
                    wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                ),
                staging_flag: make(
                    "mersenne flag staging",
                    4,
                    wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                ),
            }
        })
        .await?;

        // Every dispatch binds its buffers in exactly `Stage::bindings()` order.
        // The workgroup-memory stages: one workgroup per tile or block and field.
        let (full, tiles, blocks, per_chunk) = (
            grid(n64),
            grid(((2 * n64) >> TAIL_LOG2B) * u64::from(WORKGROUP)),
            grid(((2 * n64) >> log2b) * u64::from(WORKGROUP)),
            grid(chunks as u64),
        );
        let iteration = guarded(device, "mersenne engine bind groups", || {
            let rec =
                |stage: Stage, buffers: &[&wgpu::Buffer], slot: (u64, u64), grid: (u32, u32)| {
                    debug_assert_eq!(buffers.len(), stage.bindings().len(), "{}", stage.name());
                    let pipeline = program(stage).pipeline().clone();
                    let layout = pipeline.get_bind_group_layout(0);
                    let mut entries = vec![wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &b.params,
                            offset: slot.0,
                            size: NonZeroU64::new(slot.1),
                        }),
                    }];
                    for (i, buffer) in buffers.iter().enumerate() {
                        entries.push(wgpu::BindGroupEntry {
                            binding: i as u32 + 1,
                            resource: buffer.as_entire_binding(),
                        });
                    }
                    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some(stage.name()),
                        layout: &layout,
                        entries: &entries,
                    });
                    Recorded {
                        pipeline,
                        group,
                        grid,
                    }
                };
            // Load: words, f31, f61.
            let mut steps = vec![rec(
                Stage::Load,
                &[&b.words, &b.f31, &b.f61],
                full_slot,
                full,
            )];
            // Dif/Dit: data31, tab31, data61, tab61. Tail: data31, fwd31, inv31, data61, fwd61,
            // inv61. The forward passes run top stages first, the inverse passes in reverse; the
            // stages of half-size below 2^log2b run inside the tail.
            let (fwd, inv) = (
                [&b.f31, &b.tables[0], &b.f61, &b.tables[2]],
                [&b.f31, &b.tables[1], &b.f61, &b.tables[3]],
            );
            for &slot in &pass_slots {
                steps.push(rec(Stage::Dif, &fwd, slot, tiles));
            }
            let tail = [
                &b.f31,
                &b.tables[0],
                &b.tables[1],
                &b.f61,
                &b.tables[2],
                &b.tables[3],
            ];
            steps.push(rec(Stage::Tail, &tail, tail_slot, blocks));
            for &slot in pass_slots.iter().rev() {
                steps.push(rec(Stage::Dit, &inv, slot, tiles));
            }
            // Carry1: f31, f61, words, carries. Carry2: words, carries, flag.
            steps.push(rec(
                Stage::Carry1,
                &[&b.f31, &b.f61, &b.words, &b.carries],
                chunk_slot,
                per_chunk,
            ));
            steps.push(rec(
                Stage::Carry2,
                &[&b.words, &b.carries, &b.flag],
                chunk_slot,
                per_chunk,
            ));
            steps
        })
        .await?;

        Ok(MersenneEngine {
            device: device.clone(),
            t,
            b,
            iteration,
            failed: false,
        })
    }

    /// The transform this engine uses.
    pub fn ibdwt(&self) -> &Ibdwt {
        &self.t
    }

    fn usable(&self, gpu: &Gpu) -> Result<(), String> {
        if self.failed {
            return Err("this Mersenne engine failed earlier; make a new one".to_string());
        }
        if gpu.device != self.device {
            return Err(
                "this Mersenne engine was made on another device (reopened?); make it again"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// Replaces the state with `words` (`n` balanced words, as [`Ibdwt::to_words`] makes them) and
    /// clears the carry flag.
    pub fn set_words(&mut self, gpu: &Gpu, words: &[i32]) -> Result<(), String> {
        self.usable(gpu)?;
        if words.len() != self.t.n() {
            return Err(format!(
                "this engine holds {} words, not {}",
                self.t.n(),
                words.len()
            ));
        }
        for (j, &w) in words.iter().enumerate() {
            let half = 1i64 << (self.t.bits(j) - 1);
            if !(-half..half).contains(&i64::from(w)) {
                return Err(format!(
                    "word {j} is {w}, outside the balanced range {}..{half} of its {} bits",
                    -half,
                    self.t.bits(j)
                ));
            }
        }
        gpu.queue
            .write_buffer(&self.b.words, 0, bytemuck::cast_slice(words));
        gpu.queue
            .write_buffer(&self.b.flag, 0, bytemuck::cast_slice(&[0u32]));
        Ok(())
    }

    /// Squares the state `iterations` times. Submits batches of at most 2^23 / n squarings and at
    /// most 2^14 dispatches (6 to 8 a squaring, see the module docs), at least one squaring, and waits after each,
    /// so no submission runs long and a failure surfaces promptly.
    pub async fn square_async(&mut self, gpu: &Gpu, iterations: u64) -> Result<(), String> {
        self.usable(gpu)?;
        let out = match gpu.check_health() {
            Ok(()) => self.run(gpu, iterations).await,
            Err(e) => Err(e),
        };
        if out.is_err() {
            self.failed = true;
        }
        out.map_err(|e| gpu.explain(e))
    }

    async fn run(&self, gpu: &Gpu, iterations: u64) -> Result<(), String> {
        let per_squaring = self.iteration.len() as u64;
        let batch = ((1u64 << 23) >> self.t.log2n())
            .min(DISPATCH_BUDGET / per_squaring)
            .max(1);
        let mut done = 0;
        while done < iterations {
            let count = batch.min(iterations - done);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                for _ in 0..count {
                    for step in &self.iteration {
                        pass.set_pipeline(&step.pipeline);
                        pass.set_bind_group(0, &step.group, &[]);
                        pass.dispatch_workgroups(step.grid.0, step.grid.1, 1);
                    }
                }
            }
            gpu.queue.submit([enc.finish()]);
            gpu.wait_async().await?;
            gpu.check_health()?;
            done += count;
        }
        Ok(())
    }

    /// Reads the words back. `Err` (and the engine refuses further work) if a carry ran past its
    /// chunk since the last [`MersenneEngine::set_words`].
    pub async fn words_async(&mut self, gpu: &Gpu) -> Result<Vec<i32>, String> {
        self.usable(gpu)?;
        let out = match gpu.check_health() {
            Ok(()) => self.read(gpu).await,
            Err(e) => Err(e),
        };
        if out.is_err() {
            self.failed = true;
        }
        out.map_err(|e| gpu.explain(e))
    }

    async fn read(&self, gpu: &Gpu) -> Result<Vec<i32>, String> {
        let bytes = 4 * self.t.n() as u64;
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.b.words, 0, &self.b.staging_words, 0, bytes);
        enc.copy_buffer_to_buffer(&self.b.flag, 0, &self.b.staging_flag, 0, 4);
        gpu.queue.submit([enc.finish()]);
        let words = gpu.read_back_async(&self.b.staging_words, bytes).await?;
        let flag = gpu.read_back_async(&self.b.staging_flag, 4).await?;
        if flag[0] != 0 {
            return Err(
                "a carry ran past the end of its chunk; the state is no longer trustworthy"
                    .to_string(),
            );
        }
        Ok(words.into_iter().map(|w| w as i32).collect())
    }
}

/// `3^(2^p) mod 2^p - 1` on the GPU: 9 when `2^p - 1` is a probable prime. Reads the words back every
/// [`CHECKPOINT`] squarings (checking the carry flag) and calls `progress(done, p)` there. There is no
/// Gerbicz-Li check yet (planned): the carry flag is the only error detection, so a wrong result that
/// keeps every carry in range goes unnoticed.
pub async fn prp3_async(
    gpu: &Gpu,
    p: u32,
    mut progress: impl FnMut(u64, u64),
) -> Result<BigUint, String> {
    let mut engine = MersenneEngine::new_async(gpu, p).await?;
    let words = engine.ibdwt().to_words(&BigUint::from(3u32));
    engine.set_words(gpu, &words)?;
    let total = u64::from(p);
    let mut done = 0;
    let mut last = words;
    while done < total {
        let step = CHECKPOINT.min(total - done);
        engine.square_async(gpu, step).await?;
        done += step;
        last = engine.words_async(gpu).await?;
        progress(done, total);
    }
    Ok(engine.ibdwt().value(&last))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_largest_transform_fits_the_default_limits_and_a_smaller_limit_is_an_error() {
        let t = Ibdwt::with_log2n(250_000_000, 23).expect("a 2^23-point transform");
        let defaults = wgpu::Limits::default();
        assert_eq!(check_limits(&defaults, &t), Ok(()));
        let small = wgpu::Limits {
            max_storage_buffer_binding_size: 64 << 20,
            ..defaults
        };
        let err = check_limits(&small, &t).expect_err("128 MiB does not fit 64 MiB");
        assert!(
            err.contains("2^23 points") && err.contains("67108864"),
            "{err}"
        );
    }
}
