//! The Mersenne squaring engine: `x <- x^2 mod 2^p - 1`, repeated, with `x` resident on the GPU, by an
//! irrational-base discrete weighted transform over GF(M31^2) and GF(M61^2) ([`crate::kernel::mersenne`];
//! CPU twin [`crate::arith::mersenne`]). The weighted words are real, so the transform is packed: two
//! words a point, `m = n / 2` points. One squaring is a load with weights; the forward transform's
//! first `log2 m - b` radix-2 stages in passes of at most 7 stages, each pass one dispatch in
//! workgroup memory ([`head_passes`]); one dispatch that runs the remaining `b` forward stages on a
//! block of `2^b` points and its mirror block, the pointwise square of each pair of mirror
//! frequencies and the first `b` inverse stages ([`tail_log2b`]: `b = log2 m` up to `m = 2^10`, then
//! 9); the inverse transform's last `log2 m - b` stages in the same passes; then the unweighting,
//! the reconstruction and two carry passes. Every dispatch works in both fields at once. With head
//! passes (from 2^12 words), the load and the second carry pass fold into the first forward pass
//! ([`Stage::DifLoad`], or [`Stage::DifLoad24`] from 2^21 words where the device has the room),
//! which takes the previous squaring's pending carries as it reads the words;
//! a separate second carry pass settles the words once at the end of each batch. So a squaring is
//! `2 ceil((log2 m - b) / 7) + 2` dispatches: 4 up to n = 2^17 words, 6 up to 2^24 (and 4 up to
//! 2^11, with no head pass: load, tail, two carry passes). All are recorded once. Many squarings go
//! into one submission; the host reads the words back only when asked.
//!
//! Transforms of `3 * 2^k` words (three rows, [`crate::arith::mersenne::Ibdwt::with_rows`]) run on the
//! same stages, a quarter shorter than the next power of two for much of the range. A squaring is
//! [`Stage::LoadCarry`] (carry pass 2 of the squaring before, then the load, which ends with the
//! forward 3-point DFT across the rows), the head passes one at a time over the three rows' tiles,
//! the tail over the rows' blocks (with the row's constant in its twiddle), the inverse passes, then
//! [`Stage::Dft3Carry`] (the inverse DFT, and carry pass 1 from the results in workgroup memory); rows
//! of under 256 words run [`Stage::Load`], [`Stage::Dft3`], [`Stage::Carry1`] and [`Stage::Carry2`]
//! instead. The DFT's weights depend on the point's place in its row, so it cannot go inside the
//! passes.
//! [`MersenneEngine::new_async`] chooses them where they were measured faster
//! ([`crate::arith::mersenne::Ibdwt::fastest`]), and [`MersenneEngine::with_ibdwt_async`] takes any
//! transform.
//!
//! Limits: `p` from 64 to 562,036,736 (at most 2^24 words of 33.5 bits on average in 2^23 points,
//! so one GF(M61^2) vector fits one 128 MiB storage binding; checked up to 2^24 words, see
//! `tests/mersenne_engine.rs`). A length takes `p` up to [`crate::arith::mersenne::max_exponent`].
//! Words of up to 31 bits are stored as `i32`, wider ones (up to
//! [`crate::arith::mersenne::max_bits`], 34 to 44 bits) in five bytes up to 40 bits and in eight
//! beyond, which only transforms of under 2^11 words use ([`crate::arith::mersenne::WordWidth`]), so an
//! exponent that needs them runs at half the length 31-bit words would need: from 130.0 to 144.7
//! million, for example, at 2^22 words instead of 2^23.
//!
//! Device memory is about 32.5 bytes a word in all (words 4, the two field vectors 4 and 8, the four
//! twiddle tables 2 + 2 + 4 + 4 = 12, staging 4, the carries 0.5; the second head pass's tables, where
//! there is one, add at most 1.5), 34.5 with five-byte words; the
//! Gerbicz-Li state of [`MersenneEngine::enable_check_async`] adds about 24 bytes a word (three word
//! vectors and a second pair of field vectors), 27 with five-byte words. [`prp3_checked_async`] runs the
//! probable-prime test under that check, and [`prp3_run_async`] runs it so that it can be stopped, saved
//! as a [`Checkpoint`] and resumed.
//!
//! The stages do their 64-bit arithmetic with `SHADER_INT64` where the device has it and with pairs of
//! 32-bit words where it does not ([`Int64Mode`]), so the engine also runs under WebGPU in a browser;
//! the two forms give the same words bit for bit. [`MersenneEngine::new_async`] picks the device's
//! faster form, [`MersenneEngine::new_in_async`] a given one.

use super::compute::Program;
use super::{Gpu, guarded};
use crate::arith::gfq::{Complex, M31, M61};
use crate::arith::mersenne::{CARRY_CHUNK, Ibdwt, crt_inverse};
use crate::kernel::Int64Mode;
use crate::kernel::mersenne::{
    DERIVE_POWERS_MIN_LOG2M, DFT3_CARRY_WORDS, DIT_CARRY24_BYTES, PARAM_BYTES, Stage, TAIL_LOG2B,
    TWO_FIELD_TILE_BYTES, TWO_FIELD_WORKGROUP, WORKGROUP, head_passes, head_twiddles, requires,
    tail_log2b, tail_twiddles,
};
use num_bigint::BigUint;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use web_time::Instant;

mod checkpoint;
pub use checkpoint::Checkpoint;

/// Squarings between two reads of the words in [`prp3_async`] (each read also checks the carry flag).
pub const CHECKPOINT: u64 = 10_000;

/// The most dispatches one submission records. Keeps each submission to tens of milliseconds even
/// at the shortest transforms (where a squaring is many tiny dispatches), so no wait nears the poll
/// timeout on a slow adapter (a timed-out wait poisons the whole [`Gpu`]) and encoding stays small.
const DISPATCH_BUDGET: u64 = 1 << 14;

/// Compute passes a submission of [`MersenneEngine::stage_times_async`], one a dispatch, two
/// timestamps each (so well inside one query set's 4,096): an RX 6700 XT (Vulkan, Windows) lost the
/// device on 2,044 passes in one submission.
const TIMED_PASSES: u64 = 512;

/// Words (`n` a squaring) a submission of [`MersenneEngine::square_async`] covers at most. A squaring
/// takes 0.5 to 0.8 ns a word on an RTX 4070 Laptop, so a submission runs tens of milliseconds. Each
/// ends in a wait, during which the GPU idles for about a millisecond, and longer submissions
/// amortize it: with 2^25 words instead of 2^23 a power-of-two squaring took 7 to 12% less from 5M
/// to 150M (`docs/results/2026-12-19-mersenne-three-row-default.md`).
const BATCH_WORDS: u64 = 1 << 25;

/// Parameter blocks sit at this stride at least (the device's uniform alignment when larger).
const SLOT_BYTES: u64 = 256;

/// The workgroup grid for `threads` invocations: at most 65,535 workgroups along `x`.
fn grid(threads: u64) -> (u32, u32) {
    let groups = threads.div_ceil(u64::from(WORKGROUP)).max(1);
    let x = groups.min(65_535);
    (x as u32, groups.div_ceil(x) as u32)
}

/// Fewest tiles per field for [`Stage::DitCarry`]: with fewer (up to 2^17 words) its one workgroup
/// a tile leaves the GPU short of work, and the separate [`Stage::Dit`] and [`Stage::Carry1`] were
/// faster on an RTX 4070.
const DIT_CARRY_MIN_TILES: u64 = 128;

/// Fewest tiles per field for [`Stage::DifLoad24`]: it runs half as many workgroups as `DifLoad`, and
/// on an RTX 4070 Laptop it was as fast as `DifLoad` at 512 tiles (2^20 words) and 2-3% slower at
/// 256, so only the larger transforms, where it wins, use it.
const DIF_LOAD24_MIN_TILES: u64 = 1024;

/// Whether the device allows a two-field workgroup ([`Stage::DifLoad24`], [`Stage::DitCarry24`]):
/// [`TWO_FIELD_WORKGROUP`] invocations and `bytes` of workgroup memory, both above WebGPU's
/// defaults.
fn two_field_workgroup(limits: &wgpu::Limits, bytes: u32) -> bool {
    limits.max_compute_workgroup_storage_size >= bytes
        && limits.max_compute_invocations_per_workgroup >= TWO_FIELD_WORKGROUP
        && limits.max_compute_workgroup_size_x >= TWO_FIELD_WORKGROUP
}

/// The first forward pass, with the load and carry pass 2 folded in, for a device with `limits` and
/// a transform of `tiles` head tiles per field: [`Stage::DifLoad24`] where the device allows its
/// workgroup and from [`DIF_LOAD24_MIN_TILES`] tiles, else [`Stage::DifLoad`].
fn dif_load_pass(limits: &wgpu::Limits, tiles: u64) -> Stage {
    if two_field_workgroup(limits, TWO_FIELD_TILE_BYTES) && tiles >= DIF_LOAD24_MIN_TILES {
        Stage::DifLoad24
    } else {
        Stage::DifLoad
    }
}

/// The pass that ends a squaring's inverse transform with carry pass 1 folded in, for a device with
/// `limits` and a transform of `tiles` head tiles per field: [`Stage::DitCarry24`] where the device
/// allows its workgroup, [`Stage::DitCarry`] from [`DIT_CARRY_MIN_TILES`] tiles, else none (the
/// last [`Stage::Dit`] then [`Stage::Carry1`]).
fn two_field_pass(limits: &wgpu::Limits, tiles: u64) -> Option<Stage> {
    if two_field_workgroup(limits, DIT_CARRY24_BYTES) {
        Some(Stage::DitCarry24)
    } else if tiles >= DIT_CARRY_MIN_TILES {
        Some(Stage::DitCarry)
    } else {
        None
    }
}

/// Bytes of the largest buffer the engine binds: the GF(M61^2) vector, 16 bytes a point (8 a word).
fn largest_binding(t: &Ibdwt) -> u64 {
    16 * t.points() as u64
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
            "2^{} - 1 needs a transform of {} points, whose GF(M61^2) vector is {need} bytes, but \
             the adapter binds at most {limit} bytes in one storage buffer",
            t.p(),
            t.points()
        ));
    }
    Ok(())
}

/// Where a squaring's GPU time goes, from [`MersenneEngine::stage_times_async`].
#[derive(Clone, Debug, PartialEq)]
pub struct StageTimes {
    /// The dispatches of one squaring, in order.
    pub squaring: Vec<StageTime>,
    /// The dispatches that end each batch of squarings (carry pass 2, which settles the words;
    /// none when the transform has no head pass): once a batch, not once a squaring.
    pub settle: Vec<StageTime>,
}

/// The mean GPU time of one dispatch, from [`MersenneEngine::stage_times_async`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StageTime {
    /// The stage dispatched.
    pub stage: Stage,
    /// Workgroups in its grid.
    pub workgroups: u64,
    /// Mean time between the GPU timestamps at the start and the end of its compute pass, in
    /// microseconds.
    pub micros: f64,
}

/// A dispatch recorded once and replayed by every squaring.
struct Recorded {
    stage: Stage,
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
    /// The tails' twiddle tables ([`tail_twiddles`]): GF(M31^2) forward and inverse, then GF(M61^2).
    tables: [wgpu::Buffer; 4],
    /// Each head pass's twiddle tables, in `Plan::pass_slots` order, laid out as `tables`: the first
    /// pass reads the powers at the start of `tables` itself (these are its handles), the others
    /// their own [`head_twiddles`].
    heads: Vec<[wgpu::Buffer; 4]>,
    carries: wgpu::Buffer,
    flag: wgpu::Buffer,
    staging_words: wgpu::Buffer,
    staging_flag: wgpu::Buffer,
}

/// The Gerbicz-Li state and its recorded dispatches ([`MersenneEngine::enable_check_async`]).
struct Check {
    /// The check product `D`, balanced words.
    check: wgpu::Buffer,
    /// A scratch copy of `D` that the verification squares.
    aux: wgpu::Buffer,
    /// The words of 3 (the test's base), uploaded once. Held with the engine; only the recorded
    /// dispatches use it, as they do `g31` and `g61`.
    _three: wgpu::Buffer,
    /// The second operand of a multiply, fully forward-transformed.
    _g31: wgpu::Buffer,
    _g61: wgpu::Buffer,
    /// `aux <- aux^2`, the same dispatches as a squaring of the state, and what ends a run of them.
    square_aux: Vec<Recorded>,
    settle_aux: Vec<Recorded>,
    /// `D <- D x`.
    mul_check: Vec<Recorded>,
    /// `aux <- 3 aux`.
    mul_aux_three: Vec<Recorded>,
}

/// Repeated squarings modulo one Mersenne number, resident on one device. Made by
/// [`MersenneEngine::new_async`]; it belongs to that [`Gpu`] and, after any error other than a refused
/// argument, refuses further work (its buffers are then in an unknown state).
pub struct MersenneEngine {
    device: wgpu::Device,
    t: Ibdwt,
    b: Buffers,
    iteration: Vec<Recorded>,
    /// What ends a run of [`MersenneEngine::iteration`]s ([`Plan::squaring`]).
    settle: Vec<Recorded>,
    /// Everything the dispatches need to be recorded again on other buffers.
    plan: Plan,
    check: Option<Check>,
    mode: Int64Mode,
    failed: bool,
}

/// The compiled stages, parameter slots and grids, kept to record more dispatch sequences later.
struct Plan {
    /// Every stage, except the head stages when there are no head passes, and of the two-field
    /// passes only `dit_carry`, and of `DifLoad` and `DifLoad24` only `dif_load`.
    programs: Vec<(Stage, Program)>,
    /// The last inverse pass with carry pass 1 folded in ([`two_field_pass`]), if any.
    dit_carry: Option<Stage>,
    /// The first forward pass with the load and carry pass 2 folded in ([`dif_load_pass`]).
    dif_load: Stage,
    /// 1, or 3 for a transform of three rows ([`Ibdwt::rows`]).
    rows: u32,
    full_slot: (u64, u64),
    /// The inverse 3-point DFT across the rows ([`Stage::Dft3`]); three rows only.
    dft_slot: (u64, u64),
    /// Whether [`Stage::Dft3Carry`] does the inverse DFT and carry pass 1 in one pass: three rows of
    /// at least [`DFT3_CARRY_WORDS`] words.
    dft_carry: bool,
    /// [`Stage::Dft3Carry`]'s and [`Stage::LoadCarry`]'s parameters: `count` = workgroups.
    dft_carry_slot: (u64, u64),
    pass_slots: Vec<(u64, u64)>,
    tail_slot: (u64, u64),
    chunk_slot: (u64, u64),
    grids: Grids,
}

#[derive(Clone, Copy)]
struct Grids {
    full: (u32, u32),
    /// [`Stage::Dft3`]: a word of a row an invocation, in each field.
    dft: (u32, u32),
    /// One workgroup of [`Stage::Dft3Carry`] or [`Stage::LoadCarry`] a [`DFT3_CARRY_WORDS`] words of
    /// each row.
    dft_carry: (u32, u32),
    tiles: (u32, u32),
    /// One workgroup per tile, both fields in it ([`Stage::DitCarry`], [`Stage::DitCarry24`]).
    tiles_once: (u32, u32),
    blocks: (u32, u32),
    per_chunk: (u32, u32),
}

impl Plan {
    fn program(&self, s: Stage) -> &Program {
        &self
            .programs
            .iter()
            .find(|(x, _)| *x == s)
            .expect("compiled")
            .1
    }

    /// One dispatch of `stage` with `buffers` bound in `Stage::bindings()` order after the parameters.
    fn rec(
        &self,
        device: &wgpu::Device,
        params: &wgpu::Buffer,
        stage: Stage,
        buffers: &[&wgpu::Buffer],
        slot: (u64, u64),
        grid: (u32, u32),
    ) -> Recorded {
        debug_assert_eq!(buffers.len(), stage.bindings().len(), "{}", stage.name());
        let pipeline = self.program(stage).pipeline().clone();
        let layout = pipeline.get_bind_group_layout(0);
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: params,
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
            stage,
            pipeline,
            group,
            grid,
        }
    }

    /// [`Stage::Load`] of `src` into the field vectors `v31`, `v61` (with three rows, the forward
    /// 3-point DFT across them is in it).
    fn load(
        &self,
        device: &wgpu::Device,
        b: &Buffers,
        src: &wgpu::Buffer,
        v31: &wgpu::Buffer,
        v61: &wgpu::Buffer,
    ) -> Vec<Recorded> {
        vec![self.rec(
            device,
            &b.params,
            Stage::Load,
            &[src, v31, v61],
            self.full_slot,
            self.grids.full,
        )]
    }

    /// The forward passes before the tail on the field vectors `v31`, `v61`.
    fn head(
        &self,
        device: &wgpu::Device,
        b: &Buffers,
        v31: &wgpu::Buffer,
        v61: &wgpu::Buffer,
    ) -> Vec<Recorded> {
        self.pass_slots
            .iter()
            .zip(&b.heads)
            .map(|(&slot, h)| {
                let fwd = [v31, &h[0], v61, &h[2]];
                self.rec(device, &b.params, Stage::Dif, &fwd, slot, self.grids.tiles)
            })
            .collect()
    }

    /// The inverse passes after the tail (on `f31`, `f61`), then the unweighting and carry pass 1
    /// into `words` and `carries`: in the last pass when the plan has a two-field pass, else in
    /// [`Stage::Carry1`].
    fn inverse(&self, device: &wgpu::Device, b: &Buffers, words: &wgpu::Buffer) -> Vec<Recorded> {
        let dit = |(&slot, h): (&(u64, u64), &[wgpu::Buffer; 4])| {
            let inv = [&b.f31, &h[1], &b.f61, &h[3]];
            self.rec(device, &b.params, Stage::Dit, &inv, slot, self.grids.tiles)
        };
        if let (Some(fold), Some((&last, rest))) = (self.dit_carry, self.pass_slots.split_first()) {
            let mut steps: Vec<Recorded> = rest.iter().zip(&b.heads[1..]).rev().map(dit).collect();
            steps.push(self.rec(
                device,
                &b.params,
                fold,
                &[
                    &b.f31,
                    &b.heads[0][1],
                    &b.f61,
                    &b.heads[0][3],
                    words,
                    &b.carries,
                ],
                last,
                self.grids.tiles_once,
            ));
            return steps;
        }
        let mut steps: Vec<Recorded> = self
            .pass_slots
            .iter()
            .zip(&b.heads)
            .rev()
            .map(dit)
            .collect();
        if self.dft_carry {
            steps.push(self.rec(
                device,
                &b.params,
                Stage::Dft3Carry,
                &[&b.f31, &b.f61, words, &b.carries],
                self.dft_carry_slot,
                self.grids.dft_carry,
            ));
            return steps;
        }
        if self.rows == 3 {
            steps.push(self.rec(
                device,
                &b.params,
                Stage::Dft3,
                &[&b.f31, &b.f61],
                self.dft_slot,
                self.grids.dft,
            ));
        }
        steps.push(self.rec(
            device,
            &b.params,
            Stage::Carry1,
            &[&b.f31, &b.f61, words, &b.carries],
            self.chunk_slot,
            self.grids.per_chunk,
        ));
        steps
    }

    /// Carry pass 2 on `words`: settles them and zeroes the carries.
    fn carry2(&self, device: &wgpu::Device, b: &Buffers, words: &wgpu::Buffer) -> Recorded {
        self.rec(
            device,
            &b.params,
            Stage::Carry2,
            &[words, &b.carries, &b.flag],
            self.chunk_slot,
            self.grids.per_chunk,
        )
    }

    /// [`Plan::inverse`], then [`Plan::carry2`]: settled words.
    fn finish(&self, device: &wgpu::Device, b: &Buffers, words: &wgpu::Buffer) -> Vec<Recorded> {
        let mut steps = self.inverse(device, b, words);
        steps.push(self.carry2(device, b, words));
        steps
    }

    /// `words <- words^2`, as the dispatches of one squaring and the `settle` that ends a run of them.
    ///
    /// With head passes, a squaring is [`Stage::DifLoad`] or [`Stage::DifLoad24`] (the load, and carry
    /// pass 2 of the squaring before, folded into the first forward pass), the other forward passes, the tail and
    /// [`Plan::inverse`]: it leaves carry pass 2 pending, so `settle` is [`Plan::carry2`]. Squarings
    /// in a row are exact either way, since carry pass 2 is the same arithmetic in `DifLoad` and in
    /// `Carry2`. Three rows of at least [`DFT3_CARRY_WORDS`] words do the same with [`Stage::LoadCarry`]
    /// (carry pass 2 and the load with the forward 3-point DFT) before the head passes. Without head
    /// passes and one row (up to 2^11 words; the tail has no binding left for the words), and with
    /// shorter rows, a squaring is `Load`, the passes, the tail and [`Plan::finish`], and `settle` is
    /// empty.
    fn squaring(
        &self,
        device: &wgpu::Device,
        b: &Buffers,
        words: &wgpu::Buffer,
    ) -> (Vec<Recorded>, Vec<Recorded>) {
        let mut steps = Vec::new();
        // One row folds the load into the first pass; three rows run the load (with the 3-point DFT) and
        // every pass one at a time. Both fold the carry pass 2 of the squaring before into the load,
        // except without head passes or with three rows of under DFT3_CARRY_WORDS words.
        let carry2_folded = if self.rows == 1 {
            !self.pass_slots.is_empty()
        } else {
            self.dft_carry
        };
        let folded = if self.rows == 1 {
            self.pass_slots.split_first()
        } else {
            None
        };
        if let Some((&first, rest)) = folded {
            let grid = if self.dif_load == Stage::DifLoad24 {
                self.grids.tiles_once
            } else {
                self.grids.tiles
            };
            steps.push(self.rec(
                device,
                &b.params,
                self.dif_load,
                &[
                    words,
                    &b.carries,
                    &b.flag,
                    &b.f31,
                    &b.heads[0][0],
                    &b.f61,
                    &b.heads[0][2],
                ],
                first,
                grid,
            ));
            steps.extend(rest.iter().zip(&b.heads[1..]).map(|(&slot, h)| {
                let fwd = [&b.f31, &h[0], &b.f61, &h[2]];
                self.rec(device, &b.params, Stage::Dif, &fwd, slot, self.grids.tiles)
            }));
        } else if carry2_folded {
            steps.push(self.rec(
                device,
                &b.params,
                Stage::LoadCarry,
                &[words, &b.carries, &b.flag, &b.f31, &b.f61],
                self.dft_carry_slot,
                self.grids.dft_carry,
            ));
            steps.extend(self.head(device, b, &b.f31, &b.f61));
        } else {
            steps.extend(self.load(device, b, words, &b.f31, &b.f61));
            steps.extend(self.head(device, b, &b.f31, &b.f61));
        }
        let tail = [
            &b.f31,
            &b.tables[0],
            &b.tables[1],
            &b.f61,
            &b.tables[2],
            &b.tables[3],
        ];
        steps.push(self.rec(
            device,
            &b.params,
            Stage::Tail,
            &tail,
            self.tail_slot,
            self.grids.blocks,
        ));
        if !carry2_folded {
            steps.extend(self.finish(device, b, words));
            (steps, Vec::new())
        } else {
            steps.extend(self.inverse(device, b, words));
            (steps, vec![self.carry2(device, b, words)])
        }
    }

    /// `dst <- dst src`: `src` loaded and forward-transformed into `g31`, `g61` (the passes, then
    /// `TailFwd`), `dst` loaded into `f31`, `f61` and transformed, `TailMul` against `g`, then
    /// [`Plan::finish`] into `dst`.
    fn product(
        &self,
        device: &wgpu::Device,
        b: &Buffers,
        dst: &wgpu::Buffer,
        src: &wgpu::Buffer,
        g31: &wgpu::Buffer,
        g61: &wgpu::Buffer,
    ) -> Vec<Recorded> {
        let mut steps = self.load(device, b, src, g31, g61);
        steps.extend(self.head(device, b, g31, g61));
        steps.push(self.rec(
            device,
            &b.params,
            Stage::TailFwd,
            &[g31, &b.tables[0], g61, &b.tables[2]],
            self.tail_slot,
            self.grids.blocks,
        ));
        steps.extend(self.load(device, b, dst, &b.f31, &b.f61));
        steps.extend(self.head(device, b, &b.f31, &b.f61));
        let tail = [
            &b.f31,
            &b.tables[0],
            &b.tables[1],
            &b.f61,
            &b.tables[2],
            &b.tables[3],
            g31,
            g61,
        ];
        steps.push(self.rec(
            device,
            &b.params,
            Stage::TailMul,
            &tail,
            self.tail_slot,
            self.grids.blocks,
        ));
        steps.extend(self.finish(device, b, dst));
        steps
    }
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
    /// An engine for `2^p - 1`, its transform chosen by [`Ibdwt::fastest`], its twiddle tables uploaded,
    /// its stages in the faster form the device runs ([`Int64Mode::for_caps`]: native 64-bit integers
    /// where the device has `SHADER_INT64`, emulated ones otherwise, as in every browser).
    pub async fn new_async(gpu: &Gpu, p: u32) -> Result<MersenneEngine, String> {
        Self::new_in_async(gpu, p, Int64Mode::for_caps(gpu.caps())).await
    }

    /// [`MersenneEngine::new_async`] with the stages in `mode`. An error when the device cannot run
    /// it ([`Int64Mode::Native`] without `SHADER_INT64`).
    pub async fn new_in_async(
        gpu: &Gpu,
        p: u32,
        mode: Int64Mode,
    ) -> Result<MersenneEngine, String> {
        let missing = gpu.caps().missing(requires(mode));
        if !missing.is_empty() {
            return Err(format!(
                "the Mersenne engine in {} needs {}, which the adapter lacks",
                mode.name(),
                missing.join(" and ")
            ));
        }
        Self::with_ibdwt_in_async(gpu, Ibdwt::fastest(p)?, mode).await
    }

    /// An engine for the transform `t`, of one row (a power of two, as [`MersenneEngine::new_async`]
    /// makes) or three (`3 * 2^k` words, [`Ibdwt::with_rows`], [`Ibdwt::shortest`]), in the stages' form
    /// for the device ([`Int64Mode::for_caps`]).
    pub async fn with_ibdwt_async(gpu: &Gpu, t: Ibdwt) -> Result<MersenneEngine, String> {
        Self::with_ibdwt_in_async(gpu, t, Int64Mode::for_caps(gpu.caps())).await
    }

    /// [`MersenneEngine::with_ibdwt_async`] with the stages in `mode`. An error when the device cannot
    /// run it, or has too small limits for `t`.
    pub async fn with_ibdwt_in_async(
        gpu: &Gpu,
        t: Ibdwt,
        mode: Int64Mode,
    ) -> Result<MersenneEngine, String> {
        let missing = gpu.caps().missing(requires(mode));
        if !missing.is_empty() {
            return Err(format!(
                "the Mersenne engine in {} needs {}, which the adapter lacks",
                mode.name(),
                missing.join(" and ")
            ));
        }
        check_limits(&gpu.device.limits(), &t)?;
        gpu.check_health()?;
        Self::build(gpu, t, mode).await.map_err(|e| gpu.explain(e))
    }

    /// How the stages do their 64-bit arithmetic.
    pub fn int64_mode(&self) -> Int64Mode {
        self.mode
    }

    async fn build(gpu: &Gpu, t: Ibdwt, mode: Int64Mode) -> Result<MersenneEngine, String> {
        let (device, queue) = (&gpu.device, &gpu.queue);
        let rows = t.rows();
        let (n, log2n, log2m) = (t.n(), t.log2n(), t.log2_points());
        // `points` is all the rows' points, `2^log2m` in each ([`Ibdwt::row_points`]).
        let points = t.points();
        let row_points = t.row_points();
        let chunks = n.div_ceil(CARRY_CHUNK);
        let passes = head_passes(log2m);
        // DifLoad settles whole chunks of the tile; every length with head passes is a multiple.
        if !passes.is_empty() && !n.is_multiple_of(CARRY_CHUNK) {
            return Err(format!(
                "internal: {n} words with head passes is not a multiple of {CARRY_CHUNK}"
            ));
        }
        let mut programs = Vec::new();
        // Without head passes (up to 2^11 words) the head stages never run: don't compile them.
        let head_stage = |s: Stage| {
            matches!(
                s,
                Stage::Dif
                    | Stage::DifLoad
                    | Stage::DifLoad24
                    | Stage::Dit
                    | Stage::DitCarry
                    | Stage::DitCarry24
            )
        };
        // Three rows run the passes one at a time: the 3-point DFT does not commute with them (its
        // weights depend on the point's place in the row), so `DifLoad` (the load is `Load`'s, with the
        // forward DFT) and `DitCarry` (`Dft3` comes before `Carry1`) are not used.
        let dit_carry = if passes.is_empty() || rows != 1 {
            None
        } else {
            two_field_pass(&device.limits(), t.points() as u64 >> TAIL_LOG2B)
        };
        let dif_load = dif_load_pass(&device.limits(), t.points() as u64 >> TAIL_LOG2B);
        let dft_carry = rows == 3 && (1u64 << log2n) >= u64::from(DFT3_CARRY_WORDS);
        let unused = |s: Stage| {
            (matches!(s, Stage::Dft3) && (rows == 1 || dft_carry))
                || (matches!(s, Stage::Dft3Carry | Stage::LoadCarry) && !dft_carry)
                || (s == Stage::Carry1 && dft_carry)
                || (rows != 1 && matches!(s, Stage::DifLoad | Stage::DifLoad24))
                || (passes.is_empty() && head_stage(s))
                || (matches!(s, Stage::DifLoad | Stage::DifLoad24) && s != dif_load)
                || (matches!(s, Stage::DitCarry | Stage::DitCarry24) && Some(s) != dit_carry)
        };
        for stage in Stage::ALL.into_iter().filter(|&s| !unused(s)) {
            programs.push((
                stage,
                Program::compile_with_async(
                    gpu,
                    stage.name(),
                    stage.source_rows(mode, t.word_width(), rows),
                    !stage.writes_workgroup_memory_first(),
                )
                .await?,
            ));
        }

        // Parameter blocks, packed at the device's uniform alignment: one for `count = n` (the load),
        // one per head pass (`count` = tiles per field, `log2h` = the pass's lowest stage `lo`, `m` its
        // stages), one for the tails (`count` = workgroups per field, one per pair of blocks,
        // `log2h` = the block's `log2b`), one for the chunks. `lp` = log2 of the points in each.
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
                log2m,
                0,
                0,
            ]);
            param_words.resize(param_words.len().div_ceil(stride) * stride, 0);
            (offset, PARAM_BYTES)
        };
        // One invocation a word, or with three rows (`Load` has the forward 3-point DFT) a word of a
        // row, for the word of each.
        let full_slot = slot(n / rows as usize, 0, 0);
        // The inverse 3-point DFT across the rows: a word of a row in each field.
        let dft_slot = slot(2 * n / rows as usize, 0, 0);
        // The same, and carry pass 1, a workgroup a DFT3_CARRY_WORDS words of each row.
        let dft_groups = if dft_carry {
            (1usize << log2n) / DFT3_CARRY_WORDS as usize
        } else {
            0
        };
        let dft_carry_slot = slot(dft_groups, 0, 0);
        let pass_slots: Vec<(u64, u64)> = passes
            .iter()
            .map(|&(lo, m)| slot(points >> TAIL_LOG2B, lo, m))
            .collect();
        let log2b = tail_log2b(log2m);
        // One workgroup per block and its mirror; one for the single block when there is one.
        // (and the same for each row)
        let tail_groups = rows as usize * (row_points >> log2b).div_ceil(2);
        let tail_slot = slot(tail_groups, log2b, 0);
        let chunk_slot = slot(chunks, 0, 0);
        // The first pass multiplies out the twiddles `a^2` and `a^3` of its radix-4 groups from the
        // lengths where that beats reading them (`Stage::DitCarry24`; `Stage::DifLoad24` always does).
        if let Some(&(first, _)) = pass_slots.first()
            && log2m >= DERIVE_POWERS_MIN_LOG2M
        {
            param_words[first as usize / 4 + 11] = 1;
        }

        // Millions of sequential multiplies on this thread at the largest lengths: fine natively; in a
        // browser this blocks the page for a moment at large `p`.
        let (t31, t61) = (t.twiddles(M31), t.twiddles(M61));
        let storage = wgpu::BufferUsages::STORAGE;
        let (n64, points64) = (n as u64, points as u64);
        let word_bytes = t.word_width().bytes();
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
            // Negation in each field, for the tail table's entries past the half turn.
            let neg = |m: u64| move |(re, im): Complex| ((m - re) % m, (m - im) % m);
            let (n31, n61) = (neg(M31.m()), neg(M61.m()));
            let tables = [
                upload(
                    "tw31 forward",
                    bytemuck::cast_slice(&flatten32(&tail_twiddles(&t31.forward, log2m, n31))),
                    storage,
                ),
                upload(
                    "tw31 inverse",
                    bytemuck::cast_slice(&flatten32(&tail_twiddles(&t31.inverse, log2m, n31))),
                    storage,
                ),
                upload(
                    "tw61 forward",
                    bytemuck::cast_slice(&flatten64(&tail_twiddles(&t61.forward, log2m, n61))),
                    storage,
                ),
                upload(
                    "tw61 inverse",
                    bytemuck::cast_slice(&flatten64(&tail_twiddles(&t61.inverse, log2m, n61))),
                    storage,
                ),
            ];
            let heads = passes
                .iter()
                .enumerate()
                .map(|(i, &(lo, m))| {
                    if i == 0 {
                        return tables.clone();
                    }
                    let f31 = flatten32(&head_twiddles(&t31.forward, log2m, lo, m));
                    let i31 = flatten32(&head_twiddles(&t31.inverse, log2m, lo, m));
                    let f61 = flatten64(&head_twiddles(&t61.forward, log2m, lo, m));
                    let i61 = flatten64(&head_twiddles(&t61.inverse, log2m, lo, m));
                    [
                        upload("head tw31 forward", bytemuck::cast_slice(&f31), storage),
                        upload("head tw31 inverse", bytemuck::cast_slice(&i31), storage),
                        upload("head tw61 forward", bytemuck::cast_slice(&f61), storage),
                        upload("head tw61 inverse", bytemuck::cast_slice(&i61), storage),
                    ]
                })
                .collect();
            Buffers {
                params: upload(
                    "mersenne params",
                    bytemuck::cast_slice(&param_words),
                    wgpu::BufferUsages::UNIFORM,
                ),
                words: make(
                    "mersenne words",
                    word_bytes * n64,
                    storage | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                ),
                f31: make("mersenne f31", 8 * points64, storage),
                f61: make("mersenne f61", 16 * points64, storage),
                tables,
                heads,
                carries: make(
                    "mersenne carries",
                    8 * chunks as u64,
                    storage | wgpu::BufferUsages::COPY_DST,
                ),
                flag: make(
                    "mersenne flag",
                    4,
                    storage | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                ),
                staging_words: make(
                    "mersenne words staging",
                    word_bytes * n64,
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

        // Every dispatch binds its buffers in exactly `Stage::bindings()` order (see `Plan`). The
        // workgroup-memory stages: one workgroup per tile or block and field. The forward passes run
        // top stages first, the inverse passes in reverse; the stages of half-size below 2^log2b run
        // inside the tail.
        let plan = Plan {
            programs,
            rows,
            dit_carry,
            dif_load,
            full_slot,
            dft_slot,
            dft_carry,
            dft_carry_slot,
            pass_slots,
            tail_slot,
            chunk_slot,
            grids: Grids {
                full: grid(n64 / u64::from(rows)),
                dft: grid(2 * n64 / u64::from(rows)),
                dft_carry: {
                    let groups = (dft_groups as u64).max(1);
                    let x = groups.min(65_535);
                    (x as u32, groups.div_ceil(x) as u32)
                },
                tiles: grid(((2 * points64) >> TAIL_LOG2B) * u64::from(WORKGROUP)),
                tiles_once: grid((points64 >> TAIL_LOG2B) * u64::from(WORKGROUP)),
                // One workgroup a tail group and field, whatever the tails' own size
                // (`TAIL_WORKGROUP`): `grid` counts workgroups of `WORKGROUP`.
                blocks: grid(2 * tail_groups as u64 * u64::from(WORKGROUP)),
                per_chunk: grid(chunks as u64),
            },
        };
        let (iteration, settle) = guarded(device, "mersenne engine bind groups", || {
            plan.squaring(device, &b, &b.words)
        })
        .await?;

        Ok(MersenneEngine {
            device: device.clone(),
            t,
            b,
            iteration,
            settle,
            plan,
            check: None,
            mode,
            failed: false,
        })
    }

    /// Allocates the Gerbicz-Li state (three more word vectors and one more pair of field vectors:
    /// about 24 bytes a word more) and records the dispatches the check uses. Needed by
    /// [`MersenneEngine::set_check`], [`MersenneEngine::mul_check_async`],
    /// [`MersenneEngine::verify_async`] and [`prp3_checked_async`]. Does nothing if already enabled.
    pub async fn enable_check_async(&mut self, gpu: &Gpu) -> Result<(), String> {
        self.usable(gpu)?;
        if self.check.is_some() {
            return Ok(());
        }
        gpu.check_health()?;
        let out = self.build_check(gpu).await;
        match out {
            Ok(check) => {
                self.check = Some(check);
                Ok(())
            }
            Err(e) => {
                self.failed = true;
                Err(gpu.explain(e))
            }
        }
    }

    async fn build_check(&self, gpu: &Gpu) -> Result<Check, String> {
        let device = &gpu.device;
        let points64 = self.t.points() as u64;
        let three = self.encode(&self.t.to_words(&BigUint::from(3u32)));
        let bytes = self.word_bytes();
        let words_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let (check, aux, three, g31, g61) = guarded(device, "mersenne check buffers", || {
            let make = |label: &str, bytes: u64, usage: wgpu::BufferUsages| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: bytes,
                    usage,
                    mapped_at_creation: false,
                })
            };
            let three_buf = make("mersenne three", bytes, words_usage);
            gpu.queue.write_buffer(&three_buf, 0, &three);
            (
                make("mersenne check", bytes, words_usage),
                make("mersenne check aux", bytes, words_usage),
                three_buf,
                make("mersenne g31", 8 * points64, wgpu::BufferUsages::STORAGE),
                make("mersenne g61", 16 * points64, wgpu::BufferUsages::STORAGE),
            )
        })
        .await?;
        let (plan, b) = (&self.plan, &self.b);
        let ((square_aux, settle_aux), mul_check, mul_aux_three) =
            guarded(device, "mersenne check bind groups", || {
                (
                    plan.squaring(device, b, &aux),
                    plan.product(device, b, &check, &b.words, &g31, &g61),
                    plan.product(device, b, &aux, &three, &g31, &g61),
                )
            })
            .await?;
        Ok(Check {
            check,
            aux,
            _three: three,
            _g31: g31,
            _g61: g61,
            square_aux,
            settle_aux,
            mul_check,
            mul_aux_three,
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
    /// clears the carry flag (and the pending carries, which every finished run leaves zero anyway).
    pub fn set_words(&mut self, gpu: &Gpu, words: &[i64]) -> Result<(), String> {
        self.usable(gpu)?;
        self.balanced(words)?;
        gpu.queue
            .write_buffer(&self.b.words, 0, &self.encode(words));
        let carries = vec![0u8; self.b.carries.size() as usize];
        gpu.queue.write_buffer(&self.b.carries, 0, &carries);
        gpu.queue
            .write_buffer(&self.b.flag, 0, bytemuck::cast_slice(&[0u32]));
        Ok(())
    }

    /// Test only: replaces the pending carries (one per chunk of [`CARRY_CHUNK`] words; zero after
    /// every finished run) with `carries`, so the next squaring's first pass takes them in. A carry
    /// of 1 into a chunk of words at the top of their range runs past the chunk and must set the
    /// carry flag.
    #[doc(hidden)]
    #[cfg(feature = "fault-injection")]
    pub fn inject_carries(&mut self, gpu: &Gpu, carries: &[i64]) -> Result<(), String> {
        self.usable(gpu)?;
        let chunks = self.t.n().div_ceil(CARRY_CHUNK);
        if carries.len() != chunks {
            return Err(format!("{} carries for {chunks} chunks", carries.len()));
        }
        // Both forms store a carry as eight little-endian bytes (`i64`, or `vec2<u32>` low first).
        let bytes: Vec<u8> = carries.iter().flat_map(|c| c.to_le_bytes()).collect();
        gpu.queue.write_buffer(&self.b.carries, 0, &bytes);
        Ok(())
    }

    /// Test only: with `on`, [`Stage::DitCarry24`] settles every chunk's carry pass 1 in its rounds,
    /// one invocation at a time, as it does where its speculation on the carries fails (see
    /// `kernel::mersenne`'s `parallel_carry`). Errs when the plan has no `DitCarry24`.
    #[doc(hidden)]
    #[cfg(feature = "fault-injection")]
    pub fn force_carry_rounds(&mut self, gpu: &Gpu, on: bool) -> Result<(), String> {
        self.usable(gpu)?;
        match (self.plan.dit_carry, self.plan.pass_slots.first()) {
            (Some(Stage::DitCarry24), Some(&(slot, _))) => {
                // The slot's `rounds` (word 10 of `P`).
                gpu.queue.write_buffer(
                    &self.b.params,
                    slot + 40,
                    bytemuck::cast_slice(&[u32::from(on)]),
                );
                Ok(())
            }
            _ => Err("the plan has no DitCarry24".into()),
        }
    }

    /// Squares the state `iterations` times. Submits batches of at most `BATCH_WORDS` / n squarings
    /// and at most 2^14 dispatches (4 to 6 a squaring, see the module docs), at least one squaring,
    /// and keeps one batch queued behind the one running (it waits for a batch only after submitting
    /// the next), so the GPU does not idle between batches, no submission runs long and a failure
    /// surfaces within a batch.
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
        self.run_steps(gpu, &self.iteration, &self.settle, iterations)
            .await
    }

    /// Replays `steps` `times` times: batches of at most `BATCH_WORDS` / n repetitions and
    /// [`DISPATCH_BUDGET`] dispatches (at least one repetition), each batch ending with `settle`,
    /// each waited for after the next is submitted (and the last one at the end). So the words are
    /// settled and the carries zero after every batch, and at the end of the run.
    async fn run_steps(
        &self,
        gpu: &Gpu,
        steps: &[Recorded],
        settle: &[Recorded],
        times: u64,
    ) -> Result<(), String> {
        let per = steps.len() as u64;
        let batch = (BATCH_WORDS / self.t.n() as u64)
            .min(DISPATCH_BUDGET.saturating_sub(settle.len() as u64) / per)
            .max(1);
        let mut done = 0;
        let mut running = None;
        while done < times {
            let count = batch.min(times - done);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                for step in (0..count).flat_map(|_| steps).chain(settle) {
                    pass.set_pipeline(&step.pipeline);
                    pass.set_bind_group(0, &step.group, &[]);
                    pass.dispatch_workgroups(step.grid.0, step.grid.1, 1);
                }
            }
            let submitted = gpu.submit_tracked(enc.finish());
            if let Some(before) = running.replace(submitted) {
                gpu.wait_submitted_async(before).await?;
                gpu.check_health()?;
            }
            done += count;
        }
        if let Some(last) = running {
            gpu.wait_submitted_async(last).await?;
            gpu.check_health()?;
        }
        Ok(())
    }

    /// Squares the state `iterations` times, as [`MersenneEngine::square_async`] does, with each
    /// dispatch in a compute pass of its own that writes a GPU timestamp at its start and its end;
    /// returns the mean GPU time of each dispatch of a squaring and of the settle that ends a batch
    /// ([`StageTimes`]). For finding where a squaring spends its
    /// time: the separate passes can cost what dispatches in one pass do not, so the times need not
    /// add up to what `square_async` takes, and a browser may round timestamps coarsely.
    ///
    /// Needs a device with `wgpu::Features::TIMESTAMP_QUERY`, which [`Gpu::open`] does not request;
    /// without it, or with `iterations == 0`, an error, and the engine stays usable. So does a device
    /// that writes no timestamps (the squarings are done, the words settled); a device error fails
    /// the engine, as in `square_async`.
    pub async fn stage_times_async(
        &mut self,
        gpu: &Gpu,
        iterations: u64,
    ) -> Result<StageTimes, String> {
        if !gpu
            .device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            return Err("stage timing needs a device with wgpu::Features::TIMESTAMP_QUERY".into());
        }
        if iterations == 0 {
            return Err("stage timing needs at least one squaring".into());
        }
        self.guard(gpu, async |e: &Self| e.time_steps(gpu, iterations).await)
            .await?
    }

    /// [`MersenneEngine::stage_times_async`] after its checks: batches as [`MersenneEngine::run_steps`]
    /// makes them, but of at most [`TIMED_PASSES`] passes, each read back after its wait. The inner
    /// `Err`: the device wrote no timestamps, which leaves the engine usable.
    async fn time_steps(
        &self,
        gpu: &Gpu,
        times: u64,
    ) -> Result<Result<StageTimes, String>, String> {
        let (steps, settle) = (&self.iteration, &self.settle);
        let per = steps.len() as u64;
        let batch = ((1u64 << 23) / self.t.n() as u64)
            .min(TIMED_PASSES.saturating_sub(settle.len() as u64) / per)
            .max(1);
        let slots = batch.min(times) * per + settle.len() as u64;
        let set = gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("mersenne stage times"),
            ty: wgpu::QueryType::Timestamp,
            count: 2 * slots as u32,
        });
        let bytes = 16 * slots;
        let buffer = |label, usage| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes,
                usage,
                mapped_at_creation: false,
            })
        };
        let resolved = buffer(
            "mersenne stage times",
            wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        );
        let staging = buffer(
            "mersenne stage times staging",
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        // Ticks summed per dispatch of a squaring, then per dispatch of the settle.
        let mut ticks = vec![0u64; steps.len() + settle.len()];
        let mut batches = 0u64;
        let mut done = 0;
        while done < times {
            let count = batch.min(times - done);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            let mut used = 0u32;
            for step in (0..count).flat_map(|_| steps).chain(settle) {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(step.stage.name()),
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                        query_set: &set,
                        beginning_of_pass_write_index: Some(used),
                        end_of_pass_write_index: Some(used + 1),
                    }),
                });
                pass.set_pipeline(&step.pipeline);
                pass.set_bind_group(0, &step.group, &[]);
                pass.dispatch_workgroups(step.grid.0, step.grid.1, 1);
                used += 2;
            }
            gpu.queue.submit([enc.finish()]);
            gpu.wait_async().await?;
            gpu.check_health()?;
            // Resolved in a submission of its own, once the batch is done: resolved in the same
            // one, the first timestamps a process wrote read back as zeros on an RX 6700 XT (Vulkan,
            // Windows).
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            enc.resolve_query_set(&set, 0..used, &resolved, 0);
            enc.copy_buffer_to_buffer(&resolved, 0, &staging, 0, 8 * u64::from(used));
            gpu.queue.submit([enc.finish()]);
            gpu.wait_async().await?;
            let raw = gpu.read_back_async(&staging, 8 * u64::from(used)).await?;
            let stamps: Vec<u64> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|[lo, hi]| u64::from(*lo) | (u64::from(*hi) << 32))
                .collect();
            if stamps.iter().all(|&s| s == 0) {
                // The batch ran and settled: the words are right, only the times are missing.
                return Ok(Err("the device wrote no timestamps".into()));
            }
            for (k, [begin, end]) in stamps.as_chunks::<2>().0.iter().enumerate() {
                // Dispatches of the squarings, in order, then the settle's.
                let slot = if (k as u64) < count * per {
                    k % steps.len()
                } else {
                    steps.len() + (k - (count * per) as usize)
                };
                ticks[slot] += end.saturating_sub(*begin);
            }
            done += count;
            batches += 1;
        }
        let nanos_a_tick = f64::from(gpu.queue.get_timestamp_period());
        let time = |s: &Recorded, t: u64, runs: u64| StageTime {
            stage: s.stage,
            workgroups: u64::from(s.grid.0) * u64::from(s.grid.1),
            micros: t as f64 * nanos_a_tick / 1000.0 / runs as f64,
        };
        let (a, b) = ticks.split_at(steps.len());
        Ok(Ok(StageTimes {
            squaring: steps
                .iter()
                .zip(a)
                .map(|(s, &t)| time(s, t, times))
                .collect(),
            settle: settle
                .iter()
                .zip(b)
                .map(|(s, &t)| time(s, t, batches))
                .collect(),
        }))
    }

    /// Runs `f` if the engine is usable and the device healthy; any error marks the engine failed.
    async fn guard<T>(
        &mut self,
        gpu: &Gpu,
        f: impl AsyncFnOnce(&Self) -> Result<T, String>,
    ) -> Result<T, String> {
        self.usable(gpu)?;
        let out = match gpu.check_health() {
            Ok(()) => f(self).await,
            Err(e) => Err(e),
        };
        if out.is_err() {
            self.failed = true;
        }
        out.map_err(|e| gpu.explain(e))
    }

    fn check_state(&self) -> Result<&Check, String> {
        self.check.as_ref().ok_or_else(|| {
            "the Gerbicz-Li state is not enabled; call MersenneEngine::enable_check_async"
                .to_string()
        })
    }

    /// Reads the words back. `Err` (and the engine refuses further work) if a carry ran past its
    /// chunk since the last [`MersenneEngine::set_words`].
    pub async fn words_async(&mut self, gpu: &Gpu) -> Result<Vec<i64>, String> {
        self.guard(gpu, async |e| e.read_flagged(gpu, &e.b.words).await)
            .await
    }

    /// Reads the check product `D` back. As [`MersenneEngine::words_async`]. Needs
    /// [`MersenneEngine::enable_check_async`] (refused without it; the engine stays usable).
    pub async fn check_words_async(&mut self, gpu: &Gpu) -> Result<Vec<i64>, String> {
        self.check_state()?;
        self.guard(gpu, async |e| {
            e.read_flagged(gpu, &e.check_state()?.check).await
        })
        .await
    }

    /// The state and whether the carry flag is set, without treating the flag as an error (for
    /// [`prp3_checked_async`], which rolls back instead).
    async fn state_flagged_async(&mut self, gpu: &Gpu) -> Result<(Vec<i64>, bool), String> {
        self.guard(gpu, async |e| e.read(gpu, &e.b.words).await)
            .await
    }

    /// [`MersenneEngine::read`], with a set carry flag as an error.
    async fn read_flagged(&self, gpu: &Gpu, buffer: &wgpu::Buffer) -> Result<Vec<i64>, String> {
        let (words, flag) = self.read(gpu, buffer).await?;
        if flag {
            return Err(
                "a carry ran past the end of its chunk; the state is no longer trustworthy"
                    .to_string(),
            );
        }
        Ok(words)
    }

    /// The words of `buffer` (one of the engine's word vectors) and whether the carry flag is set.
    async fn read(&self, gpu: &Gpu, buffer: &wgpu::Buffer) -> Result<(Vec<i64>, bool), String> {
        let bytes = self.word_bytes();
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buffer, 0, &self.b.staging_words, 0, bytes);
        enc.copy_buffer_to_buffer(&self.b.flag, 0, &self.b.staging_flag, 0, 4);
        gpu.queue.submit([enc.finish()]);
        let words = gpu.read_back_async(&self.b.staging_words, bytes).await?;
        let flag = gpu.read_back_async(&self.b.staging_flag, 4).await?;
        Ok((self.decode(&words), flag[0] != 0))
    }

    /// Bytes of one word vector on the GPU: `n` words of [`Ibdwt::word_width`].
    fn word_bytes(&self) -> u64 {
        self.t.word_width().bytes() * self.t.n() as u64
    }

    /// Balanced words in the GPU's layout ([`WordWidth::encode`]).
    fn encode(&self, words: &[i64]) -> Vec<u8> {
        self.t.word_width().encode(words)
    }

    /// [`MersenneEngine::encode`] undone, from the `u32`s read back.
    fn decode(&self, raw: &[u32]) -> Vec<i64> {
        self.t.word_width().decode(raw)
    }

    /// An error unless `words` are `n` balanced words of this transform.
    fn balanced(&self, words: &[i64]) -> Result<(), String> {
        if words.len() != self.t.n() {
            return Err(format!(
                "this engine holds {} words, not {}",
                self.t.n(),
                words.len()
            ));
        }
        for (j, &w) in words.iter().enumerate() {
            let half = 1i64 << (self.t.bits(j) - 1);
            if !(-half..half).contains(&w) {
                return Err(format!(
                    "word {j} is {w}, outside the balanced range {}..{half} of its {} bits",
                    -half,
                    self.t.bits(j)
                ));
            }
        }
        Ok(())
    }

    /// Replaces the check product `D` with `words` (balanced, as for
    /// [`MersenneEngine::set_words`]). Leaves the carry flag alone: the state shares it, so clearing
    /// it here would hide a carry the state overflowed; [`MersenneEngine::set_words`] clears it.
    /// Needs [`MersenneEngine::enable_check_async`].
    pub fn set_check(&mut self, gpu: &Gpu, words: &[i64]) -> Result<(), String> {
        self.usable(gpu)?;
        self.balanced(words)?;
        let data = self.encode(words);
        gpu.queue.write_buffer(&self.check_state()?.check, 0, &data);
        Ok(())
    }

    /// `D <- D x mod 2^p - 1`: the check product times the state. Needs
    /// [`MersenneEngine::enable_check_async`] (refused without it; the engine stays usable).
    pub async fn mul_check_async(&mut self, gpu: &Gpu) -> Result<(), String> {
        self.check_state()?;
        self.guard(gpu, async |e| {
            e.run_steps(gpu, &e.check_state()?.mul_check, &[], 1).await
        })
        .await
    }

    /// One Gerbicz-Li verification over the last `block` squarings: with `D` the check product
    /// before this call and `x` the state, computes `3 D^(2^block)` in a scratch vector, then
    /// `D <- D x`, and returns whether the two agree modulo `2^p - 1` (and no carry ran past its
    /// chunk since the flag was last cleared). When `x` is `block` squarings past the last value
    /// multiplied into `D`, and `D` is the product of every `block`-th value from the start `3`, the
    /// two agree exactly when no error crept into the state or `D` (with overwhelming probability).
    /// A `D x` of zero fails too: both are powers of 3, and none is zero modulo `2^p - 1` (`p` above 2),
    /// but vectors that lost their contents are, and would agree. A mismatch leaves the engine usable;
    /// the caller rolls back. Needs [`MersenneEngine::enable_check_async`] (refused without it; the
    /// engine stays usable).
    pub async fn verify_async(&mut self, gpu: &Gpu, block: u64) -> Result<bool, String> {
        self.check_state()?;
        self.guard(gpu, async |e| {
            let c = e.check_state()?;
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&c.check, 0, &c.aux, 0, e.word_bytes());
            gpu.queue.submit([enc.finish()]);
            e.run_steps(gpu, &c.square_aux, &c.settle_aux, block)
                .await?;
            e.run_steps(gpu, &c.mul_aux_three, &[], 1).await?;
            e.run_steps(gpu, &c.mul_check, &[], 1).await?;
            let (aux, flag_a) = e.read(gpu, &c.aux).await?;
            let (check, flag_c) = e.read(gpu, &c.check).await?;
            let check = e.t.value(&check);
            Ok(!flag_a && !flag_c && check != BigUint::ZERO && e.t.value(&aux) == check)
        })
        .await
    }

    /// The state and the check product after a verification passed, each read twice: `None` when two
    /// reads disagree or the carry flag is set, so a bad read is not kept as a verified state.
    async fn verified_state_async(
        &mut self,
        gpu: &Gpu,
    ) -> Result<Option<(Vec<i64>, Vec<i64>)>, String> {
        self.guard(gpu, async |e| {
            let d = &e.check_state()?.check;
            let first = (e.read(gpu, &e.b.words).await?, e.read(gpu, d).await?);
            let second = (e.read(gpu, &e.b.words).await?, e.read(gpu, d).await?);
            if first != second {
                return Ok(None);
            }
            let ((x, flag_x), (d, flag_d)) = first;
            Ok((!flag_x && !flag_d).then_some((x, d)))
        })
        .await
    }
}

/// `3^(2^p) mod 2^p - 1` on the GPU: 9 when `2^p - 1` is a probable prime. Reads the words back every
/// [`CHECKPOINT`] squarings (checking the carry flag) and calls `progress(done, p)` there. No
/// Gerbicz-Li check: the carry flag is the only error detection, so a wrong result that keeps every
/// carry in range goes unnoticed. [`prp3_checked_async`] adds the check.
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

/// How [`prp3_checked_async`] checks its work.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckOptions {
    /// Squarings per Gerbicz-Li block: the state is multiplied into the check product after every
    /// `block` squarings (one multiply, about two squarings' work). At least 1.
    pub block: u32,
    /// Blocks between two verifications. A verification costs `block` squarings and two multiplies,
    /// and a failed one rolls back to the previous verified state, so this bounds the work lost to an
    /// error at about `block * blocks_per_verify` squarings. At least 1. The run also verifies after
    /// its second block (to catch a bad device early) and after its last.
    pub blocks_per_verify: u32,
    /// Failed verifications in a row before the run gives up with an error (a fault that keeps
    /// coming back, rather than a transient one).
    pub max_consecutive_errors: u32,
    /// The form of the engine's stages: `None` (the default) for the device's faster one
    /// ([`MersenneEngine::new_async`]), or a given one ([`MersenneEngine::new_in_async`]).
    pub int64: Option<Int64Mode>,
    /// Test only: corruptions to inject, in order of their `iteration`.
    #[cfg(feature = "fault-injection")]
    pub faults: Vec<Fault>,
}

impl Default for CheckOptions {
    /// Blocks of 1,000 squarings, a verification every 1,000 blocks (a million squarings), giving up
    /// after 3 failures in a row: about 0.3% more work than an unchecked run.
    fn default() -> CheckOptions {
        CheckOptions {
            block: 1000,
            blocks_per_verify: 1000,
            max_consecutive_errors: 3,
            int64: None,
            #[cfg(feature = "fault-injection")]
            faults: Vec::new(),
        }
    }
}

/// Test only: one corruption for [`prp3_checked_async`] to inject.
#[cfg(feature = "fault-injection")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fault {
    /// Applied at the end of the block that contains this squaring (`start < iteration <= end`), before
    /// that boundary's check update, when it is the next fault in the list. Each fault fires once; a
    /// rollback does not re-arm it, but the next fault (with the same iteration, say) fires when the
    /// redone work crosses that block again. A fault whose block the run never crosses again (an
    /// earlier one, or iteration 0) never fires, and holds back those after it.
    pub iteration: u64,
    /// What to corrupt.
    pub target: FaultTarget,
}

/// Test only: what a [`Fault`] corrupts (word 0, by flipping its lowest bit).
#[cfg(feature = "fault-injection")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultTarget {
    /// The state `x`.
    State,
    /// The check product `D`.
    Check,
}

/// What [`prp3_checked_async`] found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Prp3Report {
    /// `3^(2^p) mod 2^p - 1`: 9 when `2^p - 1` is a probable prime.
    pub residue: BigUint,
    /// Verifications that passed, those before a [`Checkpoint`] the run resumed from included.
    pub verifications: u64,
    /// Verifications that failed (each followed by a rollback to the last verified state), and
    /// reads that disagreed; those before a [`Checkpoint`] the run resumed from included.
    pub errors: u32,
}

/// Where a checked run is, for the hook of [`prp3_run_async`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Progress {
    /// Squarings done in the whole test, at most `total`. A failed verification takes it back.
    pub done: u64,
    /// Squarings in the whole test: `p`.
    pub total: u64,
    /// Squarings that were done when this call started: 0, or [`Checkpoint::iterations`].
    pub started: u64,
    /// Time since this call started, building the engine included when the call built it.
    pub elapsed: Duration,
    /// Verifications passed in the whole test so far.
    pub verifications: u64,
    /// Failed verifications, and reads that disagreed, in the whole test so far.
    pub errors: u32,
}

/// What the hook of [`prp3_run_async`] asks for, weakest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Control {
    /// Go on.
    Continue,
    /// Verify now, hand the caller a [`Checkpoint`] and go on.
    Save,
    /// Verify now and stop with a [`Checkpoint`].
    Stop,
}

/// A rule that stops a run, for the hook of [`prp3_run_async`]. A run stops at the end of a block, so it
/// goes past the rule's target by less than one block.
#[derive(Clone, Debug)]
pub enum StopAt {
    /// After this many squarings of this call (those before the checkpoint it resumed from do not
    /// count).
    Iterations(u64),
    /// Once this call has run this long ([`Progress::elapsed`]).
    Elapsed(Duration),
    /// Once the flag is set, by a signal handler or a stop button.
    Flag(Arc<AtomicBool>),
}

impl StopAt {
    /// Whether the run should stop here.
    pub fn reached(&self, at: &Progress) -> bool {
        match self {
            StopAt::Iterations(n) => at.done.saturating_sub(at.started) >= *n,
            StopAt::Elapsed(d) => at.elapsed >= *d,
            StopAt::Flag(flag) => flag.load(Ordering::Relaxed),
        }
    }

    /// [`Control::Stop`] when any of `rules` is reached, otherwise [`Control::Continue`].
    pub fn any(rules: &[StopAt], at: &Progress) -> Control {
        if rules.iter().any(|r| r.reached(at)) {
            Control::Stop
        } else {
            Control::Continue
        }
    }
}

/// How a run of [`prp3_run_async`] ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Prp3Outcome {
    /// The test is complete.
    Finished(Prp3Report),
    /// The hook stopped it here.
    Stopped(Checkpoint),
}

/// A verified point to roll back to: blocks done, the state, the check product.
struct Saved {
    blocks: u64,
    x: Vec<i64>,
    d: Vec<i64>,
}

/// [`prp3_async`] under the Gerbicz-Li error check. With `B = opts.block` and `u_j` the state after
/// `j B` squarings (`u_0 = 3`), the check product is `D_t = u_0 u_1 ... u_t`. Since
/// `u_(j+1) = u_j^(2^B)`, `D_t = 3 D_(t-1)^(2^B)`: every `opts.blocks_per_verify` blocks the run
/// computes both sides on the GPU ([`MersenneEngine::verify_async`]) and compares them. An error in
/// the state or in `D` anywhere since the last verification makes them differ (with overwhelming
/// probability); the run then rolls back to the last verified state and redoes the work. The
/// residue is read (twice, and compared) at `p` squarings, and the run goes on to the next block
/// boundary and verifies there, so the residue it returns has passed a verification.
///
/// `progress(done, p)` is called after every block. `Err` on a device error, after
/// `opts.max_consecutive_errors` failed verifications in a row, or for a zero `block` or
/// `blocks_per_verify`. Needs about 24 bytes a word more device memory than [`prp3_async`].
///
/// This runs to the end; [`prp3_run_async`] is the same test with a way to stop, save and resume it.
pub async fn prp3_checked_async(
    gpu: &Gpu,
    p: u32,
    opts: &CheckOptions,
    progress: impl FnMut(u64, u64),
) -> Result<Prp3Report, String> {
    finished(prp3_run_async(gpu, p, None, opts, to_the_end(progress), |_| {}).await?)
}

/// [`prp3_checked_async`] on an engine you built, for `2^p - 1` with `p` that of its transform
/// ([`MersenneEngine::ibdwt`]): a transform of three rows, say ([`MersenneEngine::with_ibdwt_async`]).
/// `opts.int64` is not read: the engine has its form already.
pub async fn prp3_checked_on_async(
    gpu: &Gpu,
    engine: MersenneEngine,
    opts: &CheckOptions,
    progress: impl FnMut(u64, u64),
) -> Result<Prp3Report, String> {
    finished(prp3_run_on_async(gpu, engine, None, opts, to_the_end(progress), |_| {}).await?)
}

/// The hook that only reports.
fn to_the_end(mut progress: impl FnMut(u64, u64)) -> impl FnMut(&Progress) -> Control {
    move |at| {
        progress(at.done, at.total);
        Control::Continue
    }
}

fn finished(outcome: Prp3Outcome) -> Result<Prp3Report, String> {
    match outcome {
        Prp3Outcome::Finished(report) => Ok(report),
        Prp3Outcome::Stopped(_) => Err("internal: the run stopped without being asked".to_string()),
    }
}

/// [`prp3_checked_async`] that can be stopped, saved and resumed. `from` is the [`Checkpoint`] to
/// continue from, or `None` to start the test.
///
/// `hook` is called after every block of `opts.block` squarings and answers with a [`Control`]
/// ([`StopAt::any`] answers for the usual stop rules). On [`Control::Stop`] and [`Control::Save`] the
/// run verifies at once, which costs about one block of squarings, and only a state that passed goes
/// into a [`Checkpoint`]: for `Stop` it is returned in [`Prp3Outcome::Stopped`], for `Save` it is given
/// to `save` and the run goes on. The library writes no files; `save` can. If that verification fails,
/// the run rolls back as it always does and still owes the stop or the save, which it then settles
/// after the first block it redoes. A stop or save asked for after the last block comes too late: the
/// run is over and returns [`Prp3Outcome::Finished`].
///
/// A resumed run verifies at the end of its first block, before it saves or returns anything, so a
/// checkpoint whose state does not match its check product ends in an `Err` after
/// `opts.max_consecutive_errors` tries. `opts.block` must be the checkpoint's; the other settings may
/// change ([`Checkpoint::options`] gives all of them). The result is that of an uninterrupted run,
/// whichever device, transform or [`Int64Mode`] did each part.
///
/// `Err` as [`prp3_checked_async`], and for a checkpoint of another `p` or block size. An `Err` carries
/// no checkpoint: what a run did since its last save is lost with it (on a lost device, say), so ask
/// for a save every so often in a long run. The same goes for dropping the future.
///
/// ```no_run
/// use megamath::executor::gpu::Gpu;
/// use megamath::executor::gpu::mersenne::{
///     CheckOptions, Checkpoint, Prp3Outcome, StopAt, prp3_run_async,
/// };
/// use std::time::Duration;
///
/// # async fn example(gpu: &Gpu) -> Result<(), String> {
/// let budget = [StopAt::Elapsed(Duration::from_secs(30))];
/// let opts = CheckOptions::default();
/// let mut outcome =
///     prp3_run_async(gpu, 756_839, None, &opts, |at| StopAt::any(&budget, at), |_| {}).await?;
/// while let Prp3Outcome::Stopped(checkpoint) = outcome {
///     let bytes = checkpoint.to_bytes();
///     let from = Checkpoint::from_bytes(&bytes)?;
///     let opts = from.options();
///     outcome = prp3_run_async(
///         gpu,
///         from.p(),
///         Some(&from),
///         &opts,
///         |at| StopAt::any(&budget, at),
///         |_| {},
///     )
///     .await?;
/// }
/// # Ok(())
/// # }
/// ```
pub async fn prp3_run_async(
    gpu: &Gpu,
    p: u32,
    from: Option<&Checkpoint>,
    opts: &CheckOptions,
    hook: impl FnMut(&Progress) -> Control,
    save: impl FnMut(Checkpoint),
) -> Result<Prp3Outcome, String> {
    let began = Instant::now();
    can_run(p, from, opts)?;
    let mode = opts.int64.unwrap_or(Int64Mode::for_caps(gpu.caps()));
    let engine = MersenneEngine::new_in_async(gpu, p, mode).await?;
    run_checked(gpu, engine, from, opts, began, hook, save).await
}

/// [`prp3_run_async`] on an engine you built, as [`prp3_checked_on_async`]. The engine need not have the
/// transform or the [`Int64Mode`] of the one that made the checkpoint.
pub async fn prp3_run_on_async(
    gpu: &Gpu,
    engine: MersenneEngine,
    from: Option<&Checkpoint>,
    opts: &CheckOptions,
    hook: impl FnMut(&Progress) -> Control,
    save: impl FnMut(Checkpoint),
) -> Result<Prp3Outcome, String> {
    can_run(engine.ibdwt().p(), from, opts)?;
    run_checked(gpu, engine, from, opts, Instant::now(), hook, save).await
}

fn can_run(p: u32, from: Option<&Checkpoint>, opts: &CheckOptions) -> Result<(), String> {
    if opts.block == 0 || opts.blocks_per_verify == 0 {
        return Err("block and blocks_per_verify must be at least 1".to_string());
    }
    from.map_or(Ok(()), |c| c.fits(p, opts))
}

/// The run behind [`prp3_run_async`], after [`can_run`].
async fn run_checked(
    gpu: &Gpu,
    mut engine: MersenneEngine,
    from: Option<&Checkpoint>,
    opts: &CheckOptions,
    began: Instant,
    mut hook: impl FnMut(&Progress) -> Control,
    mut save: impl FnMut(Checkpoint),
) -> Result<Prp3Outcome, String> {
    let p = engine.ibdwt().p();
    engine.enable_check_async(gpu).await?;
    let (block, total) = (u64::from(opts.block), u64::from(p));
    let blocks = total.div_ceil(block);
    let mut saved = match from {
        Some(c) => Saved {
            blocks: c.iterations / block,
            x: engine.ibdwt().to_words(&c.residue),
            d: engine.ibdwt().to_words(&c.check),
        },
        None => {
            let three = engine.ibdwt().to_words(&BigUint::from(3u32));
            Saved {
                blocks: 0,
                x: three.clone(),
                d: three,
            }
        }
    };
    let resumed_at = saved.blocks;
    #[cfg(feature = "fault-injection")]
    let mut faults = opts.faults.iter().peekable();
    let (mut verifications, mut errors) = from.map_or((0, 0), |c| (c.verifications, c.errors));
    let mut in_a_row = 0u32;
    let mut wanted = Control::Continue;
    let mut residue: Option<BigUint> = None;
    'restart: loop {
        engine.set_words(gpu, &saved.x)?;
        engine.set_check(gpu, &saved.d)?;
        if saved.blocks * block < total {
            residue = None;
        }
        let mut t = saved.blocks;
        while t < blocks {
            let (start, end) = (t * block, (t + 1) * block);
            if start < total && total <= end {
                engine.square_async(gpu, total - start).await?;
                // A carry past its chunk is an error the check would also catch: roll back, as for
                // two reads that disagree.
                let (first, flag) = engine.state_flagged_async(gpu).await?;
                let (second, _) = engine.state_flagged_async(gpu).await?;
                if flag || first != second {
                    errors = errors.saturating_add(1);
                    in_a_row += 1;
                    if in_a_row >= opts.max_consecutive_errors {
                        return Err(format!(
                            "{in_a_row} errors in a row (the last: the residue read at {total} \
                             squarings was inconsistent); the device is not computing reliably"
                        ));
                    }
                    continue 'restart;
                }
                residue = Some(engine.ibdwt().value(&first));
                engine.square_async(gpu, end - total).await?;
            } else {
                engine.square_async(gpu, block).await?;
            }
            t += 1;
            #[cfg(feature = "fault-injection")]
            if let Some(f) = faults.next_if(|f| start < f.iteration && f.iteration <= end) {
                let words = match f.target {
                    FaultTarget::State => engine.words_async(gpu).await?,
                    FaultTarget::Check => engine.check_words_async(gpu).await?,
                };
                // Flipping the lowest bit keeps a balanced word balanced: the top of the range is odd,
                // the bottom even.
                let mut words = words;
                words[0] ^= 1;
                match f.target {
                    FaultTarget::State => engine.set_words(gpu, &words)?,
                    FaultTarget::Check => engine.set_check(gpu, &words)?,
                }
            }
            wanted = wanted.max(hook(&Progress {
                done: end.min(total),
                total,
                started: resumed_at * block,
                elapsed: began.elapsed(),
                verifications,
                errors,
            }));
            let verify = t == blocks
                || t == 2
                || t.is_multiple_of(u64::from(opts.blocks_per_verify))
                || (from.is_some() && t == resumed_at + 1)
                || wanted != Control::Continue;
            if !verify {
                engine.mul_check_async(gpu).await?;
                continue;
            }
            let passed = engine.verify_async(gpu, block).await?;
            let state = if passed {
                engine.verified_state_async(gpu).await?
            } else {
                None
            };
            if let Some((x, d)) = state {
                verifications = verifications.saturating_add(1);
                in_a_row = 0;
                if wanted != Control::Continue && t < blocks {
                    let checkpoint = Checkpoint {
                        p,
                        iterations: end,
                        block: opts.block,
                        blocks_per_verify: opts.blocks_per_verify,
                        max_consecutive_errors: opts.max_consecutive_errors,
                        errors,
                        verifications,
                        residue: engine.ibdwt().value(&x),
                        check: engine.ibdwt().value(&d),
                    };
                    if wanted == Control::Stop {
                        return Ok(Prp3Outcome::Stopped(checkpoint));
                    }
                    save(checkpoint);
                    wanted = Control::Continue;
                }
                saved = Saved { blocks: t, x, d };
                continue;
            }
            errors = errors.saturating_add(1);
            in_a_row += 1;
            if in_a_row >= opts.max_consecutive_errors {
                let what = if passed {
                    "two reads of the state that disagree"
                } else {
                    "a failed Gerbicz-Li verification"
                };
                let blame = if from.is_some() && saved.blocks == resumed_at {
                    "the checkpoint is damaged or the device is not computing reliably"
                } else {
                    "the device is not computing reliably"
                };
                return Err(format!(
                    "{in_a_row} errors in a row (the last: {what} after {end} squarings); {blame}"
                ));
            }
            continue 'restart;
        }
        let residue = residue.ok_or("internal: the run ended without reading its residue")?;
        return Ok(Prp3Outcome::Finished(Prp3Report {
            residue,
            verifications,
            errors,
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_pass_follows_the_device_limits_and_the_size() {
        let defaults = wgpu::Limits::default();
        let roomy = wgpu::Limits {
            max_compute_workgroup_storage_size: TWO_FIELD_TILE_BYTES,
            max_compute_invocations_per_workgroup: TWO_FIELD_WORKGROUP,
            max_compute_workgroup_size_x: TWO_FIELD_WORKGROUP,
            ..defaults.clone()
        };
        let big = DIF_LOAD24_MIN_TILES;
        assert_eq!(dif_load_pass(&roomy, big), Stage::DifLoad24);
        assert_eq!(dif_load_pass(&roomy, 4 * big), Stage::DifLoad24);
        assert_eq!(dif_load_pass(&roomy, big - 1), Stage::DifLoad);
        assert_eq!(dif_load_pass(&roomy, 2), Stage::DifLoad);
        assert_eq!(dif_load_pass(&defaults, 4 * big), Stage::DifLoad);
        for short in [
            wgpu::Limits {
                max_compute_workgroup_storage_size: TWO_FIELD_TILE_BYTES - 4,
                ..roomy.clone()
            },
            wgpu::Limits {
                max_compute_invocations_per_workgroup: WORKGROUP,
                ..roomy.clone()
            },
            wgpu::Limits {
                max_compute_workgroup_size_x: WORKGROUP,
                ..roomy.clone()
            },
        ] {
            assert_eq!(dif_load_pass(&short, 4 * big), Stage::DifLoad);
        }
    }

    #[test]
    fn the_two_field_pass_follows_the_device_limits_and_the_size() {
        let defaults = wgpu::Limits::default();
        let roomy = wgpu::Limits {
            max_compute_workgroup_storage_size: DIT_CARRY24_BYTES,
            max_compute_invocations_per_workgroup: TWO_FIELD_WORKGROUP,
            max_compute_workgroup_size_x: TWO_FIELD_WORKGROUP,
            ..defaults.clone()
        };
        assert_eq!(two_field_pass(&roomy, 2), Some(Stage::DitCarry24));
        assert_eq!(two_field_pass(&roomy, 2048), Some(Stage::DitCarry24));
        assert_eq!(two_field_pass(&defaults, 64), None);
        assert_eq!(two_field_pass(&defaults, 128), Some(Stage::DitCarry));
        for short in [
            wgpu::Limits {
                max_compute_workgroup_storage_size: DIT_CARRY24_BYTES - 4,
                ..roomy.clone()
            },
            wgpu::Limits {
                max_compute_invocations_per_workgroup: WORKGROUP,
                ..roomy.clone()
            },
            wgpu::Limits {
                max_compute_workgroup_size_x: WORKGROUP,
                ..roomy.clone()
            },
        ] {
            assert_eq!(two_field_pass(&short, 2048), Some(Stage::DitCarry));
        }
    }

    #[test]
    fn the_largest_transform_fits_the_default_limits_and_a_smaller_limit_is_an_error() {
        let t = Ibdwt::with_log2n(500_000_000, 24).expect("2^24 words, a 2^23-point transform");
        assert_eq!(t.log2_points(), 23);
        let defaults = wgpu::Limits::default();
        assert_eq!(check_limits(&defaults, &t), Ok(()));
        let small = wgpu::Limits {
            max_storage_buffer_binding_size: 64 << 20,
            ..defaults
        };
        let err = check_limits(&small, &t).expect_err("128 MiB does not fit 64 MiB");
        assert!(
            err.contains("8388608 points") && err.contains("67108864"),
            "{err}"
        );
    }
}
