//! Where does a Mersenne-engine squaring spend its time? Replays the engine's exact dispatch schedule
//! (same count, order, grids, buffer sizes, batching and waits) with stand-in kernels, next to the
//! real engine:
//!
//! - `real`: the engine itself (`MersenneEngine::square_async`).
//! - `memory`: every dispatch makes the same global-memory reads and writes as the real stage, but
//!   no field arithmetic (values pass through unchanged).
//! - `empty`: same dispatches, grids and bindings, but every thread returns at once.
//! - `tiny`: same dispatches and bindings, one workgroup each: launch and barrier cost only.
//!
//!   cargo run --release -p megamath --example dispatch_probe -- 216091 756839
//!
//! `PROBE_BATCH=N` makes the stand-in schedules submit `N` squarings at a time instead of the
//! engine's batch (`2^23 / n`, at most 16,384 dispatches); the real engine keeps its own.
//! `PROBE_SQUARINGS=N` times `N` squarings a run instead of 5,000 (for the longest transforms).
//!
//! Where the adapter has timestamp queries (`wgpu::Features::TIMESTAMP_QUERY`), it then times every
//! dispatch on the GPU, each in a compute pass of its own: the real engine's
//! (`MersenneEngine::stage_times_async`) next to the `memory` stand-in's, so each stage shows how
//! far it is from its memory floor, and the sum of the stages how much of a squaring falls between
//! the dispatches.
//!
//! The stand-ins use the engine's planar tile layout and its tail twiddle table, so `memory` makes
//! the same accesses as the real stages.
//!
//! An experiment, not a benchmark: one device, medians of a few runs.

#[path = "../tests/common/gpu_env.rs"]
mod gpu_env;

use megamath::arith::mersenne::{CARRY_CHUNK, Ibdwt, WordWidth};
use megamath::executor::gpu::Gpu;
use megamath::executor::gpu::mersenne::{MersenneEngine, StageTime};
use megamath::kernel::mersenne::{
    TAIL_LOG2B, TWO_FIELD_TILE_BYTES, TWO_FIELD_WORKGROUP, WORKGROUP, head_passes, tail_log2b,
};
use num_bigint::BigUint;
use std::time::Instant;

const DISPATCH_BUDGET: u64 = 1 << 14;
/// Squarings a run: `PROBE_SQUARINGS` (a positive integer), or 5,000 when it is unset.
fn squarings() -> u64 {
    match std::env::var("PROBE_SQUARINGS") {
        Err(_) => 5_000,
        Ok(v) => match v.trim().parse::<u64>() {
            Ok(n) if n > 0 => n,
            _ => panic!("PROBE_SQUARINGS={v:?} is not a positive integer"),
        },
    }
}
const REPEATS: usize = 5;

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Memory,
    Empty,
    Tiny,
}

#[derive(Clone, Copy)]
enum Kind {
    Load,
    Head,
    HeadLoad,
    Tail,
    /// `Stage::DitCarry24`: the last inverse pass with carry pass 1 folded in.
    HeadCarry,
    Carry1,
    Carry2,
}

fn grid(threads: u64) -> (u32, u32) {
    let groups = threads.div_ceil(u64::from(WORKGROUP)).max(1);
    let x = groups.min(65_535);
    (x as u32, groups.div_ceil(x) as u32)
}

/// Stand-in WGSL for one stage: the same bindings (types, access) as the real stage, with words of
/// `width` (`i32` or, for wide words, `i64`: the same bytes as the emulated form's `vec2<u32>`).
fn source(kind: Kind, mode: Mode, width: WordWidth) -> String {
    let (wt, to61) = match width {
        WordWidth::Narrow => ("i32", "u64(u32(d))"),
        WordWidth::Medium | WordWidth::Wide => ("i64", "u64(d)"),
    };
    let (decls, body) = match kind {
        Kind::Load => (
            format!(
                "@group(0) @binding(1) var<storage, read> words: array<{wt}>;
@group(0) @binding(2) var<storage, read_write> f31: array<u32>;
@group(0) @binding(3) var<storage, read_write> f61: array<u64>;"
            ),
            format!(
                "    let d = words[i] ^ {wt}(prm.zero);
    f31[i] = u32(d);
    f61[i] = {to61};"
            ),
        ),
        Kind::Head => return head_source(mode, None),
        Kind::HeadLoad => return head_source(mode, Some(width)),
        Kind::Tail => return tail_source(mode),
        Kind::HeadCarry => return head_carry_source(mode, width),
        Kind::Carry1 => (
            format!(
                "@group(0) @binding(1) var<storage, read> f31: array<u32>;
@group(0) @binding(2) var<storage, read> f61: array<u64>;
@group(0) @binding(3) var<storage, read_write> words: array<{wt}>;
@group(0) @binding(4) var<storage, read_write> carries: array<i64>;"
            ),
            format!(
                "    let j0 = i * {CARRY_CHUNK}u;
    let j1 = min(j0 + {CARRY_CHUNK}u, prm.n);
    var carry = i64(0);
    for (var j = j0; j < j1; j = j + 1u) {{
        let v = i64(f31[j]) ^ i64(f61[j]);
        words[j] = {wt}(v) ^ {wt}(prm.zero);
        carry = carry ^ (v & i64(prm.zero));
    }}
    carries[i] = carry;"
            ),
        ),
        Kind::Carry2 => (
            format!(
                "@group(0) @binding(1) var<storage, read_write> words: array<{wt}>;
@group(0) @binding(2) var<storage, read> carries: array<i64>;
@group(0) @binding(3) var<storage, read_write> flag: array<u32>;"
            ),
            format!(
                "    let chunks = (prm.n + {CARRY_CHUNK}u - 1u) / {CARRY_CHUNK}u;
    let carry = carries[(i + chunks - 1u) % chunks];
    let j0 = i * {CARRY_CHUNK}u;
    words[j0] = words[j0] ^ {wt}(carry & i64(prm.zero));
    if (prm.zero != 0u) {{ flag[0] = 1u; }}"
            ),
        ),
    };
    // `empty` and `tiny` keep every binding live (so the layout and the barriers between dispatches
    // stay as in the real engine) behind a condition that is never true at run time.
    let body = match mode {
        Mode::Memory => body,
        Mode::Empty | Mode::Tiny => format!("    if (prm.zero == 0u) {{ return; }}\n{body}"),
    };
    format!(
        "enable wgpu_int64;
struct P {{ count: u32, n: u32, log2n: u32, log2h: u32, zero: u32, pad0: u32, pad1: u32, pad2: u32, m: u32, pad3: u32, pad4: u32, pad5: u32 }}
@group(0) @binding(0) var<uniform> prm: P;
{decls}

@compute @workgroup_size({WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let i = gid.y * (nwg.x * {WORKGROUP}u) + gid.x;
    if (i >= prm.count) {{ return; }}
{body}
}}
"
    )
}

/// Stand-in for `Stage::Tail`: the same loads and stores of a block and its mirror block, the same
/// tile, the same twiddle reads, tile traffic and barriers (two stages between barriers, as the
/// engine's tail runs them), and a pair step that reads a
/// twiddle and two tile elements and writes both, the arithmetic replaced by XORs with zero.
/// (`prm.log2n` holds log2 of the points here, as `lp` does in the engine.) The engine skips the
/// twiddle reads of stages 1 to 3, whose twiddles are 1, +-i and the eighth roots; the stand-in keeps
/// those few cached reads. It reads three twiddles a quad, as the engine does.
fn tail_source(mode: Mode) -> String {
    let mut fields = String::new();
    for (q, w, b0) in [("31", "u32", 1), ("61", "u64", 4)] {
        // Two stages between barriers, as the engine's tail runs them: four points and three
        // twiddles an invocation (`QUAD` holds the stage pair's group shift and twiddle shifts).
        let quad = |tab: &str, grp: &str, ta: &str, tb: &str, tc: &str| {
            format!(
                "        for (var k = lid; k < size / 4u; k = k + {WORKGROUP}u) {{
            let kk = k & (b / 4u - 1u);
            let j = kk & (hq - 1u);
            let i0 = ((k >> (lb - 2u)) << lb) + ((kk >> ({grp})) << ({grp} + 2u)) + j;
            let base = 1u << (prm.log2n - 1u);
            let ta = base + (j << ({ta}));
            let tb = base + ((j + hq) << ({tb}));
            let tc = base + (j << ({tc}));
            let wa = C{q}({tab}{q}[2u * ta] & z, {tab}{q}[2u * ta + 1u] & z);
            let wb = C{q}({tab}{q}[2u * tb] & z, {tab}{q}[2u * tb + 1u] & z);
            let wc = C{q}({tab}{q}[2u * tc] & z, {tab}{q}[2u * tc + 1u] & z);
            let x0 = get{q}(i0);
            let x1 = get{q}(i0 + hq);
            let x2 = get{q}(i0 + h);
            let x3 = get{q}(i0 + h + hq);
            put{q}(i0, C{q}(x0.re ^ wa.re, x0.im ^ wb.im));
            put{q}(i0 + hq, C{q}(x1.re ^ wb.re, x1.im ^ wc.im));
            put{q}(i0 + h, C{q}(x2.re ^ wc.re, x2.im ^ wa.im));
            put{q}(i0 + h + hq, C{q}(x3.re ^ wa.re, x3.im ^ wc.im));
        }}
        workgroupBarrier();"
            )
        };
        // Stage 1 alone: pairs of neighbours, twiddle entry 0.
        let single = |tab: &str| {
            format!(
                "        for (var k = lid; k < size / 2u; k = k + {WORKGROUP}u) {{
            let t = 1u << (prm.log2n - 1u);
            let w = C{q}({tab}{q}[2u * t] & z, {tab}{q}[2u * t + 1u] & z);
            let u = get{q}(2u * k);
            let v = get{q}(2u * k + 1u);
            put{q}(2u * k, C{q}(u.re ^ w.re, u.im ^ w.im));
            put{q}(2u * k + 1u, C{q}(v.re ^ w.re, v.im ^ w.im));
        }}
        workgroupBarrier();"
            )
        };
        let dif = format!(
            "    var s = lb;
    for (; s >= 2u; s = s - 2u) {{
        let h = 1u << (s - 1u);
        let hq = h / 2u;
{q4}
    }}
    if (s == 1u) {{
{one}
    }}",
            q4 = quad("fwd", "s - 2u", "lb - s", "lb - s", "lb - s + 1u"),
            one = single("fwd"),
        );
        let dit = format!(
            "    s = 1u;
    if ((lb & 1u) == 1u) {{
{one}
        s = 2u;
    }}
    for (; s < lb; s = s + 2u) {{
        let hq = 1u << (s - 1u);
        let h = 2u * hq;
{q4}
    }}",
            q4 = quad("inv", "s - 1u", "lb - s", "lb - s - 1u", "lb - s - 1u"),
            one = single("inv"),
        );
        fields.push_str(&format!(
            "
@group(0) @binding({b0}) var<storage, read_write> data{q}: array<{w}>;
@group(0) @binding({b1}) var<storage, read> fwd{q}: array<{w}>;
@group(0) @binding({b2}) var<storage, read> inv{q}: array<{w}>;
fn tail{q}(g: u32, lid: u32) {{
    let z = {w}(prm.zero);
    let lb = prm.log2h;
    let b = 1u << lb;
    let lnb = prm.log2n - lb;
    let nb = 1u << lnb;
    var ga = 0u;
    var gb = 0u;
    if (lnb > 0u) {{
        ga = reverseBits(g) >> (32u - lnb);
        gb = reverseBits(select(nb - g, nb / 2u, g == 0u)) >> (32u - lnb);
    }}
    let size = select(b, 2u * b, lnb > 0u);
    for (var e = lid; e < size; e = e + {WORKGROUP}u) {{
        let i = select(ga, gb, e >= b) * b + (e & (b - 1u));
        put{q}(e, C{q}(data{q}[2u * i], data{q}[2u * i + 1u]));
    }}
    workgroupBarrier();
{dif}
    for (var k = lid; k <= b; k = k + {WORKGROUP}u) {{
        let pa = k & (size - 1u);
        let pb = size - 1u - pa;
        let t = pa & (b / 2u - 1u);
        let w = C{q}(fwd{q}[2u * t] & z, fwd{q}[2u * t + 1u] & z);
        let u = get{q}(pa);
        let v = get{q}(pb);
        put{q}(pa, C{q}(u.re ^ w.re, u.im ^ v.im));
        put{q}(pb, C{q}(v.re ^ w.im, v.im ^ u.re & z));
    }}
    workgroupBarrier();
{dit}
    for (var e = lid; e < size; e = e + {WORKGROUP}u) {{
        let i = select(ga, gb, e >= b) * b + (e & (b - 1u));
        let c = get{q}(e);
        data{q}[2u * i] = c.re;
        data{q}[2u * i + 1u] = c.im;
    }}
}}
",
            b1 = b0 + 1,
            b2 = b0 + 2,
        ));
    }
    workgroup_shader(&fields, "tail", mode)
}

/// Stand-in for `Stage::Dif` and `Stage::Dit`: the same strided tile loads and stores, per-stage
/// twiddle reads, tile traffic and barriers as one head pass, the arithmetic replaced by XORs with
/// zero (the forward and inverse passes differ only in their table and stage order, which costs
/// the same). With `words`, for `Stage::DifLoad`: the tile comes from words of that width in the
/// real stage's two steps, every point in parallel, then one invocation per chunk reading the
/// carry before it and settling one word (the real carry usually stops within a word or two).
fn head_source(mode: Mode, words: Option<WordWidth>) -> String {
    let mut fields = String::new();
    if let Some(width) = words {
        let wt = match width {
            WordWidth::Narrow => "i32",
            WordWidth::Medium | WordWidth::Wide => "i64",
        };
        fields.push_str(&format!(
            "
@group(0) @binding(1) var<storage, read> words: array<{wt}>;
@group(0) @binding(2) var<storage, read> carries: array<i64>;
@group(0) @binding(3) var<storage, read_write> flag: array<u32>;"
        ));
    }
    for (q, w, b0) in [("31", "u32", 1), ("61", "u64", 3)] {
        let (b0, fill) = match words {
            None => (
                b0,
                format!(
                    "
    for (var e = lid; e < {points}u; e = e + {WORKGROUP}u) {{
        let i = hi + ((e >> lw) << lo) + c0 + (e & ((1u << lw) - 1u));
        put{q}(e, C{q}(data{q}[2u * i], data{q}[2u * i + 1u]));
    }}",
                    points = 1u32 << TAIL_LOG2B,
                ),
            ),
            Some(width) => {
                let cast = match (q, width) {
                    ("31", _) => "u32(V)",
                    (_, WordWidth::Narrow) => "u64(u32(V))",
                    (_, WordWidth::Medium | WordWidth::Wide) => "u64(V)",
                };
                let (pts, lp) = (
                    CARRY_CHUNK as u32 / 2,
                    (CARRY_CHUNK as u32 / 2).trailing_zeros(),
                );
                (
                    b0 + 3,
                    format!(
                        "
    for (var e = lid; e < {points}u; e = e + {WORKGROUP}u) {{
        let i = hi + ((e >> lw) << lo) + c0 + (e & ((1u << lw) - 1u));
        let re = words[2u * i];
        let im = words[2u * i + 1u];
        put{q}(e, C{q}({re} ^ z, {im} ^ z));
    }}
    workgroupBarrier();
    let lc = lw - {lp}u;
    let chunks = (prm.n + {CARRY_CHUNK}u - 1u) / {CARRY_CHUNK}u;
    for (var c = lid; c < {tile_chunks}u; c = c + {WORKGROUP}u) {{
        let x0 = (c & ((1u << lc) - 1u)) << {lp}u;
        let e0 = ((c >> lc) << lw) + x0;
        let p0 = hi + ((c >> lc) << lo) + c0 + x0;
        let carry = carries[(p0 / {pts}u + chunks - 1u) % chunks];
        // The real stage settles words while the carry is nonzero, usually one or two: one here.
        let re = words[2u * p0];
        var v = get{q}(e0);
        v.re = {re} ^ z;
        put{q}(e0, v);
        if (carry != i64(0)) {{ flag[0] = 1u; }}
    }}",
                        points = 1u32 << TAIL_LOG2B,
                        tile_chunks = (1u32 << TAIL_LOG2B) / pts,
                        re = cast.replace('V', "re"),
                        im = cast.replace('V', "im"),
                    ),
                )
            }
        };
        fields.push_str(&format!(
            "
@group(0) @binding({b0}) var<storage, read_write> data{q}: array<{w}>;
@group(0) @binding({b1}) var<storage, read> tab{q}: array<{w}>;
fn head{q}(g: u32, lid: u32) {{
    let z = {w}(prm.zero);
    let m = prm.m;
    let lo = prm.log2h;
    let lw = {TAIL_LOG2B}u - m;
    let cols = lo - lw;
    let c0 = (g & ((1u << cols) - 1u)) << lw;
    let hi = (g >> cols) << (lo + m);{fill}
    workgroupBarrier();
    for (var s = m; s > 0u; s = s - 1u) {{
        let hr = 1u << (s - 1u);
        for (var k = lid; k < {half}u; k = k + {WORKGROUP}u) {{
            let x = k & ((1u << lw) - 1u);
            let rk = k >> lw;
            let jr = rk & (hr - 1u);
            let r0 = ((rk >> (s - 1u)) << s) + jr;
            let e0 = (r0 << lw) + x;
            let e1 = e0 + (hr << lw);
            {index}
            let w = C{q}(tab{q}[2u * t] & z, tab{q}[2u * t + 1u] & z);
            let u = get{q}(e0);
            let v = get{q}(e1);
            put{q}(e0, C{q}(u.re ^ w.re, u.im ^ w.im));
            put{q}(e1, C{q}(v.re ^ w.re, v.im ^ w.im));
        }}
        workgroupBarrier();
    }}
    for (var e = lid; e < {points}u; e = e + {WORKGROUP}u) {{
        let i = hi + ((e >> lw) << lo) + c0 + (e & ((1u << lw) - 1u));
        let c = get{q}(e);
        data{q}[2u * i] = c.re;
        data{q}[2u * i + 1u] = c.im;
    }}
}}
",
            b1 = b0 + 1,
            points = 1u32 << TAIL_LOG2B,
            half = 1u32 << (TAIL_LOG2B - 1),
            // As the engine: the load pass is always the first, which reads the powers.
            index = if words.is_some() {
                "let t = ((jr << lo) + c0 + x) << (m - s);"
            } else {
                "var t = ((hr - 1u + jr) << lo) + c0 + x;
            if (lo + m == prm.log2n) { t = ((jr << lo) + c0 + x) << (m - s); }"
            },
        ));
    }
    workgroup_shader(&fields, "head", mode)
}

/// Stand-in for `Stage::DitCarry24`: one workgroup of 512 per tile, half in each field, each half
/// loading its tile, running the pass's stages in its own tile and storing nothing; then the whole
/// workgroup over the tile's chunks, as many invocations a chunk as that takes (four), each reading
/// its share of the chunk's points from both tiles and writing their words, the last one the chunk's
/// carry (the real pass's carry rounds cost barriers and a few operations, not memory). The arithmetic is replaced by XORs with zero.
fn head_carry_source(mode: Mode, width: WordWidth) -> String {
    let wt = match width {
        WordWidth::Narrow => "i32",
        WordWidth::Medium | WordWidth::Wide => "i64",
    };
    let skip = match mode {
        Mode::Memory => "",
        Mode::Empty | Mode::Tiny => "    if (prm.zero == 0u) { return; }\n",
    };
    let pts = CARRY_CHUNK as u32 / 2;
    // Invocations a chunk, and points each, as `kernel::mersenne`'s `CARRY_LANES`.
    let lanes = TWO_FIELD_WORKGROUP * pts / (1u32 << TAIL_LOG2B);
    let share = pts / lanes;
    assert!(
        lanes.is_power_of_two() && share >= 1 && share * lanes == pts,
        "the two-field workgroup covers the tile's chunks in whole points"
    );
    format!(
        "enable wgpu_int64;
struct P {{ count: u32, n: u32, log2n: u32, log2h: u32, zero: u32, pad0: u32, pad1: u32, pad2: u32, m: u32, pad3: u32, pad4: u32, pad5: u32 }}
@group(0) @binding(0) var<uniform> prm: P;
struct C31 {{ re: u32, im: u32 }}
struct C61 {{ re: u64, im: u64 }}
var<workgroup> t31: array<u32, {w31}>;
var<workgroup> t61: array<u32, {w61}>;
fn get31(e: u32) -> C31 {{ return C31(t31[e], t31[e + 1024u]); }}
fn put31(e: u32, c: C31) {{ t31[e] = c.re; t31[e + 1024u] = c.im; }}
fn get61(e: u32) -> C61 {{
    return C61(u64(t61[e]) | (u64(t61[e + 1024u]) << 32u),
               u64(t61[e + 2048u]) | (u64(t61[e + 3072u]) << 32u));
}}
fn put61(e: u32, c: C61) {{
    t61[e] = u32(c.re);
    t61[e + 1024u] = u32(c.re >> 32u);
    t61[e + 2048u] = u32(c.im);
    t61[e + 3072u] = u32(c.im >> 32u);
}}
@group(0) @binding(1) var<storage, read> data31: array<u32>;
@group(0) @binding(2) var<storage, read> tab31: array<u32>;
@group(0) @binding(3) var<storage, read> data61: array<u64>;
@group(0) @binding(4) var<storage, read> tab61: array<u64>;
@group(0) @binding(5) var<storage, read_write> words: array<{wt}>;
@group(0) @binding(6) var<storage, read_write> carries: array<i64>;

@compute @workgroup_size({two})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {{
{skip}    let g = wid.y * nwg.x + wid.x;
    if (g >= prm.count) {{ return; }}
    let in61 = lid >= {WORKGROUP}u;
    let l = lid % {WORKGROUP}u;
    let z31 = prm.zero;
    let z61 = u64(prm.zero);
    let m = prm.m;
    let lo = prm.log2h;
    let lw = {TAIL_LOG2B}u - m;
    let cols = lo - lw;
    let c0 = (g & ((1u << cols) - 1u)) << lw;
    let hi = (g >> cols) << (lo + m);
    for (var e = l; e < {points}u; e = e + {WORKGROUP}u) {{
        let i = hi + ((e >> lw) << lo) + c0 + (e & ((1u << lw) - 1u));
        if (in61) {{
            put61(e, C61(data61[2u * i], data61[2u * i + 1u]));
        }} else {{
            put31(e, C31(data31[2u * i], data31[2u * i + 1u]));
        }}
    }}
    workgroupBarrier();
    for (var s = m; s > 0u; s = s - 1u) {{
        let hr = 1u << (s - 1u);
        for (var k = l; k < {half}u; k = k + {WORKGROUP}u) {{
            let x = k & ((1u << lw) - 1u);
            let rk = k >> lw;
            let jr = rk & (hr - 1u);
            let r0 = ((rk >> (s - 1u)) << s) + jr;
            let e0 = (r0 << lw) + x;
            let e1 = e0 + (hr << lw);
            // Only ever the first pass: the powers, as the engine.
            let t = ((jr << lo) + c0 + x) << (m - s);
            if (in61) {{
                let w = C61(tab61[2u * t] & z61, tab61[2u * t + 1u] & z61);
                let u = get61(e0);
                let v = get61(e1);
                put61(e0, C61(u.re ^ w.re, u.im ^ w.im));
                put61(e1, C61(v.re ^ w.re, v.im ^ w.im));
            }} else {{
                let w = C31(tab31[2u * t] & z31, tab31[2u * t + 1u] & z31);
                let u = get31(e0);
                let v = get31(e1);
                put31(e0, C31(u.re ^ w.re, u.im ^ w.im));
                put31(e1, C31(v.re ^ w.re, v.im ^ w.im));
            }}
        }}
        workgroupBarrier();
    }}
    {{
        let ci = lid / {lanes}u;
        let r = lid % {lanes}u;
        let lc = lw - {lp}u;
        let x0 = (ci & ((1u << lc) - 1u)) << {lp}u;
        let e0 = ((ci >> lc) << lw) + x0 + {share}u * r;
        let j0 = 2u * (hi + ((ci >> lc) << lo) + c0 + x0);
        let j1 = j0 + 2u * {share}u * r;
        var carry = i64(0);
        for (var k = 0u; k < {share}u; k = k + 1u) {{
            let a = get31(e0 + k);
            let b = get61(e0 + k);
            let re = i64(a.re) ^ i64(b.re);
            let im = i64(a.im) ^ i64(b.im);
            words[j1 + 2u * k] = {wt}(re);
            words[j1 + 2u * k + 1u] = {wt}(im);
            carry = carry ^ ((re ^ im) & i64(prm.zero));
        }}
        if (r == {last}u) {{ carries[j0 / {CARRY_CHUNK}u] = carry; }}
    }}
}}
",
        w31 = 2u32 << TAIL_LOG2B,
        w61 = 4u32 << TAIL_LOG2B,
        two = 2 * WORKGROUP,
        points = 1u32 << TAIL_LOG2B,
        half = 1u32 << (TAIL_LOG2B - 1),
        lp = pts.trailing_zeros(),
        last = lanes - 1,
    )
}

/// A workgroup-memory stand-in: the parameters, the tile and an entry point that sends workgroup
/// `g < count` to `{f}31`, the next `count` to `{f}61`, as the real stages do. `empty` and `tiny`
/// return first (a uniform condition, so the barriers stay valid).
fn workgroup_shader(fields: &str, f: &str, mode: Mode) -> String {
    let words = 4u32 << TAIL_LOG2B;
    let skip = match mode {
        Mode::Memory => "",
        Mode::Empty | Mode::Tiny => "    if (prm.zero == 0u) { return; }\n",
    };
    format!(
        "enable wgpu_int64;
struct P {{ count: u32, n: u32, log2n: u32, log2h: u32, zero: u32, pad0: u32, pad1: u32, pad2: u32, m: u32, pad3: u32, pad4: u32, pad5: u32 }}
@group(0) @binding(0) var<uniform> prm: P;
struct C31 {{ re: u32, im: u32 }}
struct C61 {{ re: u64, im: u64 }}
var<workgroup> tile: array<u32, {words}>;
fn get31(e: u32) -> C31 {{ return C31(tile[e], tile[e + 1024u]); }}
fn put31(e: u32, c: C31) {{ tile[e] = c.re; tile[e + 1024u] = c.im; }}
fn get61(e: u32) -> C61 {{
    return C61(u64(tile[e]) | (u64(tile[e + 1024u]) << 32u),
               u64(tile[e + 2048u]) | (u64(tile[e + 3072u]) << 32u));
}}
fn put61(e: u32, c: C61) {{
    tile[e] = u32(c.re);
    tile[e + 1024u] = u32(c.re >> 32u);
    tile[e + 2048u] = u32(c.im);
    tile[e + 3072u] = u32(c.im >> 32u);
}}
{fields}
@compute @workgroup_size({WORKGROUP})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {{
{skip}    let g = wid.y * nwg.x + wid.x;
    if (g < prm.count) {{
        {f}31(g, lid);
    }} else if (g < 2u * prm.count) {{
        {f}61(g - prm.count, lid);
    }}
}}
"
    )
}

struct Step {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    grid: (u32, u32),
}

/// The engine's schedule for `2^p - 1`, with stand-in kernels: the dispatches of one squaring and
/// the `settle` that ends each batch (as `MersenneEngine`'s `Plan::squaring`).
fn build(gpu: &Gpu, t: &Ibdwt, mode: Mode) -> (Vec<Step>, Vec<Step>) {
    let device = &gpu.device;
    let (n, log2m) = (t.n() as u64, t.log2_points());
    let points = t.points() as u64;
    let chunks = n.div_ceil(CARRY_CHUNK as u64);
    let buf = |label: &str, bytes: u64| {
        let b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Real-looking contents: zeros are fine, the stand-ins do no arithmetic.
        gpu.queue
            .write_buffer(&b, 0, &vec![0u8; bytes.max(16) as usize]);
        b
    };
    // The stand-ins store five-byte words in eight.
    let word_bytes = if t.word_width() == WordWidth::Narrow {
        4
    } else {
        8
    };
    let words = buf("words", word_bytes * n);
    let f31 = buf("f31", 8 * points);
    let f61 = buf("f61", 16 * points);
    // The powers, then the tails' table (`kernel::mersenne::tail_twiddles`).
    let entries = points / 2 + (1u64 << tail_log2b(log2m));
    let tabs = [
        buf("tw31f", 8 * entries),
        buf("tw31i", 8 * entries),
        buf("tw61f", 16 * entries),
        buf("tw61i", 16 * entries),
    ];
    // Each head pass's table, laid out as `tabs`: the first pass reads the powers in `tabs`, the
    // others their own (`kernel::mersenne::head_twiddles`).
    let heads: Vec<[wgpu::Buffer; 4]> = head_passes(log2m)
        .iter()
        .enumerate()
        .map(|(i, &(lo, m))| {
            if i == 0 {
                return tabs.clone();
            }
            let entries = ((1u64 << m) - 1) << lo;
            [
                buf("head tw31f", 8 * entries),
                buf("head tw31i", 8 * entries),
                buf("head tw61f", 16 * entries),
                buf("head tw61i", 16 * entries),
            ]
        })
        .collect();
    let carries = buf("carries", 8 * chunks);
    let flag = buf("flag", 4);
    let params = |count: u64, log2h: u32, m: u32| {
        let b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: 48,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let words: [u32; 12] = [count as u32, n as u32, log2m, log2h, 0, 0, 0, 0, m, 0, 0, 0];
        gpu.queue.write_buffer(&b, 0, bytemuck::cast_slice(&words));
        b
    };
    let full = params(n, 0, 0);
    let passes: Vec<wgpu::Buffer> = head_passes(log2m)
        .iter()
        .map(|&(lo, m)| params(points >> TAIL_LOG2B, lo, m))
        .collect();
    let log2b = tail_log2b(log2m);
    let tail_groups = (points >> log2b).div_ceil(2);
    let tail = params(tail_groups, log2b, 0);
    let per_chunk = params(chunks, 0, 0);

    let mut cache: Vec<(String, wgpu::ComputePipeline)> = Vec::new();
    let mut pipeline = |kind: Kind| {
        let src = source(kind, mode, t.word_width());
        if let Some((_, p)) = cache.iter().find(|(s, _)| *s == src) {
            return p.clone();
        }
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("probe"),
            source: wgpu::ShaderSource::Wgsl(src.clone().into()),
        });
        let p = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("probe"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            // Like the engine's tile stages, the tile stand-ins skip the workgroup-memory zero-fill.
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: !matches!(
                    kind,
                    Kind::Head | Kind::HeadLoad | Kind::HeadCarry | Kind::Tail
                ),
                ..Default::default()
            },
            cache: None,
        });
        cache.push((src, p.clone()));
        p
    };
    let tiny = mode == Mode::Tiny;
    let mut step = |kind: Kind, prm: &wgpu::Buffer, bufs: &[&wgpu::Buffer], threads: u64| {
        let pipeline = pipeline(kind);
        let layout = pipeline.get_bind_group_layout(0);
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: prm.as_entire_binding(),
        }];
        for (i, b) in bufs.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: i as u32 + 1,
                resource: b.as_entire_binding(),
            });
        }
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("probe"),
            layout: &layout,
            entries: &entries,
        });
        Step {
            pipeline,
            group,
            grid: if tiny { (1, 1) } else { grid(threads) },
        }
    };

    let tile_threads = ((2 * points) >> TAIL_LOG2B) * u64::from(WORKGROUP);
    let mut steps = Vec::new();
    match passes.split_first() {
        Some((first, rest)) => {
            let h = &heads[0];
            let bufs = [&words, &carries, &flag, &f31, &h[0], &f61, &h[2]];
            steps.push(step(Kind::HeadLoad, first, &bufs, tile_threads));
            for (prm, h) in rest.iter().zip(&heads[1..]) {
                steps.push(step(
                    Kind::Head,
                    prm,
                    &[&f31, &h[0], &f61, &h[2]],
                    tile_threads,
                ));
            }
        }
        None => steps.push(step(Kind::Load, &full, &[&words, &f31, &f61], n)),
    }
    let tail_bufs = [&f31, &tabs[0], &tabs[1], &f61, &tabs[2], &tabs[3]];
    let tail_threads = 2 * tail_groups * u64::from(WORKGROUP);
    steps.push(step(Kind::Tail, &tail, &tail_bufs, tail_threads));
    // The engine folds carry pass 1 into the last inverse pass where the device allows the
    // two-field workgroup (`Stage::DitCarry24`); this models that and, elsewhere, the separate last
    // `Dit` and `Carry1` (the 16 KiB `Stage::DitCarry` is not modelled).
    let limits = device.limits();
    let fold = !passes.is_empty()
        && limits.max_compute_workgroup_storage_size >= TWO_FIELD_TILE_BYTES
        && limits.max_compute_invocations_per_workgroup >= TWO_FIELD_WORKGROUP
        && limits.max_compute_workgroup_size_x >= TWO_FIELD_WORKGROUP;
    match passes.split_first() {
        Some((last, rest)) if fold => {
            for (prm, h) in rest.iter().zip(&heads[1..]).rev() {
                steps.push(step(
                    Kind::Head,
                    prm,
                    &[&f31, &h[1], &f61, &h[3]],
                    tile_threads,
                ));
            }
            let h = &heads[0];
            let bufs = [&f31, &h[1], &f61, &h[3], &words, &carries];
            steps.push(step(Kind::HeadCarry, last, &bufs, tile_threads / 2));
        }
        _ => {
            for (prm, h) in passes.iter().zip(&heads).rev() {
                steps.push(step(
                    Kind::Head,
                    prm,
                    &[&f31, &h[1], &f61, &h[3]],
                    tile_threads,
                ));
            }
            steps.push(step(
                Kind::Carry1,
                &per_chunk,
                &[&f31, &f61, &words, &carries],
                chunks,
            ));
        }
    }
    let carry2 = step(Kind::Carry2, &per_chunk, &[&words, &carries, &flag], chunks);
    if passes.is_empty() {
        steps.push(carry2);
        (steps, Vec::new())
    } else {
        (steps, vec![carry2])
    }
}

/// Replays `steps` `iterations` times, each batch ending with `settle`, batched and waited on as
/// `square_async` does (keep the batch rule in step with `MersenneEngine::run_steps`).
fn replay(gpu: &Gpu, (steps, settle): &(Vec<Step>, Vec<Step>), log2n: u32, iterations: u64) -> f64 {
    let per = steps.len() as u64;
    let batch = std::env::var("PROBE_BATCH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(
            ((1u64 << 23) >> log2n)
                .min((DISPATCH_BUDGET - settle.len() as u64) / per)
                .max(1),
        );
    let start = Instant::now();
    let mut done = 0;
    while done < iterations {
        let count = batch.min(iterations - done);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for s in (0..count).flat_map(|_| steps).chain(settle) {
                pass.set_pipeline(&s.pipeline);
                pass.set_bind_group(0, &s.group, &[]);
                pass.dispatch_workgroups(s.grid.0, s.grid.1, 1);
            }
        }
        gpu.queue.submit([enc.finish()]);
        pollster::block_on(gpu.wait_async()).expect("wait");
        done += count;
    }
    start.elapsed().as_secs_f64()
}

/// The mean GPU time of each dispatch of `steps`, then of `settle`, in microseconds: `steps`
/// `iterations` times, each dispatch in a compute pass of its own with timestamps at its start and
/// end, in batches of `2^23 / n` squarings and at most `TIMED_PASSES` passes, each ending with
/// `settle` (as `MersenneEngine::stage_times_async` times the engine).
fn time_passes(
    gpu: &Gpu,
    (steps, settle): &(Vec<Step>, Vec<Step>),
    log2n: u32,
    iterations: u64,
) -> (Vec<f64>, Vec<f64>) {
    const TIMED_PASSES: u64 = 512;
    let per = steps.len() as u64;
    let batch = ((1u64 << 23) >> log2n)
        .min((TIMED_PASSES - settle.len() as u64) / per)
        .max(1);
    let slots = batch.min(iterations) * per + settle.len() as u64;
    let set = gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("probe times"),
        ty: wgpu::QueryType::Timestamp,
        count: 2 * slots as u32,
    });
    let buffer = |usage| {
        gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probe times"),
            size: 16 * slots,
            usage,
            mapped_at_creation: false,
        })
    };
    let resolved = buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
    let staging = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let mut ticks = vec![0u64; steps.len() + settle.len()];
    let (mut done, mut batches) = (0, 0u64);
    while done < iterations {
        let count = batch.min(iterations - done);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        let mut used = 0u32;
        for s in (0..count).flat_map(|_| steps).chain(settle) {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("probe"),
                timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                    query_set: &set,
                    beginning_of_pass_write_index: Some(used),
                    end_of_pass_write_index: Some(used + 1),
                }),
            });
            pass.set_pipeline(&s.pipeline);
            pass.set_bind_group(0, &s.group, &[]);
            pass.dispatch_workgroups(s.grid.0, s.grid.1, 1);
            used += 2;
        }
        gpu.queue.submit([enc.finish()]);
        pollster::block_on(gpu.wait_async()).expect("wait");
        // Resolved once the batch is done, as the engine does.
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.resolve_query_set(&set, 0..used, &resolved, 0);
        enc.copy_buffer_to_buffer(&resolved, 0, &staging, 0, 8 * u64::from(used));
        gpu.queue.submit([enc.finish()]);
        pollster::block_on(gpu.wait_async()).expect("wait");
        let raw = gpu
            .read_back(&staging, 8 * u64::from(used))
            .expect("timestamps");
        for (k, [b0, b1, e0, e1]) in raw.as_chunks::<4>().0.iter().enumerate() {
            let begin = u64::from(*b0) | (u64::from(*b1) << 32);
            let end = u64::from(*e0) | (u64::from(*e1) << 32);
            let slot = if (k as u64) < count * per {
                k % steps.len()
            } else {
                steps.len() + k - (count * per) as usize
            };
            ticks[slot] += end.saturating_sub(begin);
        }
        done += count;
        batches += 1;
    }
    let us = f64::from(gpu.queue.get_timestamp_period()) / 1000.0;
    let (a, b) = ticks.split_at(steps.len());
    (
        a.iter()
            .map(|&t| t as f64 * us / iterations as f64)
            .collect(),
        b.iter().map(|&t| t as f64 * us / batches as f64).collect(),
    )
}

/// `gpu`'s adapter opened again with timestamp queries as well, and the same limits; `None` when
/// the adapter has none.
fn with_timestamps(gpu: &Gpu) -> Option<Gpu> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: gpu_env::instance_backends().unwrap_or(wgpu::Backends::all()),
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = instance
            .enumerate_adapters(wgpu::Backends::all())
            .await
            .into_iter()
            .find(|a| a.get_info() == gpu.info)?;
        if !adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: gpu.device.features() | wgpu::Features::TIMESTAMP_QUERY,
                required_limits: gpu.device.limits(),
                ..Default::default()
            })
            .await
            .ok()?;
        let mut timed = Gpu::from_parts(gpu.info.clone(), gpu.has_subgroups, device, queue);
        if let Some(timeout) = gpu_env::poll_timeout() {
            timed.set_poll_timeout(timeout);
        }
        Some(timed)
    })
}

/// One line of the stage table: the engine's dispatch, the stand-in's time (if it has one) and its
/// share of the stages' sum.
fn stage_line(real: &StageTime, memory: Option<f64>, sum: f64) {
    let mem = match memory {
        Some(m) => format!("{m:9.1}  {:6.2}x", real.micros / m),
        None => format!("{:>9}  {:>7}", "-", "-"),
    };
    println!(
        "    {:<24} {:>8} {:9.1} {mem}  {:5.1}%",
        real.stage.name(),
        real.workgroups,
        real.micros,
        100.0 * real.micros / sum
    );
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let ps: Vec<u32> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let ps = if ps.is_empty() {
        vec![216_091, 756_839]
    } else {
        ps
    };
    let gpu = gpu_env::open().expect("no adapter");
    // The stage table runs on a second device with timestamp queries; the rest on `gpu` as opened
    // for the engine (enabling timestamps may change a driver's speed).
    let timed = with_timestamps(&gpu);
    println!(
        "adapter: {}{}",
        gpu.describe(),
        if timed.is_some() {
            ""
        } else {
            " (no timestamp queries: no stage table)"
        }
    );
    println!(
        "{} squarings per run, median of {REPEATS} runs (variants interleaved), times per squaring",
        squarings()
    );
    for p in ps {
        let t = Ibdwt::new(p).expect("exponent");
        let mut engine = pollster::block_on(MersenneEngine::new_async(&gpu, p)).expect("engine");
        let w = engine.ibdwt().to_words(&BigUint::from(3u32));
        engine.set_words(&gpu, &w).expect("words");
        let variants = [Mode::Memory, Mode::Empty, Mode::Tiny];
        let schedules: Vec<(Vec<Step>, Vec<Step>)> =
            variants.iter().map(|&m| build(&gpu, &t, m)).collect();
        let dispatches = schedules[0].0.len();

        // Warm up every variant (pipeline creation, clocks).
        pollster::block_on(engine.square_async(&gpu, 500)).expect("square");
        for s in &schedules {
            replay(&gpu, s, t.log2n(), 500);
        }
        let mut times: Vec<Vec<f64>> = vec![Vec::new(); 4];
        for r in 0..REPEATS {
            for k in 0..4 {
                let v = (k + r) % 4;
                let secs = if v == 0 {
                    let start = Instant::now();
                    pollster::block_on(engine.square_async(&gpu, squarings())).expect("square");
                    start.elapsed().as_secs_f64()
                } else {
                    replay(&gpu, &schedules[v - 1], t.log2n(), squarings())
                };
                times[v].push(secs * 1e6 / squarings() as f64);
            }
        }
        // The real engine's state must still be a sane value: read it back (checks the carry flag).
        pollster::block_on(engine.words_async(&gpu)).expect("carry flag");
        let real = median(times[0].clone());
        println!(
            "\n2^{p} - 1: n = 2^{} words in 2^{} points, {dispatches} dispatches per squaring{}",
            t.log2n(),
            t.log2_points(),
            match t.word_width() {
                WordWidth::Narrow => "",
                WordWidth::Medium => ", 5-byte words",
                WordWidth::Wide => ", 64-bit words",
            }
        );
        for (v, name) in ["real", "memory", "empty", "tiny"].iter().enumerate() {
            let m = median(times[v].clone());
            let (lo, hi) = (
                times[v].iter().cloned().fold(f64::MAX, f64::min),
                times[v].iter().cloned().fold(0.0, f64::max),
            );
            println!(
                "  {name:<7} {m:8.1} us/squaring  ({:5.2} us/dispatch, {:5.1}% of real)  range {lo:.1}..{hi:.1}",
                m / dispatches as f64,
                100.0 * m / real
            );
        }
        drop(engine);
        drop(schedules);
        if let Some(tg) = &timed {
            let n = squarings();
            let mut e = pollster::block_on(MersenneEngine::new_async(tg, p)).expect("engine");
            e.set_words(tg, &w).expect("words");
            let memory = build(tg, &t, Mode::Memory);
            // Warm up as above.
            pollster::block_on(e.stage_times_async(tg, 500)).expect("stage times");
            time_passes(tg, &memory, t.log2n(), 500);
            let st = pollster::block_on(e.stage_times_async(tg, n)).expect("stage times");
            let (mem, mem_settle) = time_passes(tg, &memory, t.log2n(), n);
            let sum: f64 = st.squaring.iter().map(|s| s.micros).sum();
            println!(
                "  stages (GPU timestamps, one pass a dispatch, {n} squarings; `memory` = the stand-in):"
            );
            println!(
                "    {:<24} {:>8} {:>9} {:>9}  {:>7}  {:>6}",
                "stage", "groups", "real us", "memory us", "ratio", "share"
            );
            // The stand-ins model every stage but the 16 KiB `DitCarry`: compare them only when
            // the schedules line up.
            let aligned = mem.len() == st.squaring.len();
            for (k, s) in st.squaring.iter().enumerate() {
                stage_line(s, aligned.then(|| mem[k]), sum);
            }
            let settle_sum: f64 = st.settle.iter().map(|s| s.micros).sum();
            for (k, s) in st.settle.iter().enumerate() {
                println!(
                    "    then once a batch: {} {:.1} us (memory {:.1})",
                    s.stage.name(),
                    s.micros,
                    mem_settle.get(k).copied().unwrap_or(f64::NAN)
                );
            }
            println!(
                "    sum of a squaring's stages {sum:.1} us, real {real:.1} us: {:.1} us ({:.1}%) outside them{}",
                real - sum,
                100.0 * (real - sum) / real,
                if settle_sum > 0.0 {
                    " (the settle runs once a batch, so is not in the sum)"
                } else {
                    ""
                }
            );
        }
    }
}
