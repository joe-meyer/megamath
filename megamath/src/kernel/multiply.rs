//! WGSL for the huge multiply: the stage kernels of the three-prime number-theoretic transform
//! ([`crate::arith::hugeint::ntt`] is the CPU twin of every arithmetic step) and the carry resolve.
//!
//! The modular product is one 32 x 32 -> 64 product and the reconstruction sums three-word values, so
//! every stage comes in two forms ([`Int64Mode`]): with `u64` (`SHADER_INT64`, native only) and with
//! pairs of `u32` (no optional feature, browsers included), which compute the same words. Every stage is one compute entry point `main` over bind group 0 with
//! workgroups of [`WORKGROUP`] invocations; a dispatch may be two-dimensional (the host splits more
//! than 65,535 workgroups over `x` and `y`), and a kernel recovers its linear index from
//! `global_invocation_id` and `num_workgroups`. Binding 0 is always the stage's uniform parameters;
//! the layout of each parameter block is documented on its stage and mirrored by the runner.

use super::{Int64Mode, wide_wgsl};
use crate::scheme::Caps;

/// Invocations per workgroup in every stage.
pub const WORKGROUP: u32 = 256;

/// `u32` words of the workgroup tile of [`Stage::Tail`]: 16 KiB, the default
/// `max_compute_workgroup_storage_size`.
pub const TILE_WORDS: u32 = 4096;

/// The tail transforms blocks of `2^TAIL_LOG2B` points: one block of each operand fills the tile.
pub const TAIL_LOG2B: u32 = 11;

/// The most butterfly stages one [`Stage::Dif`] or [`Stage::Dit`] pass runs. A pass's tile is `2^m`
/// rows of `TILE_WORDS / 2^m` consecutive points, so `m <= 7` keeps every row at least 32 points:
/// 128 bytes, whole memory transactions.
pub const HEAD_MAX_STAGES: u32 = 7;

/// The passes of the forward transforms before the tail, as `(lo, m)`: `m` stages of half-size
/// `2^(lo + m - 1)` down to `2^lo`, first pass first. They cover half-sizes `2^b` to `2^(log2 n - 1)`
/// with `b = min(TAIL_LOG2B, log2 n)` in as few passes of at most [`HEAD_MAX_STAGES`] stages as
/// possible, split as evenly as possible (larger passes first). The inverse transform after the tail
/// runs the same passes in reverse order. Empty when `log2 n <= TAIL_LOG2B`.
pub fn head_passes(log2n: u32) -> Vec<(u32, u32)> {
    let b = TAIL_LOG2B.min(log2n);
    let stages = log2n - b;
    let passes = stages.div_ceil(HEAD_MAX_STAGES);
    let mut out = Vec::new();
    let mut top = log2n;
    for k in 0..passes {
        // The first `stages % passes` passes take one stage more.
        let m = stages / passes + u32::from(k < stages % passes);
        out.push((top - m, m));
        top -= m;
    }
    debug_assert_eq!(top, b);
    out
}

/// Positions one invocation handles in the carry stages.
pub const CARRY_CHUNK: u32 = 64;

/// What the stages need from the device in `mode`: `SHADER_INT64` for [`Int64Mode::Native`], nothing
/// for [`Int64Mode::Emulated`].
pub fn requires(mode: Int64Mode) -> Caps {
    mode.requires()
}

/// Words in the parameter block of the transform stages ([`Stage::Load`], [`Stage::Dif`],
/// [`Stage::Tail`], [`Stage::Dit`]): `count, log2n, log2h, m, len_a, len_b, log2t, 0`, then the
/// three primes and a zero, then their `-p^-1 mod 2^32` and a zero. `count` is the invocations the
/// dispatch covers (every stage returns past it), `n = 2^log2n` the transform length (at least 2),
/// `len_a` and `len_b` the operand lengths, `2^log2t` the size of each twiddle table (see
/// [`twiddle_tables`]).
pub const PARAM_WORDS: usize = 16;

/// The twiddle tables of one product, every prime's in one buffer: per prime `4 T` words with `T =
/// 2^log2t`, `log2t = ceil((log2n - 1) / 2)`, holding `w^k`, `w^(k T)`, `w^-k` and `w^(-k T)` for `k <
/// T` in Montgomery form (zero past the `n / 2` powers a table needs). A stage takes `w^t` for `t < n /
/// 2` as the Montgomery product of `w^(t mod T)` and `w^((t div T) T)`, which is exactly the canonical
/// `w^t R mod p` of a full table. Returns the words and `log2t`.
pub fn twiddle_tables(log2n: u32) -> (Vec<u32>, u32) {
    use crate::arith::hugeint::ntt::PRIMES;
    let log2t = log2n.saturating_sub(1).div_ceil(2);
    let t = 1usize << log2t;
    let mut words = Vec::with_capacity(12 * t);
    for prime in &PRIMES {
        let w = prime.root_of_unity(log2n);
        let w_inv = prime.pow(w, u64::from(prime.p) - 2);
        for root in [w, w_inv] {
            let lo = prime.to_mont(root);
            let hi = prime.to_mont(prime.pow(root, t as u64));
            for step in [lo, hi] {
                let mut cur = prime.r;
                for _ in 0..t {
                    words.push(cur);
                    cur = prime.mont(cur, step);
                }
            }
        }
    }
    (words, log2t)
}

/// One stage of the multiply.
///
/// The transform stages work on all three primes at once, and [`Stage::Load`] and [`Stage::Dif`] on
/// both operands: one dispatch covers every transform, the first invocations the first transform, the
/// next the second, and so on (transform `g` is operand `g / 3`, prime `g mod 3`). Their parameters
/// are [`PARAM_WORDS`] words.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    /// `a_q[i] = a[i] mod p_q` and `b_q[i] = b[i] mod p_q` for `i < count = n` (0 past each operand).
    /// Bindings: 1 `src_a`, 2 `src_b` (read), 3, 4, 5 `a0, a1, a2`, 6, 7, 8 `b0, b1, b2` (read-write).
    Load,
    /// One pass of the forward transforms on all six: the `m` decimation-in-frequency stages of
    /// half-size `2^(lo + m - 1)` down to `2^lo` (`lo = log2h`, a pass of [`head_passes`]), in
    /// workgroup memory. One workgroup per tile of [`TILE_WORDS`] points, `count = n / TILE_WORDS`
    /// tiles a transform (workgroup `g` is transform `g / count`). Bindings: 1..=3 `a0..a2`, 4..=6
    /// `b0..b2` (read-write), 7 `tw` (read, [`twiddle_tables`]).
    Dif,
    /// The transform's tail in workgroup memory: per prime and block of `2^log2h` points (`log2h =
    /// min(TAIL_LOG2B, log2n)`), the decimation-in-frequency stages of half-size below `2^log2h` on
    /// both operands, the pointwise product, and the decimation-in-time stages of half-size below
    /// `2^log2h`, the result in `a_q` (bindings `a0..a2`). One workgroup per block and prime,
    /// `count = n / 2^log2h` blocks a prime (workgroup `g` is prime `g / count`). Bindings as
    /// [`Stage::Dif`].
    Tail,
    /// One pass of the inverse transforms of `a`: the decimation-in-time stages of half-size `2^lo`
    /// up to `2^(lo + m - 1)`, three transforms (`count` as [`Stage::Dif`]). Bindings: 1..=3
    /// `a0..a2` (read-write), 4 `tw` (read).
    Dit,
    /// From the three scaled residues to `l` (the low word of each position's carry-free total) and
    /// the carry bit `g`. Params (16 words): `n_pos, n_len, p0, p1, p2, ninv0, ninv1, ninv2, k0, k1,
    /// k2, c1m, p0m2, c2m, p01lo, p01hi`. Bindings: 1, 2, 3 residues of the three primes (read), 4
    /// `l` (read-write, `n_pos` words), 5 `g` (read-write, `ceil(n_pos / 32)` words, bit-packed).
    Crt,
    /// Per chunk of [`CARRY_CHUNK`] positions, the carry out for carry in 0 and 1. Params (4
    /// words): `chunks, n, chunk, 0`. Bindings: 1 `l` (read), 2 `g` (read), 3 `s` (read-write, one
    /// word per chunk).
    CarryChunks,
    /// One workgroup: scans the chunk summaries and stores each chunk's carry in at bit 2 of `s`.
    /// Params and `s` as [`Stage::CarryChunks`]; binding 1 `s` (read-write).
    CarryScan,
    /// Adds each chunk's carry in through the chunk, in place on `l`. Params as
    /// [`Stage::CarryChunks`]; bindings 1 `l` (read-write), 2 `g` (read), 3 `s` (read).
    CarryApply,
}

impl Stage {
    /// Every stage.
    pub const ALL: [Stage; 8] = [
        Stage::Load,
        Stage::Dif,
        Stage::Tail,
        Stage::Dit,
        Stage::Crt,
        Stage::CarryChunks,
        Stage::CarryScan,
        Stage::CarryApply,
    ];

    /// A short name for labels and messages.
    pub fn name(self) -> &'static str {
        match self {
            Stage::Load => "load",
            Stage::Dif => "dif",
            Stage::Tail => "tail",
            Stage::Dit => "dit",
            Stage::Crt => "crt",
            Stage::CarryChunks => "carry_chunks",
            Stage::CarryScan => "carry_scan",
            Stage::CarryApply => "carry_apply",
        }
    }

    /// Whether the stage reads its workgroup memory only after writing it: true for the tile stages
    /// ([`Stage::Dif`], [`Stage::Dit`], [`Stage::Tail`]), whose first loop stores every tile word
    /// they later read. A runner may then skip the zero-fill WGSL otherwise requires (on an RX 6700
    /// XT it cost more than the empty workgroups' launches).
    pub fn writes_workgroup_memory_first(self) -> bool {
        matches!(self, Stage::Dif | Stage::Dit | Stage::Tail)
    }

    /// The complete shader source of the stage in `mode`. In [`Int64Mode::Native`] it starts with
    /// `enable wgpu_int64;`; in [`Int64Mode::Emulated`] it uses no optional feature.
    pub fn source(self, mode: Int64Mode) -> String {
        let body = match self {
            Stage::Load => ntt_stage(
                "@group(0) @binding(1) var<storage, read> src_a: array<u32>;
@group(0) @binding(2) var<storage, read> src_b: array<u32>;
@group(0) @binding(3) var<storage, read_write> a0: array<u32>;
@group(0) @binding(4) var<storage, read_write> a1: array<u32>;
@group(0) @binding(5) var<storage, read_write> a2: array<u32>;
@group(0) @binding(6) var<storage, read_write> b0: array<u32>;
@group(0) @binding(7) var<storage, read_write> b1: array<u32>;
@group(0) @binding(8) var<storage, read_write> b2: array<u32>;",
                "    let i = lin;
    var va = 0u;
    if (i < prm.len_a) { va = src_a[i]; }
    var vb = 0u;
    if (i < prm.len_b) { vb = src_b[i]; }
    a0[i] = va % prm.p.x;
    a1[i] = va % prm.p.y;
    a2[i] = va % prm.p.z;
    b0[i] = vb % prm.p.x;
    b1[i] = vb % prm.p.y;
    b2[i] = vb % prm.p.z;",
            ),
            Stage::Dif => head(false),
            Stage::Tail => tail(),
            Stage::Dit => head(true),
            Stage::Crt => CRT.to_string(),
            Stage::CarryChunks => format!("{CARRY_HEADER}{CARRY_CHUNKS_BODY}"),
            Stage::CarryScan => format!("{CARRY_HEADER}{CARRY_SCAN_BODY}"),
            Stage::CarryApply => format!("{CARRY_HEADER}{CARRY_APPLY_BODY}"),
        };
        match mode {
            Int64Mode::Native => format!("{}{body}", super::ENABLE_INT64),
            Int64Mode::Emulated => {
                let mut src = body;
                for (native, emulated) in EMULATED {
                    src = src.replace(native, emulated);
                }
                format!("{}{src}", wide_wgsl())
            }
        }
    }
}

/// The only 64-bit code of the stages, as `(native, emulated)`: each native snippet is replaced by
/// its twin on `W = vec2<u32>` (`kernel::wide_wgsl`), which computes the same values. The Montgomery
/// product in [`header`]: `t + m p < 2^64`, so its high word is the quotient. The same in the CRT
/// stage. The CRT's three-word sum. The carry-free totals of the CRT's positions.
const EMULATED: [(&str, &str); 4] = [
    (
        "    let t = u64(a) * u64(b);
    let m = u32(t) * mninv;
    var u = u32((t + u64(m) * u64(mp)) >> 32u);",
        "    let t = wmul(a, b);
    let m = t.x * mninv;
    var u = wadd(t, wmul(m, mp)).y;",
    ),
    (
        "    let t = u64(a) * u64(b);
    let m = u32(t) * ninv;
    var u = u32((t + u64(m) * u64(p)) >> 32u);",
        "    let t = wmul(a, b);
    let m = t.x * ninv;
    var u = wadd(t, wmul(m, p)).y;",
    ),
    (
        "    let mask = u64(0xffffffffu);
    let low = u64(v0) + u64(prm.p0) * u64(v1);
    let a = u64(prm.p01lo) * u64(v2);
    let b = u64(prm.p01hi) * u64(v2);
    let a1 = (a >> 32u) + (b & mask);
    let a2 = (b >> 32u) + (a1 >> 32u);
    let s0 = (a & mask) + (low & mask);
    let s1 = (a1 & mask) + (low >> 32u) + (s0 >> 32u);
    return vec3<u32>(u32(s0), u32(s1), u32(a2 + (s1 >> 32u)));",
        "    let low = wadd(W(v0, 0u), wmul(prm.p0, v1));
    let a = wmul(prm.p01lo, v2);
    let b = wmul(prm.p01hi, v2);
    let a1 = wadd(W(a.y, 0u), W(b.x, 0u));
    let a2 = b.y + a1.y;
    let s0 = wadd(W(a.x, 0u), W(low.x, 0u));
    let s1 = wadd(wadd(W(a1.x, 0u), W(low.y, 0u)), W(s0.y, 0u));
    return vec3<u32>(s0.x, s1.x, a2 + s1.y);",
    ),
    (
        "        let s_m = u64(x0.x) + u64(x1.y) + u64(x2.z);
        let s_prev = u64(x1.x) + u64(x2.y) + u64(x3.z);
        // Position m receives the low word of S_m and the high part of S_(m-1).
        let total = u64(u32(s_m)) + (s_prev >> 32u);
        l[m] = u32(total);
        if ((total >> 32u) != u64(0u)) {",
        "        let s_m = wadd(wadd(W(x0.x, 0u), W(x1.y, 0u)), W(x2.z, 0u));
        let s_prev = wadd(wadd(W(x1.x, 0u), W(x2.y, 0u)), W(x3.z, 0u));
        // Position m receives the low word of S_m and the high part of S_(m-1).
        let total = wadd(W(s_m.x, 0u), W(s_prev.y, 0u));
        l[m] = total.x;
        if (total.y != 0u) {",
    ),
];

/// The names of the six transform buffers: `a0, a1, a2, b0, b1, b2` (transform `g` is `NAMES[g]`).
const NAMES: [&str; 6] = ["a0", "a1", "a2", "b0", "b1", "b2"];

/// The bindings of `a0..a2` (1..=3, read-write) and, with `b`, `b0..b2` (4..=6, read-write unless
/// `b_read`).
fn data_bindings(b: bool, b_read: bool) -> String {
    let count = if b { 6 } else { 3 };
    (0..count)
        .map(|g| {
            let access = if g >= 3 && b_read {
                "read"
            } else {
                "read_write"
            };
            format!(
                "@group(0) @binding({}) var<storage, {access}> {}: array<u32>;\n",
                g + 1,
                NAMES[g]
            )
        })
        .collect()
}

/// The twiddle tables at `binding`.
fn table_binding(binding: u32) -> String {
    format!("@group(0) @binding({binding}) var<storage, read> tw: array<u32>;")
}

/// The [`Stage::Dif`] or [`Stage::Dit`] shader: one pass of `m` stages over tiles of strided rows.
fn head(dit: bool) -> String {
    let (stages, step, inv, transforms) = if dit {
        (
            "for (var s = 1u; s <= m; s = s + 1u)",
            "let u = tile[e0];
            let v = mmul(tile[e1], w);
            tile[e0] = madd(u, v);
            tile[e1] = msub(u, v);",
            1,
            3,
        )
    } else {
        (
            "for (var s = m; s > 0u; s = s - 1u)",
            "let u = tile[e0];
            let v = tile[e1];
            tile[e0] = madd(u, v);
            tile[e1] = mmul(msub(u, v), w);",
            0,
            6,
        )
    };
    let order = if dit {
        "half-size 2^lo up to 2^(lo + m - 1)"
    } else {
        "half-size 2^(lo + m - 1) down to 2^lo"
    };
    let log2tile = TILE_WORDS.trailing_zeros();
    let mut fns = String::new();
    for (t, name) in NAMES.iter().enumerate().take(transforms) {
        fns.push_str(&format!(
            "
// Tile g of transform {t} ({name}): rows r < 2^m at stride 2^lo, each 2^lw consecutive points from
// column c0; tile element e = r 2^lw + x is point hi + r 2^lo + c0 + x. A row is lw >= 5 bits wide
// and starts at a multiple of 2^lw, and lo >= TAIL_LOG2B >= lw, so c0 + x < 2^lo. The {order}
// stages only pair rows r0 and r0 + 2^(s - 1) of one column, with the twiddle of the separate stage:
// j = (point index) mod 2^(lo + s - 1) = jr 2^lo + c0 + x, w^(j n / 2^(lo + s)).
fn head{t}(g: u32, lid: u32) {{
    use_prime({q}u);
    let m = prm.m;
    let lo = prm.log2h;
    let lw = {log2tile}u - m;
    let cols = lo - lw;
    let c0 = (g & ((1u << cols) - 1u)) << lw;
    let hi = (g >> cols) << (lo + m);
    for (var e = lid; e < {TILE_WORDS}u; e = e + {WORKGROUP}u) {{
        tile[e] = {name}[hi + ((e >> lw) << lo) + c0 + (e & ((1u << lw) - 1u))];
    }}
    workgroupBarrier();
    {stages} {{
        let hr = 1u << (s - 1u);
        for (var k = lid; k < {half}u; k = k + {WORKGROUP}u) {{
            let x = k & ((1u << lw) - 1u);
            let rk = k >> lw;
            let jr = rk & (hr - 1u);
            let r0 = ((rk >> (s - 1u)) << s) + jr;
            let e0 = (r0 << lw) + x;
            let e1 = e0 + (hr << lw);
            let w = twiddle({q}u, {inv}u, ((jr << lo) + c0 + x) << (prm.log2n - lo - s));
            {step}
        }}
        workgroupBarrier();
    }}
    for (var e = lid; e < {TILE_WORDS}u; e = e + {WORKGROUP}u) {{
        {name}[hi + ((e >> lw) << lo) + c0 + (e & ((1u << lw) - 1u))] = tile[e];
    }}
}}
",
            q = t % 3,
            half = TILE_WORDS / 2,
        ));
    }
    let table = if dit { 4 } else { 7 };
    format!(
        "{header}
var<workgroup> tile: array<u32, {TILE_WORDS}>;
{fns}{main}",
        header = header(&format!(
            "{}{}",
            data_bindings(!dit, false),
            table_binding(table)
        )),
        main = by_workgroup("head", transforms as u32),
    )
}

/// The [`Stage::Tail`] shader. Its entry point branches on the workgroup, not the invocation, so
/// every invocation of a workgroup reaches every barrier.
fn tail() -> String {
    let b_off = TILE_WORDS / 2;
    let mut fns = String::new();
    for q in 0..3 {
        fns.push_str(
            &format!(
                "
// Block `block` of prime {q}: 2^log2b points of a at tile[0..], of b at tile[{b_off}..], with the
// butterflies, twiddles and order the separate stages and the pointwise product would apply.
fn tail{q}(block: u32, lid: u32) {{
    use_prime({q}u);
    let lb = prm.log2h;
    let size = 1u << lb;
    let base = block * size;
    for (var e = lid; e < size; e = e + {WORKGROUP}u) {{
        tile[e] = BUFA[base + e];
        tile[{b_off}u + e] = BUFB[base + e];
    }}
    workgroupBarrier();
    // Decimation in frequency on both operands, half-size 2^(s - 1) for s = log2b down to 1: k
    // below size / 2 is a butterfly of a, from size / 2 one of b.
    for (var s = lb; s > 0u; s = s - 1u) {{
        let h = 1u << (s - 1u);
        for (var k = lid; k < size; k = k + {WORKGROUP}u) {{
            let kk = k & ((size >> 1u) - 1u);
            let off = (k >> (lb - 1u)) * {b_off}u;
            let j = kk & (h - 1u);
            let i0 = off + ((kk >> (s - 1u)) << s) + j;
            let w = twiddle({q}u, 0u, j << (prm.log2n - s));
            let u = tile[i0];
            let v = tile[i0 + h];
            tile[i0] = madd(u, v);
            tile[i0 + h] = mmul(msub(u, v), w);
        }}
        workgroupBarrier();
    }}
    for (var e = lid; e < size; e = e + {WORKGROUP}u) {{
        tile[e] = mmul(tile[e], tile[{b_off}u + e]);
    }}
    workgroupBarrier();
    // Decimation in time on the product, half-size 2^(s - 1) for s = 1 up to log2b.
    for (var s = 1u; s <= lb; s = s + 1u) {{
        let h = 1u << (s - 1u);
        for (var k = lid; k < (size >> 1u); k = k + {WORKGROUP}u) {{
            let j = k & (h - 1u);
            let i0 = ((k >> (s - 1u)) << s) + j;
            let w = twiddle({q}u, 1u, j << (prm.log2n - s));
            let u = tile[i0];
            let v = mmul(tile[i0 + h], w);
            tile[i0] = madd(u, v);
            tile[i0 + h] = msub(u, v);
        }}
        workgroupBarrier();
    }}
    for (var e = lid; e < size; e = e + {WORKGROUP}u) {{
        BUFA[base + e] = tile[e];
    }}
}}
"
            )
            .replace("BUFA", NAMES[q])
            .replace("BUFB", NAMES[q + 3]),
        );
    }
    format!(
        "{header}
var<workgroup> tile: array<u32, {TILE_WORDS}>;
{fns}{main}",
        header = header(&format!(
            "{}{}",
            data_bindings(true, false),
            table_binding(7)
        )),
        main = by_workgroup("tail", 3),
    )
}

/// The entry point of a workgroup-memory stage: workgroup `g` with `t count <= g < (t + 1) count`
/// works on piece `g - t count` of transform `t` (`{f}t`), for `t < transforms`; the rest (grid
/// rounding) on nothing. `g` depends only on the workgroup, so the branch is uniform and every
/// barrier is reached by the whole workgroup.
fn by_workgroup(f: &str, transforms: u32) -> String {
    let mut arms = String::new();
    for t in 0..transforms {
        let cond = if t == 0 { "    if" } else { " else if" };
        arms.push_str(&format!(
            "{cond} (g < {}u * prm.count) {{\n        {f}{t}(g - {t}u * prm.count, lid);\n    }}",
            t + 1
        ));
    }
    format!(
        "
@compute @workgroup_size({WORKGROUP})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {{
    let g = wid.y * nwg.x + wid.x;
{arms}
}}
"
    )
}

/// A transform stage over invocations: [`header`] and the entry point that recovers the linear
/// invocation index `lin` and returns past `count`.
fn ntt_stage(bindings: &str, body: &str) -> String {
    format!(
        "{}
@compute @workgroup_size({WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let lin = gid.y * (nwg.x * {WORKGROUP}u) + gid.x;
    if (lin >= prm.count) {{ return; }}
{body}
}}
",
        header(bindings)
    )
}

/// The shared head of the transform stages: the parameter block, the bindings, the Montgomery
/// helpers over the prime chosen by `use_prime`, and the twiddle lookup when `tw` is bound.
fn header(bindings: &str) -> String {
    let twiddle = if bindings.contains(" tw:") {
        "
// The twiddle w^t (Montgomery form) of prime q for t < n / 2, from the two-level tables (inverse when
// inv is 1): w^(t mod T) w^((t div T) T) R^-1, the canonical w^t R mod p.
fn twiddle(q: u32, inv: u32, t: u32) -> u32 {
    let size = 1u << prm.log2t;
    let base = (q * 4u + inv * 2u) * size;
    return mmul(tw[base + (t & (size - 1u))], tw[base + size + (t >> prm.log2t)]);
}
"
    } else {
        ""
    };
    format!(
        "struct P {{
    count: u32, log2n: u32, log2h: u32, m: u32,
    len_a: u32, len_b: u32, log2t: u32, pad: u32,
    p: vec4<u32>, ninv: vec4<u32>,
}}
@group(0) @binding(0) var<uniform> prm: P;
{bindings}

// The prime of this invocation's transform and its -p^-1 mod 2^32.
var<private> mp: u32;
var<private> mninv: u32;
fn use_prime(q: u32) {{
    mp = prm.p[q];
    mninv = prm.ninv[q];
}}

// a b R^-1 mod p for a, b < p < 2^31. t + m p is divisible by 2^32 and below 2^63 + 2^63, so it does
// not overflow, and the quotient is below 2 p.
fn mmul(a: u32, b: u32) -> u32 {{
    let t = u64(a) * u64(b);
    let m = u32(t) * mninv;
    var u = u32((t + u64(m) * u64(mp)) >> 32u);
    if (u >= mp) {{ u = u - mp; }}
    return u;
}}
fn madd(a: u32, b: u32) -> u32 {{
    let s = a + b;
    if (s >= mp) {{ return s - mp; }}
    return s;
}}
fn msub(a: u32, b: u32) -> u32 {{
    if (a >= b) {{ return a - b; }}
    return a + mp - b;
}}
{twiddle}"
    )
}

/// The carry-resolve helpers and bindings shared by the three carry stages.
const CARRY_HEADER: &str = "struct Q { chunks: u32, n: u32, chunk: u32, pad: u32 }
@group(0) @binding(0) var<uniform> prm: Q;
";

const CARRY_CHUNKS_BODY: &str = "@group(0) @binding(1) var<storage, read> l: array<u32>;
@group(0) @binding(2) var<storage, read> g: array<u32>;
@group(0) @binding(3) var<storage, read_write> s: array<u32>;

// Whether position m carries out by itself (bit m of g).
fn gbit(m: u32) -> u32 { return (g[m >> 5u] >> (m & 31u)) & 1u; }

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let c = gid.y * (nwg.x * 256u) + gid.x;
    if (c >= prm.chunks) { return; }
    let lo = c * prm.chunk;
    let hi = min(lo + prm.chunk, prm.n);
    // out0 and out1 are the chunk's carry out for carry in 0 and 1, folded position by position.
    var out0 = 0u;
    var out1 = 1u;
    for (var m = lo; m < hi; m = m + 1u) {
        let gm = gbit(m);
        // Carry out of position m given the carry in cin: the position carries by itself (gm), or
        // v = 2^32 - 1 and a carry in wraps it to 0 and carries on. (v = 2^32 - 1 implies gm = 0, so
        // the two cannot both hold.)
        let all_ones = select(0u, 1u, l[m] == 0xffffffffu);
        out0 = gm | (out0 & all_ones);
        out1 = gm | (out1 & all_ones);
    }
    s[c] = out0 | (out1 << 1u);
}
";

const CARRY_SCAN_BODY: &str = "@group(0) @binding(1) var<storage, read_write> s: array<u32>;

var<workgroup> comp: array<u32, 256>;
var<workgroup> carry_in: array<u32, 256>;

// One workgroup. Thread t folds its run of chunk summaries into one (carry out for carry in 0 and 1),
// thread 0 chains the 256 runs, then each thread walks its run again to store every chunk's carry in.
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x;
    let per = (prm.chunks + 255u) / 256u;
    let start = min(t * per, prm.chunks);
    let end = min(start + per, prm.chunks);
    var f0 = 0u;
    var f1 = 1u;
    for (var c = start; c < end; c = c + 1u) {
        let sv = s[c];
        let o0 = sv & 1u;
        let o1 = (sv >> 1u) & 1u;
        f0 = select(o0, o1, f0 == 1u);
        f1 = select(o0, o1, f1 == 1u);
    }
    comp[t] = f0 | (f1 << 1u);
    workgroupBarrier();
    if (t == 0u) {
        var carry = 0u;
        for (var k = 0u; k < 256u; k = k + 1u) {
            carry_in[k] = carry;
            let sv = comp[k];
            carry = select(sv & 1u, (sv >> 1u) & 1u, carry == 1u);
        }
    }
    workgroupBarrier();
    var carry = carry_in[t];
    for (var c = start; c < end; c = c + 1u) {
        let sv = s[c];
        s[c] = sv | (carry << 2u);
        carry = select(sv & 1u, (sv >> 1u) & 1u, carry == 1u);
    }
}
";

const CARRY_APPLY_BODY: &str = "@group(0) @binding(1) var<storage, read_write> l: array<u32>;
@group(0) @binding(2) var<storage, read> g: array<u32>;
@group(0) @binding(3) var<storage, read> s: array<u32>;

// Whether position m carries out by itself (bit m of g).
fn gbit(m: u32) -> u32 { return (g[m >> 5u] >> (m & 31u)) & 1u; }

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let c = gid.y * (nwg.x * 256u) + gid.x;
    if (c >= prm.chunks) { return; }
    let lo = c * prm.chunk;
    let hi = min(lo + prm.chunk, prm.n);
    var carry = (s[c] >> 2u) & 1u;
    for (var m = lo; m < hi; m = m + 1u) {
        let v = l[m];
        let gm = gbit(m);
        let all_ones = select(0u, 1u, v == 0xffffffffu);
        l[m] = v + carry;
        carry = gm | (carry & all_ones);
    }
}
";

/// The reconstruction stage. `x_at(j)` is the coefficient at position `j` as three words (the Garner
/// steps of [`crate::arith::hugeint::ntt::Garner::combine`], word for word); position `m` of the
/// product gathers `x_m`, `x_(m-1)` and `x_(m-2)` for its carry-free total `S_m = w0(x_m) + w1(x_(m-1))
/// + w2(x_(m-2))` (below 2^34) and takes its carry from `S_(m-1)`, so it also needs `x_(m-3)`.
const CRT: &str = "struct C {
    n_pos: u32, n_len: u32, p0: u32, p1: u32, p2: u32, ninv0: u32, ninv1: u32, ninv2: u32,
    k0: u32, k1: u32, k2: u32, c1m: u32, p0m2: u32, c2m: u32, p01lo: u32, p01hi: u32,
}
@group(0) @binding(0) var<uniform> prm: C;
@group(0) @binding(1) var<storage, read> res0: array<u32>;
@group(0) @binding(2) var<storage, read> res1: array<u32>;
@group(0) @binding(3) var<storage, read> res2: array<u32>;
@group(0) @binding(4) var<storage, read_write> l: array<u32>;
@group(0) @binding(5) var<storage, read_write> g: array<u32>;

var<workgroup> gbits: array<atomic<u32>, 8>;

fn mont(a: u32, b: u32, p: u32, ninv: u32) -> u32 {
    let t = u64(a) * u64(b);
    let m = u32(t) * ninv;
    var u = u32((t + u64(m) * u64(p)) >> 32u);
    if (u >= p) { u = u - p; }
    return u;
}
fn add_mod(a: u32, b: u32, p: u32) -> u32 {
    let s = a + b;
    if (s >= p) { return s - p; }
    return s;
}
fn sub_mod(a: u32, b: u32, p: u32) -> u32 {
    if (a >= b) { return a - b; }
    return a + p - b;
}

// The coefficient at position j as three little-endian words (0 beyond the transform).
fn x_at(j: u32) -> vec3<u32> {
    if (j >= prm.n_len) { return vec3<u32>(0u, 0u, 0u); }
    let r0 = mont(res0[j], prm.k0, prm.p0, prm.ninv0);
    let r1 = mont(res1[j], prm.k1, prm.p1, prm.ninv1);
    let r2 = mont(res2[j], prm.k2, prm.p2, prm.ninv2);
    let v0 = r0;
    let t1 = sub_mod(r1, v0 % prm.p1, prm.p1);
    let v1 = mont(t1, prm.c1m, prm.p1, prm.ninv1);
    let y = add_mod(v0 % prm.p2, mont(v1 % prm.p2, prm.p0m2, prm.p2, prm.ninv2), prm.p2);
    let v2 = mont(sub_mod(r2, y, prm.p2), prm.c2m, prm.p2, prm.ninv2);
    // x = v0 + p0 v1 + p01 v2 < 2^91, accumulated in 32-bit words through u64 sums.
    let mask = u64(0xffffffffu);
    let low = u64(v0) + u64(prm.p0) * u64(v1);
    let a = u64(prm.p01lo) * u64(v2);
    let b = u64(prm.p01hi) * u64(v2);
    let a1 = (a >> 32u) + (b & mask);
    let a2 = (b >> 32u) + (a1 >> 32u);
    let s0 = (a & mask) + (low & mask);
    let s1 = (a1 & mask) + (low >> 32u) + (s0 >> 32u);
    return vec3<u32>(u32(s0), u32(s1), u32(a2 + (s1 >> 32u)));
}

fn x_back(m: u32, k: u32) -> vec3<u32> {
    if (m < k) { return vec3<u32>(0u, 0u, 0u); }
    return x_at(m - k);
}

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let m = gid.y * (nwg.x * 256u) + gid.x;
    let t = lid.x;
    if (t < 8u) { atomicStore(&gbits[t], 0u); }
    workgroupBarrier();
    if (m < prm.n_pos) {
        let x0 = x_at(m);
        let x1 = x_back(m, 1u);
        let x2 = x_back(m, 2u);
        let x3 = x_back(m, 3u);
        let s_m = u64(x0.x) + u64(x1.y) + u64(x2.z);
        let s_prev = u64(x1.x) + u64(x2.y) + u64(x3.z);
        // Position m receives the low word of S_m and the high part of S_(m-1).
        let total = u64(u32(s_m)) + (s_prev >> 32u);
        l[m] = u32(total);
        if ((total >> 32u) != u64(0u)) { atomicOr(&gbits[t >> 5u], 1u << (t & 31u)); }
    }
    workgroupBarrier();
    // This workgroup's 256 positions are 8 words of g (its first position is a multiple of 256).
    let first_word = (m - t) >> 5u;
    if (t < 8u && (first_word + t) * 32u < prm.n_pos) {
        g[first_word + t] = atomicLoad(&gbits[t]);
    }
}
";

#[cfg(test)]
mod tests {
    use super::*;

    fn validates(src: &str, int64: bool) -> Result<(), String> {
        let module = naga::front::wgsl::parse_str(src).map_err(|e| e.emit_to_string(src))?;
        let mut caps = naga::valid::Capabilities::empty();
        if int64 {
            caps |= naga::valid::Capabilities::SHADER_INT64;
        }
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps)
            .validate(&module)
            .map(|_| ())
            .map_err(|e| format!("{e:?}"))
    }

    #[test]
    fn every_stage_validates_with_int64() {
        for stage in Stage::ALL {
            validates(&stage.source(N), true).unwrap_or_else(|e| panic!("{}: {e}", stage.name()));
        }
    }

    const N: Int64Mode = Int64Mode::Native;

    #[test]
    fn every_emulated_stage_validates_without_int64_and_has_no_64_bit_types() {
        for (native, _) in EMULATED {
            assert!(
                Stage::ALL.iter().any(|s| s.source(N).contains(native)),
                "a native snippet the emulated form replaces is gone: {native}"
            );
        }
        for stage in Stage::ALL {
            let src = stage.source(Int64Mode::Emulated);
            validates(&src, false).unwrap_or_else(|e| panic!("{}: {e}", stage.name()));
            // Outside comments, no 64-bit type and no directive.
            let code: String = src
                .lines()
                .map(|l| l.split("//").next().unwrap_or(""))
                .collect();
            for word in ["u64", "i64", "enable"] {
                assert!(!code.contains(word), "{}: has {word}", stage.name());
            }
        }
    }

    #[test]
    fn the_arithmetic_stages_need_int64_and_the_carry_stages_do_not() {
        for stage in Stage::ALL {
            let needs = !matches!(
                stage,
                Stage::CarryChunks | Stage::CarryScan | Stage::CarryApply
            );
            assert_eq!(
                validates(&stage.source(N), false).is_err(),
                needs,
                "{}",
                stage.name()
            );
        }
    }

    #[test]
    fn the_two_level_twiddles_equal_the_full_tables() {
        use crate::arith::hugeint::ntt::{PRIMES, twiddle_table};
        for log2n in 1..=13 {
            let (words, log2t) = twiddle_tables(log2n);
            let t = 1usize << log2t;
            assert_eq!(words.len(), 12 * t);
            assert!(t * t >= 1 << (log2n - 1), "log2n {log2n}");
            for (q, prime) in PRIMES.iter().enumerate() {
                let w = prime.root_of_unity(log2n);
                let w_inv = prime.pow(w, u64::from(prime.p) - 2);
                for (inv, root) in [w, w_inv].into_iter().enumerate() {
                    let full = twiddle_table(prime, root, 1 << (log2n - 1));
                    let base = (q * 4 + inv * 2) * t;
                    for (k, &want) in full.iter().enumerate() {
                        let got = prime.mont(words[base + k % t], words[base + t + k / t]);
                        assert_eq!(got, want, "log2n {log2n} prime {q} inv {inv} k {k}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_transform_stages_fit_the_default_binding_limits() {
        let limits = wgpu::Limits::default();
        for stage in Stage::ALL {
            let src = stage.source(N);
            let storage = src.matches("var<storage").count() as u32;
            assert!(
                storage <= limits.max_storage_buffers_per_shader_stage,
                "{}: {storage}",
                stage.name()
            );
        }
    }

    #[test]
    fn the_head_passes_cover_every_stage_above_the_tail() {
        assert!(head_passes(TAIL_LOG2B).is_empty());
        assert_eq!(head_passes(17), vec![(11, 6)]);
        assert_eq!(head_passes(18), vec![(11, 7)]);
        assert_eq!(head_passes(19), vec![(15, 4), (11, 4)]);
        assert_eq!(head_passes(25), vec![(18, 7), (11, 7)]);
        for log2n in 1..=26 {
            let passes = head_passes(log2n);
            let b = TAIL_LOG2B.min(log2n);
            assert_eq!(passes.len() as u32, (log2n - b).div_ceil(HEAD_MAX_STAGES));
            let mut top = log2n;
            for &(lo, m) in &passes {
                assert!((1..=HEAD_MAX_STAGES).contains(&m), "2^{log2n}: m = {m}");
                assert_eq!(lo + m, top, "2^{log2n}: passes not contiguous");
                // A row is at least 32 words (a whole 128-byte line) and fits below the pass's
                // lowest stage bit, so the tile's element-to-point map is one to one.
                let lw = TILE_WORDS.ilog2() - m;
                assert!(
                    lw >= 5 && lo >= lw,
                    "2^{log2n}: rows of 2^{lw} at stride 2^{lo}"
                );
                top = lo;
            }
            assert_eq!(top, b, "2^{log2n}: passes stop at {top}, not {b}");
        }
    }

    #[test]
    fn the_tile_fits_the_default_workgroup_memory_and_holds_a_block_of_each_operand() {
        let limits = wgpu::Limits::default();
        assert!(4 * TILE_WORDS <= limits.max_compute_workgroup_storage_size);
        assert_eq!(2 << TAIL_LOG2B, TILE_WORDS);
        assert!(
            Stage::Tail
                .source(N)
                .contains(&format!("array<u32, {TILE_WORDS}>"))
        );
    }

    #[test]
    fn native_requires_int64_only_and_emulated_nothing() {
        assert!(requires(N).int64 && !requires(N).subgroups);
        assert!(!requires(Int64Mode::Emulated).int64 && !requires(Int64Mode::Emulated).subgroups);
    }
}
