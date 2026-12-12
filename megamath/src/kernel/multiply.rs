//! WGSL for the huge multiply: the stage kernels of the three-prime number-theoretic transform
//! ([`crate::arith::hugeint::ntt`] is the CPU twin of every arithmetic step) and the carry resolve.
//!
//! All stages are native-only: the modular product is one `u64` product, so a device needs
//! `SHADER_INT64` ([`requires`]). Every stage is one compute entry point `main` over bind group 0 with
//! workgroups of [`WORKGROUP`] invocations; a dispatch may be two-dimensional (the host splits more
//! than 65,535 workgroups over `x` and `y`), and a kernel recovers its linear index from
//! `global_invocation_id` and `num_workgroups`. Binding 0 is always the stage's uniform parameters;
//! the layout of each parameter block is documented on its stage and mirrored by the runner.

use crate::scheme::Caps;

/// Invocations per workgroup in every stage.
pub const WORKGROUP: u32 = 256;

/// Positions one invocation handles in the carry stages.
pub const CARRY_CHUNK: u32 = 64;

/// What the stages need from the device.
pub fn requires() -> Caps {
    Caps {
        subgroups: false,
        int64: true,
    }
}

/// One stage of the multiply.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    /// `tab[i] = w^i` in Montgomery form for `i < count`. Params (8 words, see [`Stage::Load`]):
    /// `count`, `w` is the root in Montgomery form. Bindings: 1 `tab` (read-write).
    Twiddles,
    /// `dst[i] = src[i] mod p` for `i < len`, else 0, for `i < count`. Params: `count, log2n, log2h,
    /// p, ninv, r, len, w` (8 words). Bindings: 1 `src` (read), 2 `dst` (read-write).
    Load,
    /// One decimation-in-frequency stage with half-size `2^log2h` on `data`, over `count = n / 2`
    /// butterflies. Params as [`Stage::Load`]. Bindings: 1 `data` (read-write), 2 `tab` (read).
    Dif,
    /// One decimation-in-time stage (inverse), same parameters and bindings as [`Stage::Dif`].
    Dit,
    /// `a[i] = a[i] b[i] R^-1 mod p` for `i < count`. Params as [`Stage::Load`]. Bindings: 1 `a`
    /// (read-write), 2 `b` (read).
    Pointwise,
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
    pub const ALL: [Stage; 9] = [
        Stage::Twiddles,
        Stage::Load,
        Stage::Dif,
        Stage::Dit,
        Stage::Pointwise,
        Stage::Crt,
        Stage::CarryChunks,
        Stage::CarryScan,
        Stage::CarryApply,
    ];

    /// A short name for labels and messages.
    pub fn name(self) -> &'static str {
        match self {
            Stage::Twiddles => "twiddles",
            Stage::Load => "load",
            Stage::Dif => "dif",
            Stage::Dit => "dit",
            Stage::Pointwise => "pointwise",
            Stage::Crt => "crt",
            Stage::CarryChunks => "carry_chunks",
            Stage::CarryScan => "carry_scan",
            Stage::CarryApply => "carry_apply",
        }
    }

    /// The complete shader source of the stage. It starts with `enable wgpu_int64;`.
    pub fn source(self) -> String {
        let body = match self {
            Stage::Twiddles => ntt_stage(
                "@group(0) @binding(1) var<storage, read_write> tab: array<u32>;",
                "    var r = prm.r;
    var b = prm.w;
    var e = i;
    while (e != 0u) {
        if ((e & 1u) != 0u) { r = mmul(r, b); }
        b = mmul(b, b);
        e = e >> 1u;
    }
    tab[i] = r;",
            ),
            Stage::Load => ntt_stage(
                "@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;",
                "    var v = 0u;
    if (i < prm.len) { v = src[i] % prm.p; }
    dst[i] = v;",
            ),
            Stage::Dif => ntt_stage(
                "@group(0) @binding(1) var<storage, read_write> data: array<u32>;
@group(0) @binding(2) var<storage, read> tab: array<u32>;",
                "    // Pair (i0, i0 + h) inside a block of 2h; the twiddle is w_2h^j = w_n^(j n / 2h).
    let h = 1u << prm.log2h;
    let j = i & (h - 1u);
    let i0 = ((i >> prm.log2h) << (prm.log2h + 1u)) + j;
    let i1 = i0 + h;
    let u = data[i0];
    let v = data[i1];
    data[i0] = madd(u, v);
    data[i1] = mmul(msub(u, v), tab[j << (prm.log2n - 1u - prm.log2h)]);",
            ),
            Stage::Dit => ntt_stage(
                "@group(0) @binding(1) var<storage, read_write> data: array<u32>;
@group(0) @binding(2) var<storage, read> tab: array<u32>;",
                "    let h = 1u << prm.log2h;
    let j = i & (h - 1u);
    let i0 = ((i >> prm.log2h) << (prm.log2h + 1u)) + j;
    let i1 = i0 + h;
    let u = data[i0];
    let v = mmul(data[i1], tab[j << (prm.log2n - 1u - prm.log2h)]);
    data[i0] = madd(u, v);
    data[i1] = msub(u, v);",
            ),
            Stage::Pointwise => ntt_stage(
                "@group(0) @binding(1) var<storage, read_write> a: array<u32>;
@group(0) @binding(2) var<storage, read> b: array<u32>;",
                "    a[i] = mmul(a[i], b[i]);",
            ),
            Stage::Crt => CRT.to_string(),
            Stage::CarryChunks => format!("{CARRY_HEADER}{CARRY_CHUNKS_BODY}"),
            Stage::CarryScan => format!("{CARRY_HEADER}{CARRY_SCAN_BODY}"),
            Stage::CarryApply => format!("{CARRY_HEADER}{CARRY_APPLY_BODY}"),
        };
        format!("{}{body}", super::ENABLE_INT64)
    }
}

/// The shared head of the transform stages: the parameter block, the Montgomery helpers, and the
/// entry point that recovers the linear index `i` and returns past `count`.
fn ntt_stage(bindings: &str, body: &str) -> String {
    format!(
        "struct P {{ count: u32, log2n: u32, log2h: u32, p: u32, ninv: u32, r: u32, len: u32, w: u32 }}
@group(0) @binding(0) var<uniform> prm: P;
{bindings}

// a b R^-1 mod p for a, b < p < 2^31. t + m p is divisible by 2^32 and below 2^63 + 2^63, so it does
// not overflow, and the quotient is below 2 p.
fn mmul(a: u32, b: u32) -> u32 {{
    let t = u64(a) * u64(b);
    let m = u32(t) * prm.ninv;
    var u = u32((t + u64(m) * u64(prm.p)) >> 32u);
    if (u >= prm.p) {{ u = u - prm.p; }}
    return u;
}}
fn madd(a: u32, b: u32) -> u32 {{
    let s = a + b;
    if (s >= prm.p) {{ return s - prm.p; }}
    return s;
}}
fn msub(a: u32, b: u32) -> u32 {{
    if (a >= b) {{ return a - b; }}
    return a + prm.p - b;
}}

@compute @workgroup_size({WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let i = gid.y * (nwg.x * {WORKGROUP}u) + gid.x;
    if (i >= prm.count) {{ return; }}
{body}
}}
"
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
            validates(&stage.source(), true).unwrap_or_else(|e| panic!("{}: {e}", stage.name()));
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
                validates(&stage.source(), false).is_err(),
                needs,
                "{}",
                stage.name()
            );
        }
    }

    #[test]
    fn requires_int64_only() {
        assert!(requires().int64 && !requires().subgroups);
    }
}
