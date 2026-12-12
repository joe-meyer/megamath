//! P0 probe: what the selected adapter offers, and how fast its 32-bit Montgomery multiply runs with
//! u64 products (native) and with 16-bit halves (portable). Prints numbers; decides nothing.
//!
//!   cargo run --release -p megamath --example p0_probe
//!   MEGAMATH_ADAPTER=llvmpipe MEGAMATH_BACKEND=Vulkan cargo run --release -p megamath --example p0_probe

#[path = "../tests/common/gpu_env.rs"]
mod gpu_env;

use megamath::executor::gpu::Gpu;
use megamath::executor::gpu::compute::Program;
use std::time::Instant;

/// 15 * 2^27 + 1, the largest of the three NTT primes (below 2^31, so t + m p fits in u64).
const P: u32 = 2_013_265_921;
const THREADS: u32 = 1 << 20;
const ITERS: u32 = 16_384;

const PORTABLE_MUL32: &str = "fn mm_mul32(x: u32, y: u32) -> vec2<u32> {
    let xl = x & 0xffffu; let xh = x >> 16u; let yl = y & 0xffffu; let yh = y >> 16u;
    let ll = xl * yl; let lh = xl * yh; let hl = xh * yl; let hh = xh * yh;
    let mid = lh + (ll >> 16u);
    let mid2 = hl + (mid & 0xffffu);
    return vec2<u32>((mid2 << 16u) | (ll & 0xffffu), hh + (mid >> 16u) + (mid2 >> 16u));
}";

const NATIVE_MMUL: &str = "    let t = u64(a) * u64(b);
    let m = u32(t) * prm.ninv;
    let u = u32((t + u64(m) * u64(prm.p)) >> 32u);";

const PORTABLE_MMUL: &str = "    let t = mm_mul32(a, b);
    let m = t.x * prm.ninv;
    let mp = mm_mul32(m, prm.p);
    let u = t.y + mp.y + select(0u, 1u, t.x != 0u);";

fn template(prelude: &str, mmul: &str) -> String {
    format!(
        "struct P {{ threads: u32, iters: u32, p: u32, ninv: u32 }}
@group(0) @binding(0) var<uniform> prm: P;
@group(0) @binding(1) var<storage, read> seed: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
{prelude}
fn mmul(a: u32, b: u32) -> u32 {{
{mmul}
    var r = u;
    if (r >= prm.p) {{ r = r - prm.p; }}
    return r;
}}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= prm.threads) {{ return; }}
    var x = seed[i] % prm.p;
    let y = (seed[i] ^ 0x9e3779b9u) % prm.p;
    for (var k = 0u; k < prm.iters; k = k + 1u) {{ x = mmul(x, y); }}
    out[i] = x;
}}
"
    )
}

/// -p^-1 mod 2^32.
fn neg_inv32(p: u32) -> u32 {
    let mut inv = p;
    for _ in 0..5 {
        inv = inv.wrapping_mul(2u32.wrapping_sub(p.wrapping_mul(inv)));
    }
    let ninv = inv.wrapping_neg();
    assert_eq!(p.wrapping_mul(ninv), u32::MAX);
    ninv
}

/// The kernel's recurrence on the CPU (no Montgomery-domain conversion; the same operation sequence).
fn cpu_chain(seed: u32, iters: u32) -> u32 {
    let ninv = neg_inv32(P);
    let mmul = |a: u32, b: u32| -> u32 {
        let t = u64::from(a) * u64::from(b);
        let m = (t as u32).wrapping_mul(ninv);
        let u = ((t + u64::from(m) * u64::from(P)) >> 32) as u32;
        if u >= P { u - P } else { u }
    };
    let mut x = seed % P;
    let y = (seed ^ 0x9e37_79b9) % P;
    for _ in 0..iters {
        x = mmul(x, y);
    }
    x
}

async fn rate(gpu: &Gpu, label: &str, source: String) {
    let program = match Program::compile_async(gpu, label, source).await {
        Ok(p) => p,
        Err(e) => {
            println!("  {label}: did not compile: {e}");
            return;
        }
    };
    let seeds: Vec<u32> = (0..THREADS)
        .map(|i| i.wrapping_mul(2_654_435_761).wrapping_add(12345))
        .collect();
    let params = [THREADS, ITERS, P, neg_inv32(P)];
    let groups = THREADS / 64;
    // Warm-up, and a correctness check against the CPU chain on the first threads.
    let out = program
        .run_async(gpu, &params, &[&seeds], THREADS as usize, groups)
        .await
        .expect("warm-up run");
    for (i, (&got, &seed)) in out.iter().zip(&seeds).take(8).enumerate() {
        assert_eq!(
            got,
            cpu_chain(seed, ITERS),
            "{label}: thread {i} disagrees with the CPU"
        );
    }
    let t = Instant::now();
    program
        .run_async(gpu, &params, &[&seeds], THREADS as usize, groups)
        .await
        .expect("timed run");
    let secs = t.elapsed().as_secs_f64();
    let mults = f64::from(THREADS) * f64::from(ITERS);
    println!(
        "  {label}: {secs:.3} s for {mults:.2e} Montgomery multiplies = {:.2e} per second (wall time, includes a 4 MiB upload and readback)",
        mults / secs
    );
}

fn main() {
    let gpu = match gpu_env::open() {
        Ok(g) => g,
        Err(e) => {
            println!("no adapter: {e}");
            return;
        }
    };
    let l = gpu.device.limits();
    println!("adapter: {}", gpu.describe());
    println!(
        "  SHADER_INT64: {}  subgroups: {}",
        gpu.has_int64, gpu.has_subgroups
    );
    println!(
        "  max_storage_buffer_binding_size: {} bytes",
        l.max_storage_buffer_binding_size
    );
    println!("  max_buffer_size: {} bytes", l.max_buffer_size);
    println!(
        "  max_compute_workgroup_storage_size: {} bytes",
        l.max_compute_workgroup_storage_size
    );
    println!(
        "  max_compute_invocations_per_workgroup: {}",
        l.max_compute_invocations_per_workgroup
    );
    println!(
        "  max_compute_workgroup_size_x: {}",
        l.max_compute_workgroup_size_x
    );
    println!(
        "  max_compute_workgroups_per_dimension: {}",
        l.max_compute_workgroups_per_dimension
    );
    pollster::block_on(async {
        println!("32-bit Montgomery multiply (p = {P}), {THREADS} threads x {ITERS} iterations:");
        if gpu.has_int64 {
            // naga accepts `u64` only after `enable wgpu_int64;`, which must open the module.
            let src = format!("enable wgpu_int64;\n{}", template("", NATIVE_MMUL));
            rate(&gpu, "native (u64 product)", src).await;
        } else {
            println!("  native (u64 product): adapter lacks SHADER_INT64");
        }
        rate(
            &gpu,
            "portable (16-bit halves)",
            template(PORTABLE_MUL32, PORTABLE_MMUL),
        )
        .await;
    });
}
