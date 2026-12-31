//! The GPU huge multiply against `num-bigint`, the CPU transform and the residue checks.

mod common;
use megamath::arith::hugeint::ntt;
use megamath::executor::gpu::Gpu;
use megamath::executor::gpu::hugemul::HugeMul;
use megamath::kernel::Int64Mode;
use megamath::kernel::multiply::requires;
use megamath::scheme::Caps;
use megamath_support::XorShift64;
use num_bigint::BigUint;

fn open(what: &str) -> Option<(Gpu, HugeMul)> {
    let gpu = common::open_gpu_caps(
        &format!("huge multiply {what}"),
        requires(Int64Mode::Native),
    )?;
    let mul = pollster::block_on(HugeMul::new_async(&gpu)).expect("compile the stages");
    Some((gpu, mul))
}

/// Operands that stress carries (all ones, a lone top bit, alternating words) and random ones.
fn operand(rng: &mut XorShift64, limbs: usize, kind: usize) -> Vec<u32> {
    match kind % 6 {
        0 => vec![u32::MAX; limbs],
        1 => {
            let mut v = vec![0; limbs];
            v[limbs - 1] = 0x8000_0000;
            v
        }
        2 => (0..limbs)
            .map(|i| if i % 2 == 0 { u32::MAX } else { 0 })
            .collect(),
        3 => {
            let mut v = vec![0; limbs];
            v[0] = 1;
            v
        }
        _ => (0..limbs).map(|_| rng.next_u64() as u32).collect(),
    }
}

fn expected(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut d = (BigUint::from_slice(a) * BigUint::from_slice(b)).to_u32_digits();
    d.resize(a.len() + b.len(), 0);
    d
}

fn check(gpu: &Gpu, mul: &HugeMul, a: &[u32], b: &[u32], what: &str) {
    let got = pollster::block_on(mul.mul_limbs_async(gpu, a, b)).expect("mul_limbs");
    let want = expected(a, b);
    if got != want {
        let at = got.iter().zip(&want).position(|(g, w)| g != w);
        panic!(
            "{what}: {}x{} limbs differ from num-bigint (lengths {} / {}, first difference at {at:?})",
            a.len(),
            b.len(),
            got.len(),
            want.len()
        );
    }
}

#[test]
fn products_match_num_bigint_at_every_boundary_size() {
    let Some((gpu, mul)) = open("boundaries") else {
        return;
    };
    let mut rng = XorShift64::new(31);
    let mut pairs = vec![
        (1, 1),
        (1, 2),
        (2, 1),
        (2, 2),
        (1, 300),
        (300, 1),
        (3, 5),
        (16, 16),
        (31, 33),
        (100, 3),
        (999, 1000),
        (4096, 5000),
    ];
    // Convolution lengths straddling every power of two (the transform length changes there).
    for k in 2..=12 {
        let n = 1usize << k;
        pairs.push((n / 2, n / 2 + 1)); // conv = n
        pairs.push((n / 2, n / 2 + 2)); // conv = n + 1
        pairs.push((n / 2 + 1, n / 2 + 1)); // conv = n + 1
        pairs.push((n / 2, n / 2)); // conv = n - 1
    }
    for (a, b) in pairs {
        for kind in [0, 1, 2, 3, 4, 5] {
            let (x, y) = (operand(&mut rng, a, kind), operand(&mut rng, b, kind + 1));
            check(&gpu, &mul, &x, &y, &format!("kind {kind}"));
        }
    }
}

/// The emulated form (pairs of `u32`, what a browser runs) gives the native form's products exactly,
/// and `num-bigint`'s, at sizes with no head pass, one and two, including the longest carry chains;
/// the device's default form is the native one.
#[test]
fn emulated_products_match_native_and_num_bigint() {
    let Some((gpu, native)) = open("emulated against native") else {
        return;
    };
    assert_eq!(native.int64_mode(), Int64Mode::Native);
    let emulated = pollster::block_on(HugeMul::new_in_async(&gpu, Int64Mode::Emulated))
        .expect("compile the emulated stages");
    assert_eq!(emulated.int64_mode(), Int64Mode::Emulated);
    let mut rng = XorShift64::new(76);
    for (la, lb) in [
        (1usize, 1usize),
        (5, 3),
        (33, 70),
        (1024, 1025),
        (5000, 3000),
        (70_000, 65_536),
        (300_000, 262_145),
    ] {
        for kind in 0..6 {
            let (a, b) = (operand(&mut rng, la, kind), operand(&mut rng, lb, kind + 1));
            let want = pollster::block_on(native.mul_limbs_async(&gpu, &a, &b)).expect("native");
            let got = pollster::block_on(emulated.mul_limbs_async(&gpu, &a, &b)).expect("emulated");
            assert!(
                got == want,
                "{la}x{lb} kind {kind}: emulated differs from native"
            );
            if la <= 70_000 {
                assert!(
                    got == expected(&a, &b),
                    "{la}x{lb} kind {kind}: against num-bigint"
                );
            }
        }
    }
}

/// With the residue check on, right products come back unchanged at sizes with and without head
/// passes, including the longest carry chains.
#[test]
fn checked_products_match_num_bigint() {
    let Some((gpu, mul)) = open("checked products") else {
        return;
    };
    let mul = mul.with_check(true);
    assert!(mul.checks());
    let mut rng = XorShift64::new(74);
    for (la, lb) in [
        (1usize, 1usize),
        (33, 70),
        (1000, 1000),
        (5000, 3000),
        (70_000, 65_536),
    ] {
        for kind in 0..3 {
            let (a, b) = (operand(&mut rng, la, kind), operand(&mut rng, lb, kind + 1));
            check(&gpu, &mul, &a, &b, &format!("checked kind {kind}"));
        }
    }
}

/// A product corrupted after the GPU computed it (one flipped bit, as a faulty device or transfer
/// would) is an error with the check on, and comes back wrong with it off; the corruption is
/// one-shot, so the next product is right either way.
#[test]
fn the_residue_check_catches_a_corrupted_product() {
    let Some((gpu, mul)) = open("corrupted product") else {
        return;
    };
    let mut rng = XorShift64::new(75);
    let (a, b) = (operand(&mut rng, 4000, 5), operand(&mut rng, 3000, 5));
    let want = expected(&a, &b);
    mul.corrupt_next_product();
    let wrong = pollster::block_on(mul.mul_limbs_async(&gpu, &a, &b)).expect("unchecked");
    assert_ne!(wrong, want, "the hook corrupts the product");
    let mul = mul.with_check(true);
    mul.corrupt_next_product();
    let err = pollster::block_on(mul.mul_limbs_async(&gpu, &a, &b)).unwrap_err();
    assert!(err.contains("residue check"), "{err}");
    check(&gpu, &mul, &a, &b, "after a caught corruption");
}

#[test]
fn a_chain_of_carries_through_all_ones_is_exact() {
    // (2^k - 1)^2 = 2^2k - 2^(k+1) + 1: a long run of 0xFFFFFFFF words that a carry must cross.
    let Some((gpu, mul)) = open("all-ones carries") else {
        return;
    };
    for limbs in [1usize, 2, 63, 64, 65, 4095, 4096, 4097, 100_000] {
        let x = vec![u32::MAX; limbs];
        check(&gpu, &mul, &x, &x, "all ones squared");
        let mut y = vec![0u32; limbs];
        y[0] = 1;
        check(&gpu, &mul, &x, &y, "all ones times one");
    }
}

#[test]
fn repeated_and_alternating_sizes_stay_exact() {
    // The multiply keeps the buffers and bind groups of the last size: a product of the same size
    // reuses them with new operands, and a product of another size replaces them. Each case must
    // see only its own operands, whatever ran before it.
    let Some((gpu, mul)) = open("repeated sizes") else {
        return;
    };
    let mut rng = XorShift64::new(37);
    let sizes = [
        (679usize, 679usize),
        (679, 679),
        (679, 679),
        (3000, 2000),
        (679, 679),
        (2000, 3000),
        (3000, 2000),
        (1, 5),
        (679, 679),
    ];
    for (i, &(a, b)) in sizes.iter().enumerate() {
        let (x, y) = (operand(&mut rng, a, i), operand(&mut rng, b, i + 4));
        check(&gpu, &mul, &x, &y, &format!("call {i}"));
    }
    // Squaring through the same slice twice, as a Mersenne loop does.
    let mut x = operand(&mut rng, 679, 4);
    for i in 0..5 {
        let got = pollster::block_on(mul.mul_limbs_async(&gpu, &x, &x)).expect("square");
        assert_eq!(got, expected(&x, &x), "square {i}");
        x = got[..679].to_vec();
    }
}

#[test]
fn zero_operands_give_zero_products_of_the_right_width() {
    let Some((gpu, mul)) = open("zero") else {
        return;
    };
    let got = pollster::block_on(mul.mul_limbs_async(&gpu, &[0, 0, 0], &[5, 6])).unwrap();
    assert_eq!(got, vec![0; 5]);
    let got = pollster::block_on(mul.mul_limbs_async(&gpu, &[], &[5, 6])).unwrap();
    assert_eq!(got, vec![0; 2]);
}

#[test]
fn the_gpu_agrees_with_the_cpu_transform_on_mid_sized_operands() {
    let Some((gpu, mul)) = open("cpu twin") else {
        return;
    };
    let mut rng = XorShift64::new(32);
    for (a, b) in [(20_000usize, 17_000usize), (65_536, 65_536), (1, 70_000)] {
        let (x, y) = (operand(&mut rng, a, 4), operand(&mut rng, b, 4));
        let got = pollster::block_on(mul.mul_limbs_async(&gpu, &x, &y)).unwrap();
        assert_eq!(got, ntt::try_mul(&x, &y).unwrap(), "{a}x{b}");
    }
}

#[test]
fn a_million_decimal_digits_matches_num_bigint() {
    // 1e6 digits = 103,810 limbs per operand.
    let Some((gpu, mul)) = open("1e6 digits") else {
        return;
    };
    let mut rng = XorShift64::new(33);
    let limbs = 103_810;
    let (x, y) = (operand(&mut rng, limbs, 4), operand(&mut rng, limbs, 4));
    check(&gpu, &mul, &x, &y, "random 1e6 digits");
    let ones = vec![u32::MAX; limbs];
    check(&gpu, &mul, &ones, &ones, "all-ones 1e6 digits");
}

/// Pieces forced small, so the split runs on every adapter at sizes `num-bigint` checks: balanced and
/// unbalanced operands, one piece short of a multiple and one past it, and all-ones operands, whose
/// carries cross every piece boundary. With the residue check on too.
#[test]
fn split_products_match_num_bigint() {
    let Some((gpu, mul)) = open("split products") else {
        return;
    };
    let mut rng = XorShift64::new(61);
    let mut mul = mul;
    for (max, pairs) in [
        (2usize, vec![(1usize, 2usize), (5, 3)]),
        (64, vec![(33, 32), (32, 32), (64, 64), (1, 200), (100, 97)]),
        (
            1000,
            vec![(256, 256), (256, 257), (511, 513), (2000, 3), (1300, 700)],
        ),
        (4096, vec![(2048, 2049), (10_000, 9_000), (300, 20_000)]),
        (1 << 16, vec![(100_000, 70_001), (32_769, 32_769)]),
    ] {
        for check_on in [false, true] {
            mul = mul.with_max_piece_limbs(max).with_check(check_on);
            assert_eq!(mul.max_piece_limbs(&gpu), 1 << max.ilog2());
            for &(la, lb) in &pairs {
                for kind in 0..6 {
                    let (a, b) = (operand(&mut rng, la, kind), operand(&mut rng, lb, kind + 1));
                    check(&gpu, &mul, &a, &b, &format!("split at {max}, kind {kind}"));
                }
                let (a, b) = (vec![u32::MAX; la], vec![u32::MAX; lb]);
                check(&gpu, &mul, &a, &b, &format!("split at {max}, all ones"));
            }
        }
    }
}

/// The emulated form splits as the native one does.
#[test]
fn emulated_split_products_match_num_bigint() {
    let Some(gpu) = common::open_gpu_caps("emulated split products", Caps::default()) else {
        return;
    };
    let mul = pollster::block_on(HugeMul::new_in_async(&gpu, Int64Mode::Emulated))
        .expect("compile the emulated stages")
        .with_max_piece_limbs(4096);
    let mut rng = XorShift64::new(62);
    for kind in 0..6 {
        let a = operand(&mut rng, 9_000, kind);
        let b = operand(&mut rng, 5_000, kind + 1);
        check(&gpu, &mul, &a, &b, &format!("emulated, kind {kind}"));
    }
}

/// A device that refuses the memory for a transform gets shorter ones, for that product only, and the
/// product is right; one that refuses down to the shortest transform tried is an error, and the
/// multiply still works afterwards. The first product takes 2^18 points, so two refusals leave 2^16, the
/// shortest tried; the second is too small to retry at all.
#[test]
fn a_refused_allocation_splits_the_product_and_retries() {
    let Some((gpu, mul)) = open("refused allocations") else {
        return;
    };
    let mut rng = XorShift64::new(63);
    let (a, b) = (operand(&mut rng, 150_000, 4), operand(&mut rng, 100_000, 0));
    for refusals in 0..=2 {
        mul.refuse_next_allocations(refusals);
        check(&gpu, &mul, &a, &b, &format!("{refusals} refusals"));
    }
    mul.refuse_next_allocations(3);
    let err = pollster::block_on(mul.mul_limbs_async(&gpu, &a, &b)).unwrap_err();
    assert!(err.contains("65536 points refused"), "{err}");
    check(&gpu, &mul, &a, &b, "after an error");
    let (a, b) = (operand(&mut rng, 3000, 4), operand(&mut rng, 2000, 4));
    mul.refuse_next_allocations(1);
    let err = pollster::block_on(mul.mul_limbs_async(&gpu, &a, &b)).unwrap_err();
    assert!(err.contains("8192 points refused"), "{err}");
    check(&gpu, &mul, &a, &b, "after a small product's error");
}

/// The residue check covers a split product's pieces.
#[test]
fn a_corrupted_piece_is_caught() {
    let Some((gpu, mul)) = open("corrupted piece") else {
        return;
    };
    let mul = mul.with_max_piece_limbs(1024);
    let mut rng = XorShift64::new(64);
    let (a, b) = (operand(&mut rng, 1500, 4), operand(&mut rng, 1200, 4));
    let want = expected(&a, &b);
    mul.corrupt_next_product();
    let wrong = pollster::block_on(mul.mul_limbs_async(&gpu, &a, &b)).expect("unchecked");
    assert_ne!(wrong, want, "the hook corrupts a piece");
    let mul = mul.with_check(true);
    mul.corrupt_next_product();
    let err = pollster::block_on(mul.mul_limbs_async(&gpu, &a, &b)).unwrap_err();
    assert!(err.contains("residue check"), "{err}");
    check(&gpu, &mul, &a, &b, "after a caught corruption");
}

/// Above the length of one transform the automatic choice stays on the GPU: the corruption hook, which
/// only a GPU product consumes, shows in its answer.
#[test]
fn the_automatic_choice_splits_a_long_product_on_the_gpu() {
    use megamath::arith::hugeint::{HugeInt, Thresholds};
    let Some((gpu, mul)) = open("automatic split") else {
        return;
    };
    let mul = mul.with_max_piece_limbs(1 << 14);
    let mut rng = XorShift64::new(65);
    let thresholds = Thresholds::default();
    let (x, y) = (
        operand(&mut rng, thresholds.gpu, 4),
        operand(&mut rng, 3 * thresholds.gpu, 4),
    );
    let auto = |mul: &HugeMul| {
        pollster::block_on(mul.mul_auto_async(&gpu, x.as_slice(), y.as_slice(), &thresholds))
    };
    let want = HugeInt::from_limbs(expected(&x, &y));
    assert_eq!(auto(&mul).unwrap(), want);
    let mul = mul.with_check(true);
    mul.corrupt_next_product();
    let err = auto(&mul).unwrap_err();
    assert!(err.contains("residue check"), "{err}");
}

/// `Gpu::open` asks for the adapter's own buffer limits and no more, a binding never exceeds a buffer,
/// and a device with WebGPU's defaults (`Gpu::from_parts`) still multiplies, within its own limits.
#[test]
fn the_device_has_the_adapters_buffer_limits() {
    let Some((gpu, _)) = open("buffer limits") else {
        return;
    };
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: common::instance_backends_from_env()
            .unwrap_or(megamath::executor::gpu::DEFAULT_INSTANCE_BACKENDS),
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()))
        .into_iter()
        .find(|a| a.get_info() == gpu.info)
        .expect("the open adapter enumerates again");
    let (offered, got) = (adapter.limits(), gpu.device.limits());
    eprintln!(
        "adapter: binding {} bytes, buffer {} bytes; one product: {} limbs",
        offered.max_storage_buffer_binding_size,
        offered.max_buffer_size,
        HugeMul::max_product_limbs(&gpu)
    );
    assert_eq!(got.max_buffer_size, offered.max_buffer_size);
    assert_eq!(
        got.max_storage_buffer_binding_size,
        offered
            .max_storage_buffer_binding_size
            .min(offered.max_buffer_size)
    );
    let words = (got.max_storage_buffer_binding_size / 4).min(ntt::MAX_LEN as u64);
    assert_eq!(HugeMul::max_product_limbs(&gpu), 1 << words.ilog2());

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: gpu.device.features(),
        ..Default::default()
    }))
    .expect("a device with the default limits");
    let small = Gpu::from_parts(gpu.info.clone(), gpu.has_subgroups, device, queue);
    assert_eq!(HugeMul::max_product_limbs(&small), 1 << 25);
    let mul = pollster::block_on(HugeMul::new_async(&small)).expect("compile the stages");
    let mut rng = XorShift64::new(66);
    let (a, b) = (operand(&mut rng, 5000, 4), operand(&mut rng, 4000, 4));
    check(&small, &mul, &a, &b, "default limits");
}

#[test]
fn a_device_without_int64_runs_the_emulated_form_and_refuses_the_native_one() {
    // Only meaningful on an adapter that lacks SHADER_INT64 (for instance DX12 on the AMD card the
    // project is developed on, MEGAMATH_BACKEND=Dx12); elsewhere the emulated form is tested against
    // the native one above.
    let Some(gpu) = common::open_gpu_caps("huge multiply without int64", Caps::default()) else {
        return;
    };
    if gpu.has_int64 {
        eprintln!("adapter has SHADER_INT64: nothing to refuse");
        return;
    }
    let err = pollster::block_on(HugeMul::new_in_async(&gpu, Int64Mode::Native))
        .err()
        .expect("must refuse");
    assert!(err.contains("int64"), "{err}");
    let mul = pollster::block_on(HugeMul::new_async(&gpu)).expect("the emulated form");
    assert_eq!(mul.int64_mode(), Int64Mode::Emulated);
    let mut rng = XorShift64::new(77);
    let (a, b) = (operand(&mut rng, 5000, 0), operand(&mut rng, 3000, 3));
    check(&gpu, &mul, &a, &b, "emulated on a device without int64");
}

/// Residue of the limbs modulo `m` (`m` below 2^64): `sum limb_i 2^(32 i) mod m`.
fn residue(limbs: &[u32], m: u64) -> u64 {
    let m128 = u128::from(m);
    let base = (1u128 << 32) % m128;
    let mut acc = 0u128;
    for &l in limbs.iter().rev() {
        acc = (acc * base + u128::from(l)) % m128;
    }
    acc as u64
}

/// `a * b` is checked modulo `m` (below 2^64 + 1) from the residues of its factors.
fn residues_agree(x: &[u32], y: &[u32], product: &[u32], what: &str) {
    for m in [
        u64::MAX,
        2_305_843_009_213_693_951, // 2^61 - 1
        2_305_843_009_213_693_921,
        1_000_000_000_000_000_003,
    ] {
        let want = (u128::from(residue(x, m)) * u128::from(residue(y, m)) % u128::from(m)) as u64;
        assert_eq!(residue(product, m), want, "{what}: residue mod {m}");
    }
    // Modulo 2^64 + 1, which does not fit u64, with u128 arithmetic.
    let m = (1u128 << 64) + 1;
    let res = |l: &[u32]| {
        let base = (1u128 << 32) % m;
        let mut acc = 0u128;
        for &w in l.iter().rev() {
            // acc <= 2^64 and base < 2^32, so acc * base + w stays below 2^97.
            acc = (acc * base + u128::from(w)) % m;
        }
        acc
    };
    // Both residues are at most 2^64, so the product is below 2^128 except in the one case 2^64 * 2^64.
    let want = res(x).checked_mul(res(y)).expect("residues of 2^64 each") % m;
    assert_eq!(res(product), want, "{what}: residue mod 2^64 + 1");
}

/// The manual large runs. `num-bigint` is too slow at this size, so each product is checked by
/// residues: `(a mod m)(b mod m) = (a b) mod m` for 2^64 - 1, 2^64 + 1, 2^61 - 1 and two more moduli.
/// A wrong product would have to agree with the right one modulo all five, which a faulty carry or
/// reconstruction does not do by accident. Cases: random operands of 1e8 decimal digits (10,381,026
/// limbs); all-ones operands of that size (the longest carry chains); all-ones operands of 2^24 limbs,
/// the largest one transform takes with a 128 MiB binding, whose coefficients reach 2^88 (the three
/// primes' product is about 2^90.47).
///
/// Run: `cargo test -p megamath --test hugemul --release -- --ignored --nocapture --test-threads=1`
#[test]
#[ignore = "manual: allocates about 1 GiB of device memory and takes seconds"]
fn a_hundred_million_digits_checks_by_residues() {
    let Some((gpu, mul)) = open("1e8 digits") else {
        return;
    };
    let mut rng = XorShift64::new(34);
    let cases: [(&str, usize, usize); 3] = [
        ("random 1e8 digits", 10_381_026, 4),
        ("all ones, 1e8 digits", 10_381_026, 0),
        ("all ones, 2^24 limbs each", 1 << 24, 0),
    ];
    for (what, limbs, kind) in cases {
        let (x, y) = (
            operand(&mut rng, limbs, kind),
            operand(&mut rng, limbs, kind),
        );
        let started = std::time::Instant::now();
        let product = pollster::block_on(mul.mul_limbs_async(&gpu, &x, &y)).expect(what);
        eprintln!("{what}: {:.3} s", started.elapsed().as_secs_f64());
        assert_eq!(product.len(), 2 * limbs, "{what}");
        residues_agree(&x, &y, &product, what);
    }
}

/// `x` zero-extended to `width` limbs.
fn padded(x: &[u32], width: usize) -> Vec<u32> {
    let mut v = x.to_vec();
    v.resize(width, 0);
    v
}

/// Exact checks at the largest sizes, with no second multiply implementation and no residues:
///
/// - `(2^(32 n) - 1)^2 = 2^(64 n) - 2^(32 n + 1) + 1`, so the product of two all-ones operands is
///   known limb by limb: limb 0 is 1, limbs 1 to n - 1 are 0, limb n is 0xFFFFFFFE and the rest
///   0xFFFFFFFF. Every carry of the transform and the carry resolve is on the path.
/// - `(a + b)^2 = a^2 + 2 a b + b^2` for random `a` and `b`, compared limb for limb. The four
///   products are separate GPU multiplies of different operands, so a fault in the transform, the
///   reconstruction or the carries would have to cancel across all four to pass.
///
/// Sizes: 1e8 decimal digits (10,381,026 limbs); the largest one transform takes (`n` limbs each with
/// `2 n` the product limit, so the all-ones case, with coefficients near 2^89 at 2^26 points; for the
/// identity two limbs fewer, since `a + b` has a limb more and its square must fit as well); and two
/// sizes past it that are split, into two products and into four or six.
///
/// Run: `cargo test -p megamath --test hugemul --release -- --ignored --nocapture --test-threads=1`
#[test]
#[ignore = "manual: allocates about 2 GiB of device memory and several GiB of the host's, and takes seconds"]
fn the_largest_products_are_exact() {
    let Some((gpu, mul)) = open("largest exact") else {
        return;
    };
    let max = HugeMul::max_product_limbs(&gpu);
    eprintln!(
        "device admits products of up to {max} limbs ({} bytes)",
        4 * max
    );
    let mut rng = XorShift64::new(55);

    for n in [10_381_026, max / 2, max / 2 + 1_000_003, max] {
        let ones = vec![u32::MAX; n];
        let started = std::time::Instant::now();
        let product = pollster::block_on(mul.mul_limbs_async(&gpu, &ones, &ones)).expect("ones");
        eprintln!(
            "all ones, {n} limbs each: {:.3} s",
            started.elapsed().as_secs_f64()
        );
        assert_eq!(product.len(), 2 * n);
        assert_eq!(product[0], 1, "limb 0");
        assert!(product[1..n].iter().all(|&l| l == 0), "limbs 1..n are zero");
        assert_eq!(product[n], 0xFFFF_FFFE, "limb n");
        assert!(
            product[n + 1..].iter().all(|&l| l == u32::MAX),
            "limbs above n are all ones"
        );
    }

    for n in [10_381_026, max / 2 - 2, max / 2 + 1_000_003, max] {
        let (a, b) = (operand(&mut rng, n, 4), operand(&mut rng, n, 4));
        let width = 2 * n + 2;
        let sum = padded(
            &megamath::arith::hugeint::limbs::add(&padded(&a, n + 1), &padded(&b, n + 1)).0,
            n + 1,
        );
        let started = std::time::Instant::now();
        let mut products = Vec::new();
        for (x, y) in [(&sum, &sum), (&a, &a), (&b, &b), (&a, &b)] {
            products.push(pollster::block_on(mul.mul_limbs_async(&gpu, x, y)).expect("product"));
        }
        eprintln!(
            "identity, {n} random limbs each (4 products): {:.3} s",
            started.elapsed().as_secs_f64()
        );
        let [square_of_sum, aa, bb, ab] = <[Vec<u32>; 4]>::try_from(products).unwrap();
        let add = |x: &[u32], y: &[u32]| {
            let (out, carry) =
                megamath::arith::hugeint::limbs::add(&padded(x, width), &padded(y, width));
            assert!(!carry, "the sum fits {width} limbs");
            out
        };
        let rhs = add(&add(&aa, &bb), &add(&ab, &ab));
        assert_eq!(square_of_sum.len(), width);
        let at = square_of_sum.iter().zip(&rhs).position(|(l, r)| l != r);
        assert_eq!(
            at, None,
            "(a+b)^2 differs from a^2 + 2ab + b^2 at limb {at:?} ({n} limbs)"
        );
    }
}

/// A device whose memory really is full: buffers fill it until it refuses one, a few are given back, and
/// a product that needs more than those is split until it fits, instead of failing.
///
/// Run: `cargo test -p megamath --test hugemul --release -- --ignored --nocapture --test-threads=1 full_device`
#[test]
#[ignore = "manual: fills the device's memory"]
fn a_product_on_a_full_device_is_split() {
    const FILLER: u64 = 128 << 20;
    let Some((gpu, mul)) = open("full device") else {
        return;
    };
    let refused = |scope: wgpu::ErrorScopeGuard| pollster::block_on(scope.pop()).is_some();
    let mut fillers = Vec::new();
    while fillers.len() < 1024 {
        let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("filler"),
            size: FILLER,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        if refused(scope) {
            break;
        }
        fillers.push(buffer);
    }
    eprintln!(
        "the device took {} MiB",
        (fillers.len() as u64 * FILLER) >> 20
    );
    fillers.truncate(fillers.len().saturating_sub(4));
    let n = 10_381_026;
    let ones = vec![u32::MAX; n];
    let started = std::time::Instant::now();
    let product = pollster::block_on(mul.mul_limbs_async(&gpu, &ones, &ones)).expect("split");
    eprintln!(
        "all ones, {n} limbs each: {:.3} s",
        started.elapsed().as_secs_f64()
    );
    assert_eq!(product[0], 1);
    assert!(product[1..n].iter().all(|&l| l == 0));
    assert_eq!(product[n], 0xFFFF_FFFE);
    assert!(product[n + 1..].iter().all(|&l| l == u32::MAX));
    drop(fillers);
}

/// The CPU ladder past the largest single transform: operands of 2^25 + 1 limbs (about 3.2e8 decimal
/// digits each) have a convolution of 2^26 + 1 points, one over what the primes support, so
/// `mul_limbs` splits the longer operand (this is the path that used to fall back to Karatsuba).
/// Random operands are checked by residues; all-ones operands exactly. Single thread, minutes, and
/// about 2 GiB of memory.
///
/// Run: `cargo test -p megamath --test hugemul --release -- --ignored --nocapture --test-threads=1 beyond_one_cpu`
#[test]
#[ignore = "manual: single thread, minutes, about 2 GiB of memory"]
fn a_product_beyond_one_cpu_transform_is_split_and_checked() {
    use megamath::arith::hugeint::{Thresholds, mul_limbs};
    let n = (1usize << 25) + 1;
    assert!(
        ntt::check_len(n, n).is_err(),
        "this size must need the split"
    );
    let mut rng = XorShift64::new(77);

    let ones = vec![u32::MAX; n];
    let started = std::time::Instant::now();
    let product = mul_limbs(&ones, &ones, &Thresholds::default());
    eprintln!(
        "all ones, {n} limbs each: {:.1} s",
        started.elapsed().as_secs_f64()
    );
    assert_eq!(product.len(), 2 * n);
    assert_eq!(product[0], 1, "limb 0");
    assert!(product[1..n].iter().all(|&l| l == 0), "limbs 1..n are zero");
    assert_eq!(product[n], 0xFFFF_FFFE, "limb n");
    assert!(
        product[n + 1..].iter().all(|&l| l == u32::MAX),
        "limbs above n"
    );
    drop((product, ones));

    let (x, y) = (operand(&mut rng, n, 4), operand(&mut rng, n, 4));
    let started = std::time::Instant::now();
    let product = mul_limbs(&x, &y, &Thresholds::default());
    eprintln!(
        "random, {n} limbs each: {:.1} s",
        started.elapsed().as_secs_f64()
    );
    assert_eq!(product.len(), 2 * n);
    residues_agree(&x, &y, &product, "random, split on the CPU");
}

#[test]
fn the_front_door_accepts_every_kind_of_operand_and_keeps_the_sign() {
    use num_bigint::BigInt;
    let Some((gpu, mul)) = open("front door") else {
        return;
    };
    let mut rng = XorShift64::new(35);
    let x = BigInt::from(BigUint::from_slice(&operand(&mut rng, 3000, 4)));
    let y = -BigInt::from(BigUint::from_slice(&operand(&mut rng, 2000, 4)));
    let got = pollster::block_on(mul.mul_async(&gpu, &x, &y)).unwrap();
    assert!(got.is_negative());
    assert_eq!(BigInt::from(&got), &x * &y);
    // Small and mixed operand types, and a zero (never negative).
    let got = pollster::block_on(mul.mul_async(&gpu, 6u32, -7i64)).unwrap();
    assert_eq!(BigInt::from(&got), BigInt::from(-42));
    let got = pollster::block_on(mul.mul_async(&gpu, -5i64, 0u32)).unwrap();
    assert!(got.is_zero() && !got.is_negative());
}

#[test]
fn the_automatic_choice_agrees_on_both_sides_of_every_threshold() {
    use megamath::arith::hugeint::{HugeInt, Thresholds};
    let Some((gpu, mul)) = open("automatic choice") else {
        return;
    };
    let mut rng = XorShift64::new(36);
    // Every rung: schoolbook below 64, Karatsuba from 64, `num-bigint` from 200, the transform from
    // 512, the GPU from 1000.
    let thresholds = Thresholds {
        karatsuba: 64,
        bigint: 200,
        ntt: 512,
        gpu: 1000,
    };
    for (a, b) in [
        (5usize, 5usize),
        (63, 64),
        (64, 64),
        (199, 300),
        (200, 200),
        (511, 600),
        (512, 512),
        (999, 2000),
        (1000, 1000),
        (1001, 5000),
        (5000, 40),
    ] {
        let (x, y) = (operand(&mut rng, a, 4), operand(&mut rng, b, 4));
        let want = HugeInt::from(BigUint::from_slice(&x) * BigUint::from_slice(&y));
        let got =
            pollster::block_on(mul.mul_auto_async(&gpu, x.as_slice(), y.as_slice(), &thresholds))
                .unwrap();
        assert_eq!(got, want, "{a}x{b}");
    }
}
