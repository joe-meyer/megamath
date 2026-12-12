//! The GPU Mersenne engine against its CPU twin and `num-bigint`.

mod common;
use megamath::arith::gfq::{M31, M61};
use megamath::arith::mersenne::Ibdwt;
use megamath::executor::gpu::Gpu;
use megamath::executor::gpu::mersenne::{MersenneEngine, prp3_async};
use megamath::kernel::mersenne::requires;
use megamath_support::XorShift64;
use num_bigint::BigUint;

fn open(what: &str) -> Option<Gpu> {
    common::open_gpu_caps(&format!("mersenne engine {what}"), requires())
}

fn random_below(rng: &mut XorShift64, n: &BigUint) -> BigUint {
    let limbs = (n.bits() as usize).div_ceil(32);
    BigUint::new((0..limbs).map(|_| rng.next_u64() as u32).collect()) % n
}

#[test]
fn squarings_match_the_cpu_twin_and_num_bigint() {
    let Some(gpu) = open("squarings") else {
        return;
    };
    let mut rng = XorShift64::new(61);
    for p in [89u32, 127, 521, 1279, 4423, 9689, 86243] {
        let mut engine = pollster::block_on(MersenneEngine::new_async(&gpu, p)).expect("engine");
        let t = Ibdwt::new(p).unwrap();
        let n = t.modulus();
        let x = random_below(&mut rng, &n);
        let words = t.to_words(&x);
        engine.set_words(&gpu, &words).unwrap();
        pollster::block_on(engine.square_async(&gpu, 7)).unwrap();
        let got = pollster::block_on(engine.words_async(&gpu)).unwrap();
        let want = x.modpow(&BigUint::from(128u32), &n);
        assert_eq!(t.value(&got), want, "M{p}: GPU against num-bigint");
        let (t31, t61) = (t.twiddles(M31), t.twiddles(M61));
        let mut cpu = words;
        for _ in 0..7 {
            t.square(&mut cpu, &t31, &t61).unwrap();
        }
        assert_eq!(t.value(&cpu), want, "M{p}: CPU twin against num-bigint");
    }
}

/// Many squarings at small `n` take many submissions; each stays within the dispatch budget.
#[test]
fn many_squarings_at_small_lengths_match_num_bigint() {
    let Some(gpu) = open("many squarings") else {
        return;
    };
    let mut rng = XorShift64::new(89);
    for p in [89u32, 521] {
        let mut engine = pollster::block_on(MersenneEngine::new_async(&gpu, p)).expect("engine");
        let t = Ibdwt::new(p).unwrap();
        let n = t.modulus();
        let x = random_below(&mut rng, &n);
        engine.set_words(&gpu, &t.to_words(&x)).unwrap();
        pollster::block_on(engine.square_async(&gpu, 100_000)).unwrap();
        let got = pollster::block_on(engine.words_async(&gpu)).unwrap();
        let mut want = x;
        for _ in 0..100_000 {
            want = &want * &want % &n;
        }
        assert_eq!(t.value(&got), want, "M{p}: 100,000 squarings");
    }
}

#[test]
fn prp3_gives_the_known_answers_on_the_gpu() {
    let Some(gpu) = open("known answers") else {
        return;
    };
    for p in [521u32, 607, 1279, 2203, 2281, 3217, 4253, 4423] {
        let v = pollster::block_on(prp3_async(&gpu, p, |_, _| {})).unwrap();
        assert_eq!(v, BigUint::from(9u32), "M{p} is prime");
    }
    for p in [523u32, 9691] {
        let n = (BigUint::from(1u32) << p) - 1u32;
        let want = BigUint::from(3u32).modpow(&(BigUint::from(1u32) << p), &n);
        let got = pollster::block_on(prp3_async(&gpu, p, |_, _| {})).unwrap();
        assert_eq!(got, want, "M{p}");
        assert_ne!(got, BigUint::from(9u32), "M{p} is composite");
    }
}

#[test]
fn the_engine_refuses_what_it_cannot_do() {
    let Some(gpu) = open("refusals") else {
        return;
    };
    assert!(pollster::block_on(MersenneEngine::new_async(&gpu, 63)).is_err());
    assert!(pollster::block_on(MersenneEngine::new_async(&gpu, 300_000_000)).is_err());
    let mut engine = pollster::block_on(MersenneEngine::new_async(&gpu, 1279)).unwrap();
    let err = engine.set_words(&gpu, &[0; 3]).unwrap_err();
    assert!(err.contains("words"), "{err}");
    // A word outside its balanced range is an argument error: refused, and the engine stays usable.
    let t = Ibdwt::new(1279).unwrap();
    let mut words = vec![0i32; t.n()];
    words[0] = 1 << (t.bits(0) - 1);
    let err = engine.set_words(&gpu, &words).unwrap_err();
    assert!(err.contains("word 0"), "{err}");
    words[0] = -(1 << (t.bits(0) - 1));
    engine.set_words(&gpu, &words).unwrap();
    let Some(other) = open("second device") else {
        return;
    };
    let err = pollster::block_on(engine.square_async(&other, 1)).unwrap_err();
    assert!(err.contains("another device"), "{err}");
}

#[test]
fn a_lost_device_errs_and_then_refuses() {
    let Some(gpu) = open("device loss") else {
        return;
    };
    let mut engine = pollster::block_on(MersenneEngine::new_async(&gpu, 4423)).unwrap();
    gpu.device.destroy();
    assert!(pollster::block_on(engine.square_async(&gpu, 10)).is_err());
    let err = pollster::block_on(engine.words_async(&gpu)).unwrap_err();
    assert!(err.contains("failed earlier"), "{err}");
}

/// The advertised range, at 2^18, 2^20 and 2^23 points: two squarings on the GPU against two of the CPU
/// twin, word for word (and at 2^18 also against `num-bigint`).
#[test]
#[ignore = "manual: large lengths, minutes"]
fn large_lengths_match_the_cpu_twin() {
    let Some(gpu) = open("large lengths") else {
        return;
    };
    let mut rng = XorShift64::new(23);
    for (p, log2n) in [(6_000_001u32, 18u32), (20_000_001, 20), (259_999_999, 23)] {
        let t = Ibdwt::new(p).unwrap();
        assert_eq!(t.log2n(), log2n, "p {p}");
        let start = std::time::Instant::now();
        let mut engine = pollster::block_on(MersenneEngine::new_async(&gpu, p)).expect("engine");
        eprintln!(
            "p {p}, 2^{log2n} points: engine built in {:.1?}",
            start.elapsed()
        );
        let x = random_below(&mut rng, &t.modulus());
        let words = t.to_words(&x);
        engine.set_words(&gpu, &words).unwrap();
        let start = std::time::Instant::now();
        pollster::block_on(engine.square_async(&gpu, 2)).unwrap();
        let got = pollster::block_on(engine.words_async(&gpu)).unwrap();
        eprintln!(
            "p {p}: 2 squarings and read back on the GPU in {:.1?}",
            start.elapsed()
        );
        let start = std::time::Instant::now();
        let (t31, t61) = (t.twiddles(M31), t.twiddles(M61));
        let mut cpu = words;
        for _ in 0..2 {
            t.square(&mut cpu, &t31, &t61).unwrap();
        }
        eprintln!(
            "p {p}: 2 squarings on the CPU twin in {:.1?}",
            start.elapsed()
        );
        assert!(got == cpu, "p {p}: GPU words differ from the CPU twin");
        if log2n == 18 {
            // num-bigint's division is quadratic, so reduce by folding: 2^p = 1.
            let fold = |v: BigUint| {
                let mask = t.modulus();
                let mut v = v;
                while v.bits() > u64::from(p) {
                    v = (&v & &mask) + (&v >> p);
                }
                if v == mask { BigUint::from(0u32) } else { v }
            };
            let sq = fold(&x * &x);
            assert_eq!(t.value(&got), fold(&sq * &sq), "p {p}");
        }
        eprintln!("p {p}: 2^{log2n} points match");
    }
}

#[test]
#[ignore = "manual: minutes on a fast GPU"]
fn m756839_is_a_probable_prime() {
    let Some(gpu) = open("M756839") else {
        return;
    };
    let v = pollster::block_on(prp3_async(&gpu, 756_839, |done, total| {
        eprintln!("{done} / {total}")
    }))
    .unwrap();
    assert_eq!(v, BigUint::from(9u32));
}
