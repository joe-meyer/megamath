//! Stopping, saving and resuming the checked Mersenne test, against uninterrupted runs and `num-bigint`.

mod common;
use megamath::arith::mersenne::Ibdwt;
use megamath::executor::gpu::Gpu;
use megamath::executor::gpu::mersenne::{
    CheckOptions, Checkpoint, Control, Fault, FaultTarget, MersenneEngine, Progress, Prp3Outcome,
    Prp3Report, StopAt, prp3_run_async, prp3_run_on_async,
};
use megamath::kernel::Int64Mode;
use megamath::kernel::mersenne::requires;
use num_bigint::BigUint;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

const HASH_BYTES: usize = 32;

fn open(what: &str) -> Option<Gpu> {
    common::open_gpu_caps(
        &format!("mersenne checkpoint {what}"),
        requires(Int64Mode::Native),
    )
}

fn opts(block: u32, blocks_per_verify: u32) -> CheckOptions {
    CheckOptions {
        block,
        blocks_per_verify,
        ..CheckOptions::default()
    }
}

/// `3^(2^k) mod 2^p - 1`.
fn state_after(p: u32, k: u64) -> BigUint {
    let n = (BigUint::from(1u32) << p) - 1u32;
    (0..k).fold(BigUint::from(3u32), |x, _| &x * &x % &n)
}

/// The Gerbicz-Li check product after `k` squarings in blocks of `block`.
fn check_after(p: u32, k: u64, block: u64) -> BigUint {
    let n = (BigUint::from(1u32) << p) - 1u32;
    (0..=k / block).fold(BigUint::from(1u32), |d, t| {
        d * state_after(p, t * block) % &n
    })
}

fn run(
    gpu: &Gpu,
    p: u32,
    from: Option<&Checkpoint>,
    o: &CheckOptions,
    hook: impl FnMut(&Progress) -> Control,
) -> Result<Prp3Outcome, String> {
    pollster::block_on(prp3_run_async(gpu, p, from, o, hook, |_| {}))
}

fn stopped(outcome: Result<Prp3Outcome, String>) -> Checkpoint {
    match outcome.expect("the run") {
        Prp3Outcome::Stopped(c) => c,
        Prp3Outcome::Finished(r) => panic!("finished: {r:?}"),
    }
}

fn finished(outcome: Result<Prp3Outcome, String>) -> Prp3Report {
    match outcome.expect("the run") {
        Prp3Outcome::Finished(r) => r,
        Prp3Outcome::Stopped(c) => panic!("stopped after {} squarings", c.iterations()),
    }
}

fn stop_after(k: u64) -> impl FnMut(&Progress) -> Control {
    move |at| StopAt::any(&[StopAt::Iterations(k)], at)
}

fn go_on(_: &Progress) -> Control {
    Control::Continue
}

/// `bytes` with one bit of byte `at` flipped and the hash made to match again.
fn forged(bytes: &[u8], at: usize) -> Vec<u8> {
    let mut out = bytes.to_vec();
    out[at] ^= 1;
    let body = out.len() - HASH_BYTES;
    let hash = blake3::hash(&out[..body]);
    out[body..].copy_from_slice(hash.as_bytes());
    out
}

/// Saves after the first block, after the early verification's block, in the middle of a verify
/// interval, on a scheduled verification and before the last block (1279 in blocks of 10 is 128
/// blocks). The run goes on to its end, and each checkpoint, through its bytes and in a new engine, ends
/// there too.
#[test]
fn a_saved_run_goes_on_and_every_save_resumes_to_the_same_end() {
    let Some(gpu) = open("save and resume") else {
        return;
    };
    let p = 1279u32;
    let at_saves = [10u64, 20, 330, 500, 1270];
    let mut saved = Vec::new();
    let whole = finished(pollster::block_on(prp3_run_async(
        &gpu,
        p,
        None,
        &opts(10, 25),
        |at| {
            if at_saves.contains(&at.done) {
                Control::Save
            } else {
                Control::Continue
            }
        },
        |c| saved.push(c),
    )));
    assert_eq!((&whole.residue, whole.errors), (&BigUint::from(9u32), 0));
    assert_eq!(
        saved.iter().map(Checkpoint::iterations).collect::<Vec<_>>(),
        at_saves
    );
    for c in &saved {
        let k = c.iterations();
        assert_eq!(*c.residue(), state_after(p, k), "at {k}");
        assert_eq!(*c.check_product(), check_after(p, k, 10), "at {k}");
        let back = Checkpoint::from_bytes(&c.to_bytes()).unwrap();
        assert_eq!(back, *c);
        let r = finished(run(&gpu, p, Some(&back), &back.options(), go_on));
        assert_eq!((&r.residue, r.errors), (&whole.residue, 0), "from {k}");
        assert!(r.verifications > c.verifications(), "from {k}");
    }
}

/// The same residue as an uninterrupted run where it is not 9: a composite, stopped inside a verify
/// interval.
#[test]
fn a_resumed_run_of_a_composite_gives_its_residue() {
    let Some(gpu) = open("composite") else {
        return;
    };
    let p = 1283u32;
    let want = state_after(p, u64::from(p));
    assert_ne!(want, BigUint::from(9u32));
    let c = stopped(run(&gpu, p, None, &opts(10, 25), stop_after(330)));
    assert_eq!((c.iterations(), c.residue()), (330, &state_after(p, 330)));
    let r = finished(run(&gpu, p, Some(&c), &c.options(), go_on));
    assert_eq!((r.residue, r.errors), (want, 0));
}

/// Every call does 400 squarings more; the counts are of the whole test.
#[test]
fn a_run_in_many_pieces_ends_as_one() {
    let Some(gpu) = open("pieces") else {
        return;
    };
    let p = 1279u32;
    let mut outcome = run(&gpu, p, None, &opts(20, 1000), stop_after(400));
    for k in 1..=3u64 {
        let c = stopped(outcome);
        assert_eq!(c.iterations(), 400 * k);
        let mut seen = Vec::new();
        outcome = run(&gpu, p, Some(&c), &c.options(), |at| {
            seen.push((at.started, at.done));
            StopAt::any(&[StopAt::Iterations(400)], at)
        });
        assert_eq!(seen[0], (400 * k, 400 * k + 20));
    }
    let r = finished(outcome);
    assert_eq!((r.residue, r.errors), (BigUint::from(9u32), 0));
    // The first call verifies after blocks 2 and 20, the next two after their first and last, and the
    // fourth after its first (block 61) and the last (64).
    assert_eq!(r.verifications, 8);
}

#[test]
fn the_stop_rules_stop_within_a_block() {
    let Some(gpu) = open("stop rules") else {
        return;
    };
    let p = 1279u32;
    let o = opts(50, 1000);
    let mut blocks = Vec::new();
    let c = stopped(run(&gpu, p, None, &o, |at| {
        blocks.push(*at);
        StopAt::any(&[StopAt::Iterations(151)], at)
    }));
    assert_eq!(c.iterations(), 200);
    for (n, want) in [(0u64, 50u64), (1, 50), (50, 50), (51, 100), (149, 150)] {
        let first = blocks.iter().find(|at| StopAt::Iterations(n).reached(at));
        assert_eq!(first.map(|at| at.done), Some(want), "a target of {n}");
    }

    let budget = Duration::from_millis(30);
    let mut times = Vec::new();
    let c = stopped(run(&gpu, 4423, None, &opts(1, 10_000), |at| {
        times.push(at.elapsed);
        StopAt::any(&[StopAt::Elapsed(budget)], at)
    }));
    let (last, before) = times.split_last().unwrap();
    assert_eq!(c.iterations(), times.len() as u64);
    assert!(*last >= budget);
    assert!(before.iter().all(|t| *t < budget));

    let flag = Arc::new(AtomicBool::new(false));
    let rules = [
        StopAt::Flag(flag.clone()),
        StopAt::Elapsed(Duration::from_secs(3600)),
        StopAt::Iterations(1000),
    ];
    let c = stopped(run(&gpu, p, None, &o, |at| {
        if at.done == 250 {
            flag.store(true, Ordering::Relaxed);
        }
        StopAt::any(&rules, at)
    }));
    assert_eq!(c.iterations(), 250);
}

/// A stop or a save at the last block is too late: the test is over.
#[test]
fn a_stop_at_the_last_block_finishes() {
    let Some(gpu) = open("last block") else {
        return;
    };
    for answer in [Control::Stop, Control::Save] {
        let mut saves = 0;
        let r = finished(pollster::block_on(prp3_run_async(
            &gpu,
            1279,
            None,
            &opts(64, 1000),
            |at| {
                if at.done == at.total {
                    answer
                } else {
                    Control::Continue
                }
            },
            |_| saves += 1,
        )));
        assert_eq!(r.residue, BigUint::from(9u32));
        assert_eq!(saves, 0, "{answer:?}");
    }
}

/// A fault in the block the run is asked to stop or save at: the verification fails, so nothing is
/// exported there. The run rolls back to the last verified state (20 squarings) and stops or saves one
/// block on, with the error counted and carried through the resume.
#[test]
fn a_corrupted_state_is_never_exported() {
    let Some(gpu) = open("fault at a stop") else {
        return;
    };
    let p = 1279u32;
    for (target, answer) in [
        (FaultTarget::State, Control::Stop),
        (FaultTarget::Check, Control::Save),
    ] {
        let o = CheckOptions {
            faults: vec![Fault {
                iteration: 55,
                target,
            }],
            ..opts(10, 25)
        };
        let mut asked = false;
        let mut saved = Vec::new();
        let outcome = pollster::block_on(prp3_run_async(
            &gpu,
            p,
            None,
            &o,
            |at| {
                if at.done == 60 && !asked {
                    asked = true;
                    answer
                } else {
                    Control::Continue
                }
            },
            |c| saved.push(c),
        ));
        let c = if answer == Control::Stop {
            stopped(outcome)
        } else {
            let r = finished(outcome);
            assert_eq!((r.residue, r.errors), (BigUint::from(9u32), 1));
            assert_eq!(saved.len(), 1);
            saved.remove(0)
        };
        assert_eq!((c.iterations(), c.errors()), (30, 1), "{target:?}");
        assert_eq!(*c.residue(), state_after(p, 30), "{target:?}");
        assert_eq!(*c.check_product(), check_after(p, 30, 10), "{target:?}");
        let r = finished(run(&gpu, p, Some(&c), &c.options(), go_on));
        assert_eq!((r.residue, r.errors), (BigUint::from(9u32), 1));
    }
}

/// A transient fault in the first block after a resume is redone from the checkpoint.
#[test]
fn a_fault_right_after_a_resume_is_redone() {
    let Some(gpu) = open("fault after a resume") else {
        return;
    };
    let p = 1279u32;
    let c = stopped(run(&gpu, p, None, &opts(10, 25), stop_after(330)));
    let o = CheckOptions {
        faults: vec![Fault {
            iteration: 335,
            target: FaultTarget::State,
        }],
        ..c.options()
    };
    let r = finished(run(&gpu, p, Some(&c), &o, go_on));
    assert_eq!((r.residue, r.errors), (BigUint::from(9u32), 1));
}

#[test]
fn a_damaged_checkpoint_is_refused_or_fails_its_verification() {
    let Some(gpu) = open("damage") else {
        return;
    };
    let p = 1279u32;
    let width = p.div_ceil(8) as usize;
    let c = stopped(run(&gpu, p, None, &opts(10, 25), stop_after(330)));
    let bytes = c.to_bytes();
    let residue = bytes.len() - HASH_BYTES - 2 * width;
    let check = residue + width;

    let mut bad = bytes.clone();
    bad[residue + 40] ^= 1;
    assert!(Checkpoint::from_bytes(&bad).unwrap_err().contains("hash"));

    for (other, o) in [(1277, c.options()), (p, opts(20, 25))] {
        let err = run(&gpu, other, Some(&c), &o, |_| panic!("the run started")).unwrap_err();
        assert!(err.contains("the checkpoint"), "{err}");
    }

    for (what, at) in [("residue", residue + 40), ("check product", check + 40)] {
        let forged = Checkpoint::from_bytes(&forged(&bytes, at)).unwrap();
        assert_ne!(forged, c, "{what}");
        let mut saves = 0;
        let mut furthest = 0;
        let err = pollster::block_on(prp3_run_async(
            &gpu,
            p,
            Some(&forged),
            &forged.options(),
            |at| {
                furthest = furthest.max(at.done);
                Control::Save
            },
            |_| saves += 1,
        ))
        .unwrap_err();
        assert!(
            err.contains("3 errors in a row") && err.contains("the checkpoint is damaged"),
            "{what}: {err}"
        );
        assert_eq!((saves, furthest), (0, 340), "{what}");
    }
}

/// A checkpoint of either form of the 64-bit arithmetic, on a transform of one row or of three,
/// is the same bytes, and continues on another: native to emulated and back, one row to three and back.
#[test]
fn a_checkpoint_moves_between_arithmetic_forms_and_transforms() {
    let Some(gpu) = open("other forms") else {
        return;
    };
    let p = 4423u32;
    let o = opts(100, 1000);
    let transforms = [
        Ibdwt::new(p).unwrap(),
        Ibdwt::with_rows(p, 3, 6).expect("three rows of 2^6 words"),
    ];
    let engines: Vec<(Ibdwt, Int64Mode)> = transforms
        .iter()
        .flat_map(|t| Int64Mode::ALL.map(|mode| (t.clone(), mode)))
        .collect();
    let engine = |(t, mode): &(Ibdwt, Int64Mode)| {
        pollster::block_on(MersenneEngine::with_ibdwt_in_async(&gpu, t.clone(), *mode)).unwrap()
    };
    let checkpoints: Vec<Checkpoint> = engines
        .iter()
        .map(|e| {
            stopped(pollster::block_on(prp3_run_on_async(
                &gpu,
                engine(e),
                None,
                &o,
                stop_after(2000),
                |_| {},
            )))
        })
        .collect();
    assert_eq!(checkpoints[0].iterations(), 2000);
    for c in &checkpoints[1..] {
        assert_eq!(c.to_bytes(), checkpoints[0].to_bytes());
    }
    for (k, c) in checkpoints.iter().enumerate() {
        let r = finished(pollster::block_on(prp3_run_on_async(
            &gpu,
            engine(&engines[(k + 1) % engines.len()]),
            Some(c),
            &o,
            go_on,
            |_| {},
        )));
        assert_eq!((r.residue, r.errors), (BigUint::from(9u32), 0));
    }
}

/// Buffers that lost their contents hold zeros, for which both sides of the Gerbicz-Li identity are 0.
#[test]
fn a_zeroed_state_does_not_verify() {
    let Some(gpu) = open("zeroed state") else {
        return;
    };
    let mut engine = pollster::block_on(MersenneEngine::new_async(&gpu, 1279)).unwrap();
    pollster::block_on(engine.enable_check_async(&gpu)).unwrap();
    let zero = vec![0i64; engine.ibdwt().n()];
    engine.set_words(&gpu, &zero).unwrap();
    engine.set_check(&gpu, &zero).unwrap();
    assert!(!pollster::block_on(engine.verify_async(&gpu, 10)).unwrap());
}

#[test]
fn a_device_lost_at_a_stop_is_an_error() {
    let Some(gpu) = open("device loss") else {
        return;
    };
    let mut calls = 0;
    let out = run(&gpu, 4423, None, &opts(100, 1000), |_| {
        calls += 1;
        gpu.device.destroy();
        Control::Stop
    });
    assert!(out.is_err(), "{out:?}");
    assert_eq!(calls, 1);
}
