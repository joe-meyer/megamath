//! The canary's pass/fail decision, a pure function of the verdicts and the policy's counters.

use megamath::canary::{failures, length_failure};
use megamath::policy::Report as EngineReport;

fn healthy_gpu_report() -> EngineReport {
    EngineReport {
        gpu_tests: 400,
        rechecks: 12,
        ..EngineReport::default()
    }
}

#[test]
fn matching_verdicts_and_a_healthy_gpu_pass() {
    assert!(failures(&[0, 1, 0], &[0, 1, 0], &healthy_gpu_report(), true).is_empty());
}

#[test]
fn a_cpu_run_passes_without_gpu_tests() {
    // --backend cpu (or no GPU in Auto): the GPU-usage condition does not apply.
    let r = EngineReport {
        cpu_tests: 400,
        ..EngineReport::default()
    };
    assert!(failures(&[0, 1], &[0, 1], &r, false).is_empty());
}

#[test]
fn a_gpu_run_whose_candidates_were_all_sieved_fails() {
    // The sieve answered everything, so the run says nothing about the GPU.
    let r = EngineReport {
        sieved: 400,
        ..EngineReport::default()
    };
    let f = failures(&[0, 0], &[0, 0], &r, true);
    assert_eq!(f.len(), 1, "{f:?}");
    assert!(f[0].contains("gpu tests 0"), "{f:?}");
}

#[test]
fn a_differing_verdict_fails_and_names_the_index() {
    let f = failures(&[0, 1, 0], &[0, 0, 0], &healthy_gpu_report(), true);
    assert_eq!(f.len(), 1, "{f:?}");
    assert!(
        f[0].contains("1 of 3") && f[0].contains("indices: 1"),
        "{f:?}"
    );
}

#[test]
fn a_length_mismatch_fails() {
    let f = failures(&[0, 1], &[0, 1, 0], &healthy_gpu_report(), true);
    assert_eq!(f.len(), 1, "{f:?}");
    assert!(
        f[0].contains("2 candidates") && f[0].contains("3 expected"),
        "{f:?}"
    );
    assert!(length_failure(2, 3).is_some());
    assert!(length_failure(3, 3).is_none());
}

#[test]
fn every_gpu_disagreement_or_error_fails_even_when_the_final_verdicts_match() {
    // The CPU corrects GPU PRPs and sampled composites, and a failed GPU bucket falls back to the
    // CPU, so the final verdicts can all match while the GPU is wrong.
    for (word, r) in [
        (
            "prp",
            EngineReport {
                prp_disagreements: 1,
                ..healthy_gpu_report()
            },
        ),
        (
            "composite",
            EngineReport {
                composite_disagreements: 1,
                ..healthy_gpu_report()
            },
        ),
        (
            "error",
            EngineReport {
                gpu_errors: 1,
                ..healthy_gpu_report()
            },
        ),
    ] {
        let f = failures(&[0, 1], &[0, 1], &r, true);
        assert_eq!(f.len(), 1, "{word}: {f:?}");
        assert!(f[0].to_lowercase().contains(word), "{word}: {f:?}");
        // The same report fails on a CPU-resolved run too (those counters cannot be non-zero there).
        assert_eq!(failures(&[0, 1], &[0, 1], &r, false).len(), 1, "{word}");
    }
}

#[test]
fn a_lost_device_fails_the_canary_even_when_it_recovered() {
    // A recovered loss leaves correct verdicts and no gpu error, but the device was still lost.
    let r = EngineReport {
        device_losses: 2,
        device_recoveries: 1,
        ..healthy_gpu_report()
    };
    let f = failures(&[0, 1], &[0, 1], &r, true);
    assert_eq!(f.len(), 1, "{f:?}");
    assert!(f[0].contains("device lost 2 times, recovered 1"), "{f:?}");
    let r = EngineReport {
        device_losses: 1,
        device_recoveries: 1,
        poll_timeouts: 1,
        ..healthy_gpu_report()
    };
    let f = failures(&[0, 1], &[0, 1], &r, true);
    assert_eq!(f.len(), 1, "{f:?}");
    assert!(
        f[0].contains("device lost 1 times, recovered 1") && f[0].contains("1 poll timeout"),
        "{f:?}"
    );
    // No loss, no failure from this condition.
    assert!(
        failures(
            &[0, 1],
            &[0, 1],
            &EngineReport {
                device_recoveries: 0,
                ..healthy_gpu_report()
            },
            true
        )
        .is_empty()
    );
}

#[test]
fn a_gpu_run_that_tested_nothing_on_the_gpu_fails() {
    let r = EngineReport {
        cpu_tests: 400,
        ..EngineReport::default()
    };
    let f = failures(&[0, 1], &[0, 1], &r, true);
    assert_eq!(f.len(), 1, "{f:?}");
    assert!(f[0].contains("no candidate was tested on the GPU"), "{f:?}");
}

#[test]
fn all_failing_conditions_are_reported_together() {
    let r = EngineReport {
        prp_disagreements: 2,
        composite_disagreements: 3,
        gpu_errors: 1,
        device_losses: 1,
        ..EngineReport::default()
    };
    let f = failures(&[1, 1], &[0, 1], &r, true);
    assert_eq!(
        f.len(),
        6,
        "mismatch, prp, composite, gpu errors, device lost, no gpu tests: {f:?}"
    );
}
