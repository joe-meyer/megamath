//! Printing the library's events: the CLI's stderr lines, unchanged from when the engine, the tuner
//! and the self-test printed them themselves.

use megamath::observe::{AlarmSource, Event, Observer};
use megamath::primality::Verdict;

/// Prints each [`Event`] as one stderr line.
#[derive(Clone, Copy, Debug, Default)]
pub struct StderrObserver;

/// The stderr line of `event`, without a trailing newline.
pub fn line(event: &Event<'_>) -> String {
    match event {
        Event::Timed {
            cfg,
            squarings_per_sec,
        } => format!("tune {cfg:?}: {squarings_per_sec:.0} squarings/s"),
        Event::Skipped { reason } => format!("skip {reason}"),
        Event::CachedFailed { cfg, reason } => {
            format!("cached {cfg:?} failed its self-test ({reason}); retuning")
        }
        Event::Alarms {
            count,
            of,
            bits,
            source,
        } => {
            let context = match source {
                AlarmSource::Gpu => "",
                AlarmSource::Cpu => " tested on the CPU",
                AlarmSource::Recheck => " re-checked on the CPU; they get verdict 2",
            };
            format!("megamath: {count} GEC alarms among {of} {bits}-bit candidates{context}")
        }
        Event::Disagreement { bits, gpu, .. } => {
            let (said, says) = if *gpu == Verdict::ProbablePrime {
                ("PRP", "composite")
            } else {
                ("composite", "PRP")
            };
            format!(
                "megamath: GPU/CPU disagreement: GPU said {said}, CPU says {says} ({bits}-bit candidate); using the CPU verdict"
            )
        }
        Event::DeviceFailed { bits, why } => {
            format!("megamath: GPU device failure on the {bits}-bit bucket: {why}")
        }
        Event::ReopenFailed { error } => {
            format!("megamath: cannot re-open the GPU device: {error}")
        }
        Event::ReopenedUnusable { error } => {
            format!("megamath: the re-opened GPU device is unusable: {error}")
        }
        Event::DifferentAdapter { adapter } => {
            format!("megamath: the re-opened GPU is a different adapter ({adapter}); tuning again")
        }
        Event::Reopened { adapter, bits } => {
            format!("megamath: GPU device re-opened ({adapter}); re-running the {bits}-bit bucket")
        }
        Event::CpuOnly { reason } => {
            format!("megamath: {reason}; using the CPU for the rest of this process")
        }
        Event::Unavailable { reason } => format!("megamath: {reason}"),
        Event::RetargetFailed { test_bits, error } => {
            format!(
                "megamath: a retargeted kernel failed its self-test at {test_bits} bits: {error}"
            )
        }
        Event::GpuUnusable { bits, error } => {
            format!("megamath: GPU unusable for {bits}-bit candidates, using the CPU: {error}")
        }
        Event::GpuBucketFailed {
            bits,
            candidates,
            error,
        } => format!(
            "megamath: GPU error on a {bits}-bit bucket of {candidates} candidates, using the CPU: {error}"
        ),
        #[cfg(feature = "fault-injection")]
        Event::Injected { what } => format!("megamath: test hook: {what}"),
        other => format!("megamath: {other:?}"),
    }
}

impl Observer for StderrObserver {
    fn event(&self, event: &Event<'_>) {
        eprintln!("{}", line(event));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alarm_lines_name_their_source() {
        let alarms = |count, of, bits, source| {
            line(&Event::Alarms {
                count,
                of,
                bits,
                source,
            })
        };
        assert_eq!(
            alarms(2, 4, 12, AlarmSource::Cpu),
            "megamath: 2 GEC alarms among 4 12-bit candidates tested on the CPU"
        );
        assert_eq!(
            alarms(1, 1, 9, AlarmSource::Gpu),
            "megamath: 1 GEC alarms among 1 9-bit candidates"
        );
        assert_eq!(
            alarms(3, 7, 20, AlarmSource::Recheck),
            "megamath: 3 GEC alarms among 7 20-bit candidates re-checked on the CPU; they get verdict 2"
        );
    }

    #[test]
    fn a_failed_cache_entry_names_its_configuration_once() {
        use megamath::kernel::{KernelConfig, Variant};
        let cfg = KernelConfig::new(8, 64, Variant::Unrolled);
        let got = line(&Event::CachedFailed {
            cfg: &cfg,
            reason: "squaring instance 3: wrong value",
        });
        assert_eq!(
            got,
            format!(
                "cached {cfg:?} failed its self-test (squaring instance 3: wrong value); retuning"
            )
        );
    }

    #[test]
    fn disagreement_lines_say_what_each_side_said() {
        let disagree = |gpu, cpu| line(&Event::Disagreement { bits: 33, gpu, cpu });
        assert_eq!(
            disagree(Verdict::ProbablePrime, Verdict::Composite),
            "megamath: GPU/CPU disagreement: GPU said PRP, CPU says composite (33-bit candidate); using the CPU verdict"
        );
        assert_eq!(
            disagree(Verdict::Composite, Verdict::ProbablePrime),
            "megamath: GPU/CPU disagreement: GPU said composite, CPU says PRP (33-bit candidate); using the CPU verdict"
        );
    }

    #[test]
    fn device_lines_keep_their_wording() {
        assert_eq!(
            line(&Event::DeviceFailed {
                bits: 64,
                why: "device lost"
            }),
            "megamath: GPU device failure on the 64-bit bucket: device lost"
        );
        assert_eq!(
            line(&Event::Reopened {
                adapter: "A [Vulkan]",
                bits: 64
            }),
            "megamath: GPU device re-opened (A [Vulkan]); re-running the 64-bit bucket"
        );
        assert_eq!(
            line(&Event::CpuOnly { reason: "why" }),
            "megamath: why; using the CPU for the rest of this process"
        );
        assert_eq!(
            line(&Event::GpuUnusable {
                bits: 8,
                error: "no"
            }),
            "megamath: GPU unusable for 8-bit candidates, using the CPU: no"
        );
    }
}
