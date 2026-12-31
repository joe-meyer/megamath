//! The environment the `megamath` binary reads to choose a device. The library reads none of it.
//!
//! - `MEGAMATH_ADAPTER`: a substring of the adapter name
//! - `MEGAMATH_BACKEND`: a substring of the backend name (`Vulkan`, `Dx12`, ...)
//! - `MEGAMATH_INSTANCE_BACKENDS`: a comma list for the wgpu instance (`vulkan`, `dx12`, `metal`,
//!   `gl`, `primary`, `all`); a bad list is ignored with a warning
//! - `MEGAMATH_POLL_TIMEOUT_MS`: the longest one GPU wait may take, in milliseconds

use megamath::executor::gpu::{AdapterSelector, Gpu, parse_instance_backends};
use std::time::Duration;

/// The instance backends `MEGAMATH_INSTANCE_BACKENDS` asks for; `None` when it is unset, empty or
/// invalid (a bad list prints a warning and the library default applies).
pub fn instance_backends_from_env() -> Option<wgpu::Backends> {
    parse_backends_var(std::env::var("MEGAMATH_INSTANCE_BACKENDS").ok().as_deref())
}

fn parse_backends_var(value: Option<&str>) -> Option<wgpu::Backends> {
    let list = value.filter(|l| !l.trim().is_empty())?;
    match parse_instance_backends(list) {
        Ok(backends) => Some(backends),
        Err(e) => {
            eprintln!("megamath: ignoring MEGAMATH_INSTANCE_BACKENDS ({e}); using the default");
            None
        }
    }
}

/// The selector `MEGAMATH_ADAPTER`, `MEGAMATH_BACKEND` and `MEGAMATH_INSTANCE_BACKENDS` describe.
pub fn selector_from_env() -> AdapterSelector {
    AdapterSelector {
        name: std::env::var("MEGAMATH_ADAPTER").ok(),
        backend: std::env::var("MEGAMATH_BACKEND").ok(),
        index: None,
        instance_backends: instance_backends_from_env(),
        #[cfg(feature = "fault-injection")]
        hide_subgroups: false,
    }
}

/// Parses a `MEGAMATH_POLL_TIMEOUT_MS` value: a positive number of milliseconds. Anything else
/// (unset, empty, zero, not a number) is `None`, which keeps the library's default.
pub fn parse_poll_timeout_ms(value: Option<&str>) -> Option<Duration> {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&ms| ms > 0)
        .map(Duration::from_millis)
}

/// `MEGAMATH_POLL_TIMEOUT_MS`, parsed by [`parse_poll_timeout_ms`].
pub fn poll_timeout_from_env() -> Option<Duration> {
    parse_poll_timeout_ms(std::env::var("MEGAMATH_POLL_TIMEOUT_MS").ok().as_deref())
}

/// Opens the device the environment selects, with the environment's poll timeout.
pub fn open_gpu() -> Result<Gpu, String> {
    let mut gpu = Gpu::open(&selector_from_env())?;
    if let Some(timeout) = poll_timeout_from_env() {
        gpu.set_poll_timeout(timeout);
    }
    Ok(gpu)
}

#[cfg(test)]
mod tests {
    use super::*;
    use megamath::executor::gpu::DEFAULT_POLL_TIMEOUT;

    #[test]
    fn a_poll_timeout_is_a_positive_number_of_milliseconds() {
        assert_eq!(parse_poll_timeout_ms(None), None);
        assert_eq!(
            parse_poll_timeout_ms(Some("250")),
            Some(Duration::from_millis(250))
        );
        assert_eq!(
            parse_poll_timeout_ms(Some(" 1 ")),
            Some(Duration::from_millis(1))
        );
        for bad in ["", "0", "-5", "1.5", "soon"] {
            assert_eq!(parse_poll_timeout_ms(Some(bad)), None, "{bad:?}");
        }
        assert_eq!(DEFAULT_POLL_TIMEOUT, Duration::from_secs(30));
    }

    #[test]
    fn a_bad_backend_list_is_ignored_and_a_good_one_is_used() {
        assert_eq!(parse_backends_var(None), None);
        assert_eq!(parse_backends_var(Some("  ")), None);
        assert_eq!(parse_backends_var(Some("opengl")), None);
        assert_eq!(
            parse_backends_var(Some("vulkan")),
            Some(wgpu::Backends::VULKAN)
        );
    }
}
