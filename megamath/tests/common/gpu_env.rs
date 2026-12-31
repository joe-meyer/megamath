//! Picks a device from the environment, for the tests and examples (the library itself never reads
//! the environment; the `megamath` binary has its own copy in `megamath_cli::env`).
//!
//! - `MEGAMATH_ADAPTER`: a substring of the adapter name
//! - `MEGAMATH_BACKEND`: a substring of the backend name (`Vulkan`, `Dx12`, ...)
//! - `MEGAMATH_INSTANCE_BACKENDS`: a comma list for the wgpu instance (`vulkan`, `dx12`, `metal`,
//!   `gl`, `primary`, `all`); a bad list is ignored with a warning
//! - `MEGAMATH_POLL_TIMEOUT_MS`: the GPU poll timeout in milliseconds

#![allow(dead_code)]

use megamath::executor::gpu::{AdapterSelector, Gpu, parse_instance_backends};
use std::time::Duration;

/// The instance backends `MEGAMATH_INSTANCE_BACKENDS` asks for, if it is set and valid.
pub fn instance_backends() -> Option<wgpu::Backends> {
    match std::env::var("MEGAMATH_INSTANCE_BACKENDS") {
        Ok(list) if !list.trim().is_empty() => match parse_instance_backends(&list) {
            Ok(backends) => Some(backends),
            Err(e) => {
                eprintln!("megamath: ignoring MEGAMATH_INSTANCE_BACKENDS ({e}); using the default");
                None
            }
        },
        _ => None,
    }
}

/// The selector `MEGAMATH_ADAPTER`, `MEGAMATH_BACKEND` and `MEGAMATH_INSTANCE_BACKENDS` describe.
pub fn selector() -> AdapterSelector {
    AdapterSelector {
        name: std::env::var("MEGAMATH_ADAPTER").ok(),
        backend: std::env::var("MEGAMATH_BACKEND").ok(),
        index: None,
        instance_backends: instance_backends(),
        ..AdapterSelector::default()
    }
}

/// [`selector`] with the adapter's subgroups hidden: what an adapter without them looks like.
pub fn selector_without_subgroups() -> AdapterSelector {
    AdapterSelector {
        hide_subgroups: true,
        ..selector()
    }
}

/// `MEGAMATH_POLL_TIMEOUT_MS` as a duration: a positive number of milliseconds, else `None`.
pub fn poll_timeout() -> Option<Duration> {
    std::env::var("MEGAMATH_POLL_TIMEOUT_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&ms| ms > 0)
        .map(Duration::from_millis)
}

/// Opens the device the environment selects, with the environment's poll timeout.
pub fn open() -> Result<Gpu, String> {
    open_with(&selector())
}

/// Opens the device `selector` names, with the environment's poll timeout.
pub fn open_with(selector: &AdapterSelector) -> Result<Gpu, String> {
    let mut gpu = Gpu::open(selector)?;
    if let Some(timeout) = poll_timeout() {
        gpu.set_poll_timeout(timeout);
    }
    Ok(gpu)
}
