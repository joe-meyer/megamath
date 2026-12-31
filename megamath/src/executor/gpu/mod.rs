//! wgpu device setup, input batches, and the kernel runner.

pub mod compute;
pub mod hugemul;
mod kernel;
pub mod limb_ops;
pub mod mersenne;
pub mod runner;

use kernel::KernelCache;
pub use kernel::{Kernel, Mode};

use crate::arith::montgomery::LIMBS;
use crate::kernel::KernelConfig;
use crate::reference::{XorShift64, random_below, random_odd_modulus};
use crate::scheme::{Caps, LimbScheme};
use num_bigint::BigUint;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use web_time::Instant;

/// Serialises instance/adapter/device creation. Mitigation; root cause not investigated: creating
/// several wgpu instances at once from parallel test threads intermittently made
/// `enumerate_adapters` miss the requested adapter. Benchmarks should run in a single process
/// (the spike example does).
#[cfg(not(target_arch = "wasm32"))]
static INIT_LOCK: Mutex<()> = Mutex::new(());

/// Which adapter to open. All fields `None` means the high-performance default.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AdapterSelector {
    /// Case-insensitive substring of the adapter name.
    pub name: Option<String>,
    /// Case-insensitive substring of the backend name ("Vulkan", "Dx12", "Gl", ...).
    pub backend: Option<String>,
    /// Index among the non-CPU adapters (after the name/backend filters) of one backend, in
    /// `enumerate_adapters` order: what a `--device N` flag selects. The backend is the first of
    /// Vulkan, Metal, DX12 and GL that has any, so a GPU that several backends list does not shift
    /// the numbering; `backend` picks another one.
    pub index: Option<usize>,
    /// The backends the process's wgpu instance initialises; `None` is [`DEFAULT_INSTANCE_BACKENDS`].
    /// One instance is kept per distinct set (see `shared_instance`), so opening with another set
    /// makes another instance. A browser takes the default only.
    pub instance_backends: Option<wgpu::Backends>,
    /// Test only: open the device without `Features::SUBGROUP` even when the adapter has it, so the
    /// kernels for adapters without subgroups run on any adapter.
    #[cfg(feature = "fault-injection")]
    pub hide_subgroups: bool,
}

/// The backend whose adapters `AdapterSelector::index` counts: the first of Vulkan, Metal, DX12 and GL
/// that is among `backends`, or whichever comes first of the others.
#[cfg(not(target_arch = "wasm32"))]
fn preferred_backend(backends: impl IntoIterator<Item = wgpu::Backend>) -> Option<wgpu::Backend> {
    let rank = |b: wgpu::Backend| match b {
        wgpu::Backend::Vulkan => 0,
        wgpu::Backend::Metal => 1,
        wgpu::Backend::Dx12 => 2,
        wgpu::Backend::Gl => 3,
        _ => 4,
    };
    backends.into_iter().min_by_key(|&b| rank(b))
}

/// The longest one GPU wait ([`Gpu::wait`]) may take before it counts as a hang, unless
/// [`Gpu::set_poll_timeout`] says otherwise. Our dispatches are kept short (the Fermat runner aims
/// at about 0.1 s per dispatch), so 30 s is far beyond any healthy wait.
pub const DEFAULT_POLL_TIMEOUT: Duration = Duration::from_secs(30);

/// Extra time [`Gpu::wait`] gives a poll that ignores its own timeout before it gives up on it.
#[cfg(not(target_arch = "wasm32"))]
const WAIT_GRACE: Duration = Duration::from_secs(2);

/// How long [`Gpu::read_back`] waits for the mapping callback after a successful wait.
#[cfg(not(target_arch = "wasm32"))]
const READBACK_GUARD: Duration = Duration::from_secs(1);

/// At most this many uncaptured error messages are kept per device.
const MAX_RECORDED_ERRORS: usize = 16;

/// Whether an error message from this crate describes a device-level failure (a lost device, a
/// GPU wait that timed out, or an uncaptured wgpu error) rather than an ordinary rejection of one
/// kernel or configuration. A device-level failure means the device must be re-opened; an ordinary
/// one does not.
pub fn is_device_error(message: &str) -> bool {
    let m = message.to_lowercase();
    m.contains("device lost")
        || m.contains("device is lost")
        || m.contains("timed out")
        || m.contains("uncaptured wgpu error")
}

/// Whether two adapter descriptions name the same adapter and driver: same name, vendor and device
/// id, device type, PCI bus id, backend, driver and driver info, and subgroup sizes. A re-opened
/// device must pass this before configurations tuned on the old one are reused. Opening with the
/// same selector can return another adapter after a real failure (for example an integrated GPU or
/// a software rasteriser when the discrete GPU is gone).
pub fn same_adapter(a: &wgpu::AdapterInfo, b: &wgpu::AdapterInfo) -> bool {
    a.name == b.name
        && a.vendor == b.vendor
        && a.device == b.device
        && a.device_type == b.device_type
        && a.device_pci_bus_id == b.device_pci_bus_id
        && a.backend == b.backend
        && a.driver == b.driver
        && a.driver_info == b.driver_info
        && (a.subgroup_min_size, a.subgroup_max_size) == (b.subgroup_min_size, b.subgroup_max_size)
}

/// What the device-lost callback, the uncaptured-error handler and [`Gpu::wait`] have recorded.
/// Shared (`Arc`) with the callbacks, which wgpu may run on any thread.
#[derive(Default)]
struct Health {
    lost: AtomicBool,
    /// Lost through `Device::destroy` (reason `Destroyed`): the device is idle and safe to drop.
    destroyed: AtomicBool,
    /// A wait timed out: the device may never finish its work. Every later check fails.
    poisoned: AtomicBool,
    /// The first loss: reason and message.
    lost_reason: Mutex<Option<String>>,
    poison_reason: Mutex<Option<String>>,
    /// Uncaptured error messages, oldest first (at most `MAX_RECORDED_ERRORS`).
    errors: Mutex<Vec<String>>,
    /// Test hook: the next wait's poll panics (see `Gpu::inject_poll_panic`).
    #[cfg(all(feature = "fault-injection", not(target_arch = "wasm32")))]
    inject_poll_panic: AtomicBool,
    /// Tasks awaiting the device in a browser, woken when it is lost or poisoned (nothing there can
    /// block, and a lost device may never run the completion callback they wait for).
    #[cfg(target_arch = "wasm32")]
    waiters: Mutex<Vec<std::task::Waker>>,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Health {
    /// Records a loss. Only the first loss counts: its reason is kept, and only it decides whether
    /// the device counts as `destroyed` (idle, safe to drop). A driver loss followed by a
    /// `destroy()` therefore stays a driver loss, and the device is still leaked on drop.
    fn mark_lost(&self, why: String, destroyed: bool) {
        let mut reason = lock(&self.lost_reason);
        if reason.is_none() {
            *reason = Some(why);
            if destroyed {
                self.destroyed.store(true, Ordering::SeqCst);
            }
        }
        self.lost.store(true, Ordering::SeqCst);
        self.wake_waiters();
    }

    /// Remembers `waker` so a later loss or poisoning wakes the task (browser build only).
    #[cfg(target_arch = "wasm32")]
    fn register(&self, waker: &std::task::Waker) {
        lock(&self.waiters).push(waker.clone());
    }

    fn wake_waiters(&self) {
        #[cfg(target_arch = "wasm32")]
        for w in std::mem::take(&mut *lock(&self.waiters)) {
            w.wake();
        }
    }

    /// Whether dropping the device could block (see [`Gpu`]): a timed-out wait, or a loss that was
    /// not a `destroy()`.
    fn leak_on_drop(&self) -> bool {
        let lost_by_driver =
            self.lost.load(Ordering::SeqCst) && !self.destroyed.load(Ordering::SeqCst);
        self.poisoned.load(Ordering::SeqCst) || lost_by_driver
    }

    /// A timed-out wait (native only: a browser has no timer to time out with).
    #[cfg(not(target_arch = "wasm32"))]
    fn poison(&self, why: String) {
        lock(&self.poison_reason).get_or_insert(why);
        self.poisoned.store(true, Ordering::SeqCst);
        self.wake_waiters();
    }

    /// The recorded problem, most serious first: a timeout, a loss, then the first uncaptured error.
    fn problem(&self) -> Option<String> {
        if self.poisoned.load(Ordering::SeqCst) {
            return Some(
                lock(&self.poison_reason)
                    .clone()
                    .unwrap_or_else(|| "GPU wait timed out".into()),
            );
        }
        if self.lost.load(Ordering::SeqCst) {
            return Some(format!(
                "device lost: {}",
                lock(&self.lost_reason).clone().unwrap_or_default()
            ));
        }
        lock(&self.errors)
            .first()
            .map(|e| format!("uncaptured wgpu error: {e}"))
    }
}

fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_else(|| "unknown panic".into())
}

/// An open wgpu device with health tracking.
///
/// `Gpu::open` (and [`Gpu::from_parts`]) install a device-lost callback and an uncaptured-error
/// handler that record what happened instead of panicking (wgpu's default uncaptured-error handler
/// panics). Every GPU entry point of this crate checks [`Gpu::check_health`] and waits through
/// [`Gpu::wait`], so a lost device, a hung wait or an uncaptured error comes back as an `Err` whose
/// text contains "device lost", "timed out" or "uncaptured wgpu error" (see [`is_device_error`]).
///
/// Once unhealthy, a `Gpu` stays unhealthy: open a new one. Dropping a `Gpu` whose wait timed out
/// (poisoned) or whose device was lost by the driver leaks the wgpu device and queue on purpose:
/// dropping the last wgpu `Queue` runs `vkQueueWaitIdle` (it would block for as long as the stuck
/// work does, possibly forever) and then asserts the queue is empty (a panic in a destructor).
/// A device lost through `Device::destroy` (the test hooks) is idle and is dropped normally.
pub struct Gpu {
    pub info: wgpu::AdapterInfo,
    pub has_subgroups: bool,
    /// Whether the device was created with `wgpu::Features::SHADER_INT64`.
    pub has_int64: bool,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    /// The longest one [`Gpu::wait`] may take; a longer wait is an `Err` and poisons the `Gpu`.
    /// Defaults to [`DEFAULT_POLL_TIMEOUT`]. Tests set tiny values to force a timeout.
    pub poll_timeout: Duration,
    health: Arc<Health>,
    /// The kernels compiled on this device (see [`Gpu::kernel_async`]).
    kernels: KernelCache,
}

impl Drop for Gpu {
    fn drop(&mut self) {
        if self.health.leak_on_drop() {
            // Keep one reference to the device and queue alive forever, so wgpu never runs the
            // queue's blocking wait-for-idle teardown (see the type docs).
            std::mem::forget(self.device.clone());
            std::mem::forget(self.queue.clone());
        }
    }
}

/// Parses a comma list of `vulkan`, `dx12`, `metal`, `gl`,
/// `primary` (Vulkan, Dx12 and Metal) and `all` (every backend, GL included).
pub fn parse_instance_backends(list: &str) -> Result<wgpu::Backends, String> {
    let mut backends = wgpu::Backends::empty();
    for token in list
        .split(',')
        .map(|t| t.trim().to_lowercase())
        .filter(|t| !t.is_empty())
    {
        backends |= match token.as_str() {
            "vulkan" => wgpu::Backends::VULKAN,
            "dx12" => wgpu::Backends::DX12,
            "metal" => wgpu::Backends::METAL,
            "gl" => wgpu::Backends::GL,
            "primary" => wgpu::Backends::PRIMARY,
            "all" => wgpu::Backends::all(),
            other => {
                return Err(format!(
                    "unknown backend '{other}' (use vulkan, dx12, metal, gl, primary, all)"
                ));
            }
        };
    }
    if backends.is_empty() {
        return Err("no backends listed".into());
    }
    Ok(backends)
}

/// The backends the wgpu instance initialises unless [`AdapterSelector::instance_backends`] says
/// otherwise: `Backends::PRIMARY` (Vulkan, Dx12, Metal).
///
/// GL is left out on purpose. Our kernels need subgroup operations, which the GL backend does not
/// offer, so it can never run them; and initialising it (EGL on Linux, WGL on Windows) alongside
/// Vulkan made test binaries crash at exit inside the AMD driver on Windows (6 of 60 runs with all
/// backends, 0 of 60 with Vulkan only and 0 of 60 with Vulkan + Dx12) and was associated with
/// NVIDIA Xid 32 device losses on Linux (8 of 160 runs with all backends, 1 of 160 with Vulkan
/// only). See docs/results/2026-11-24-device-loss-investigation.md.
pub const DEFAULT_INSTANCE_BACKENDS: wgpu::Backends = wgpu::Backends::PRIMARY;

fn make_instance(backends: wgpu::Backends) -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    })
}

/// The wgpu `Instance` of this process for `backends`, created on first use and kept alive (one per
/// distinct set of backends, which in practice is one).
///
/// Why not one `Instance` per `Gpu::open`: each new Instance makes the Vulkan loader `dlopen` the
/// NVIDIA driver library and dropping it `dlclose`s it again. On Linux glibc cannot give back the
/// static thread-local storage such a library takes, so after about ten load/unload cycles in one
/// process the next load fails with "cannot allocate memory in static TLS block", the loader
/// silently drops the NVIDIA driver, and adapter selection finds no NVIDIA adapter (or, without a
/// name filter, silently picks another one). Verified on the RTX 4070 laptop: 10 cycles succeed and
/// the 11th fails; with `GLIBC_TUNABLES=glibc.rtld.optional_static_tls=65536` 40 of 40 succeed.
/// Sharing one Instance loads the driver once. See
/// docs/results/2026-11-24-device-loss-investigation.md.
fn shared_instance(backends: Option<wgpu::Backends>) -> wgpu::Instance {
    static INSTANCES: Mutex<Vec<(wgpu::Backends, wgpu::Instance)>> = Mutex::new(Vec::new());
    let backends = backends.unwrap_or(DEFAULT_INSTANCE_BACKENDS);
    let mut instances = lock(&INSTANCES);
    if let Some((_, instance)) = instances.iter().find(|(b, _)| *b == backends) {
        return instance.clone();
    }
    let instance = make_instance(backends);
    instances.push((backends, instance.clone()));
    instance
}

fn describe(info: &wgpu::AdapterInfo) -> String {
    format!(
        "{} [{:?}, {:?}] subgroup {}..{}",
        info.name, info.backend, info.device_type, info.subgroup_min_size, info.subgroup_max_size
    )
}

/// A submission to the queue made by [`Gpu::submit_tracked`], to be waited for with
/// [`Gpu::wait_submitted_async`].
pub struct Submitted {
    #[cfg(not(target_arch = "wasm32"))]
    index: Option<wgpu::SubmissionIndex>,
    #[cfg(target_arch = "wasm32")]
    done: crate::signal::Receiver<()>,
}

impl Gpu {
    /// Opens the adapter chosen by `selector` (see [`AdapterSelector`]); the high-performance
    /// default when the selector is empty. Requests `Features::SUBGROUP` and `SHADER_INT64` when the
    /// adapter has them, and the adapter's compute workgroup limits (memory, invocations, width)
    /// where they exceed WebGPU's defaults, and its storage-binding and buffer sizes. Blocks; not available in a browser (use [`Gpu::open_async`]). Opens are serialised.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(selector: &AdapterSelector) -> Result<Gpu, String> {
        let _init = INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        pollster::block_on(Gpu::open_async(selector))
    }

    /// [`Gpu::open`] without blocking: the form a browser needs. Natively it does the same work and
    /// does not take the open lock (callers that open several devices at once should serialise).
    ///
    /// In a browser the adapter is the one the page's WebGPU gives out (the `selector` must be
    /// empty: a page cannot enumerate adapters), and it needs a browser with WebGPU.
    pub async fn open_async(selector: &AdapterSelector) -> Result<Gpu, String> {
        let instance = shared_instance(selector.instance_backends);
        let adapter = Gpu::select_adapter(&instance, selector).await?;
        let info = adapter.get_info();
        let has_subgroups = adapter.features().contains(wgpu::Features::SUBGROUP);
        #[cfg(feature = "fault-injection")]
        let has_subgroups = has_subgroups && !selector.hide_subgroups;
        let mut features = wgpu::Features::empty();
        if has_subgroups {
            features |= wgpu::Features::SUBGROUP;
        }
        if adapter.features().contains(wgpu::Features::SHADER_INT64) {
            features |= wgpu::Features::SHADER_INT64;
        }
        // The compute workgroup limits the adapter allows, which may exceed WebGPU's defaults: the
        // Mersenne engine's two-field pass ([`crate::kernel::mersenne::Stage::DitCarry24`]) uses 24
        // KiB and 512 invocations where the device has them. The buffer sizes are the adapter's own too,
        // for the huge multiply, with a binding never larger than a buffer. Every other limit stays
        // the default.
        let adapter_limits = adapter.limits();
        let defaults = wgpu::Limits::default();
        let required_limits = wgpu::Limits {
            max_compute_workgroup_storage_size: adapter_limits
                .max_compute_workgroup_storage_size
                .max(defaults.max_compute_workgroup_storage_size),
            max_compute_invocations_per_workgroup: adapter_limits
                .max_compute_invocations_per_workgroup
                .max(defaults.max_compute_invocations_per_workgroup),
            max_compute_workgroup_size_x: adapter_limits
                .max_compute_workgroup_size_x
                .max(defaults.max_compute_workgroup_size_x),
            max_storage_buffer_binding_size: adapter_limits
                .max_storage_buffer_binding_size
                .min(adapter_limits.max_buffer_size),
            max_buffer_size: adapter_limits.max_buffer_size,
            ..defaults
        };
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: features,
                required_limits,
                ..Default::default()
            })
            .await
            .map_err(|e| e.to_string())?;
        Ok(Gpu::from_parts(info, has_subgroups, device, queue))
    }

    #[cfg(not(target_arch = "wasm32"))]
    async fn select_adapter(
        instance: &wgpu::Instance,
        selector: &AdapterSelector,
    ) -> Result<wgpu::Adapter, String> {
        let name = selector.name.as_ref().map(|s| s.to_lowercase());
        let backend = selector.backend.as_ref().map(|s| s.to_lowercase());
        if name.is_some() || backend.is_some() || selector.index.is_some() {
            let mut matching: Vec<wgpu::Adapter> = instance
                .enumerate_adapters(wgpu::Backends::all())
                .await
                .into_iter()
                .filter(|a| {
                    let i = a.get_info();
                    name.as_ref()
                        .is_none_or(|w| i.name.to_lowercase().contains(w))
                        && backend
                            .as_ref()
                            .is_none_or(|w| format!("{:?}", i.backend).to_lowercase().contains(w))
                })
                .collect();
            if let Some(index) = selector.index {
                matching.retain(|a| a.get_info().device_type != wgpu::DeviceType::Cpu);
                if let Some(first) =
                    preferred_backend(matching.iter().map(|a| a.get_info().backend))
                {
                    matching.retain(|a| a.get_info().backend == first);
                }
                if index >= matching.len() {
                    return Err(format!(
                        "no adapter matches {selector:?} ({} non-CPU adapters of the first backend match the name/backend filters)",
                        matching.len()
                    ));
                }
                Ok(matching.swap_remove(index))
            } else {
                matching
                    .into_iter()
                    .next()
                    .ok_or_else(|| format!("no adapter matches {selector:?}"))
            }
        } else {
            instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    ..Default::default()
                })
                .await
                .map_err(|e| e.to_string())
        }
    }

    #[cfg(target_arch = "wasm32")]
    async fn select_adapter(
        instance: &wgpu::Instance,
        selector: &AdapterSelector,
    ) -> Result<wgpu::Adapter, String> {
        if *selector != AdapterSelector::default() {
            return Err(format!(
                "{selector:?}: choosing an adapter by name, backend or index is not possible in a browser"
            ));
        }
        instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(|e| e.to_string())
    }

    /// Wraps an already created device: installs the device-lost callback and the uncaptured-error
    /// handler (both record into this `Gpu`'s health state instead of panicking) and sets the poll
    /// timeout to [`DEFAULT_POLL_TIMEOUT`]. `Gpu::open` uses this; diagnostics that build their own device
    /// should too. (A device has one lost callback and one handler: wrapping the same device twice
    /// moves both to the newest `Gpu`.)
    pub fn from_parts(
        info: wgpu::AdapterInfo,
        has_subgroups: bool,
        device: wgpu::Device,
        queue: wgpu::Queue,
    ) -> Gpu {
        let health = Arc::new(Health::default());
        let h = health.clone();
        device.set_device_lost_callback(move |reason, message| {
            let why = if message.is_empty() {
                format!("{reason:?}")
            } else {
                format!("{reason:?}: {message}")
            };
            h.mark_lost(why, reason == wgpu::DeviceLostReason::Destroyed);
        });
        let h = health.clone();
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            let mut errors = lock(&h.errors);
            if errors.len() < MAX_RECORDED_ERRORS {
                errors.push(e.to_string());
            }
        }));
        let has_int64 = device.features().contains(wgpu::Features::SHADER_INT64);
        Gpu {
            info,
            has_subgroups,
            has_int64,
            device,
            queue,
            poll_timeout: DEFAULT_POLL_TIMEOUT,
            health,
            kernels: KernelCache::default(),
        }
    }

    /// What this device offers, in the terms a kernel's `requires()` is expressed in.
    pub fn caps(&self) -> Caps {
        Caps {
            subgroups: self.has_subgroups,
            int64: self.has_int64,
        }
    }

    /// Sets [`Gpu::poll_timeout`].
    pub fn set_poll_timeout(&mut self, timeout: Duration) {
        self.poll_timeout = timeout;
    }

    /// Whether wgpu reported the device lost (or a poll on it panicked, which wgpu does when the
    /// driver reports the device lost during a wait).
    pub fn is_lost(&self) -> bool {
        self.health.lost.load(Ordering::SeqCst)
    }

    /// Whether a wait timed out. A poisoned `Gpu` refuses all further work.
    pub fn is_poisoned(&self) -> bool {
        self.health.poisoned.load(Ordering::SeqCst)
    }

    /// The uncaptured wgpu error messages recorded so far (oldest first, at most 16).
    pub fn uncaptured_errors(&self) -> Vec<String> {
        lock(&self.health.errors).clone()
    }

    /// `Err` describing the first problem recorded on this device: a timed-out wait ("GPU wait
    /// timed out ..."), a loss ("device lost: ...") or an uncaptured wgpu error ("uncaptured wgpu
    /// error: ..."). Problems are sticky. Unless already unhealthy, this first runs a non-blocking
    /// poll, which is where wgpu delivers a pending device-lost callback (after `destroy`, for one).
    pub fn check_health(&self) -> Result<(), String> {
        if let Some(problem) = self.health.problem() {
            return Err(problem);
        }
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| self.device.poll(wgpu::PollType::Poll))) {
            self.health
                .mark_lost(format!("poll panicked: {}", panic_text(&*p)), false);
        }
        self.health.problem().map_or(Ok(()), Err)
    }

    /// `e`, prefixed by the device's health problem if it has one: an operation that failed on an
    /// unhealthy device reports the device-level cause ("device lost: ...") first.
    pub fn explain(&self, e: String) -> String {
        match self.check_health() {
            Err(problem) if !e.contains(&problem) => format!("{problem} ({e})"),
            _ => e,
        }
    }

    /// Waits for all submitted work, at most [`Gpu::poll_timeout`]. The single wait primitive of
    /// this crate: every submit is followed by it.
    ///
    /// - A wait longer than the timeout is `Err("GPU wait timed out ...")` and poisons the `Gpu`
    ///   (the device may never finish; all later calls fail).
    /// - A lost device is `Err("device lost: ...")`. wgpu panics inside `Device::poll` when the
    ///   driver reports the device lost during the wait; that panic is caught here. (The default
    ///   panic hook still prints its message to stderr.)
    /// - After a successful wait the device's health is checked, so an uncaptured error raised by
    ///   the submitted work is reported too.
    ///
    /// The poll runs on a helper thread so that a poll that does not honour its timeout (the
    /// driver hangs inside it) cannot hang the caller: after the timeout plus a 2 s grace the wait
    /// gives up, poisons the `Gpu` and leaves the helper thread behind.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn wait(&self) -> Result<(), String> {
        #[cfg(feature = "fault-injection")]
        if self.health.inject_poll_panic.swap(false, Ordering::SeqCst) {
            // Test hook (`inject_poll_panic`): what wgpu 30 does when the driver reports the device
            // lost during a wait.
            return self.wait_polling(|_, _| {
                panic!("Error in Device::poll: Parent device is lost (injected by a test hook)")
            });
        }
        self.wait_polling(|device, timeout| {
            device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(timeout),
            })
        })
    }

    /// Test only: the next [`Gpu::wait`] behaves as if `Device::poll` had panicked, which is what
    /// wgpu 30 does on a real driver-side device loss (an NVIDIA Xid). Unlike `device.destroy()`,
    /// this takes the `catch_unwind` path of the wait. The real submitted work still runs.
    #[doc(hidden)]
    #[cfg(all(feature = "fault-injection", not(target_arch = "wasm32")))]
    pub fn inject_poll_panic(&self) {
        self.health.inject_poll_panic.store(true, Ordering::SeqCst);
    }

    /// Test only: whether dropping this `Gpu` would leak its device (see the type docs).
    #[doc(hidden)]
    #[cfg(feature = "fault-injection")]
    pub fn leaks_on_drop(&self) -> bool {
        self.health.leak_on_drop()
    }

    /// [`Gpu::wait`] with the blocking poll supplied by the caller: `poll(device, timeout)` runs on
    /// the helper thread exactly where `wait` runs `Device::poll`. Public for tests that need a poll
    /// which panics or never returns; everything else uses `wait`.
    #[doc(hidden)]
    #[cfg(all(feature = "fault-injection", not(target_arch = "wasm32")))]
    pub fn wait_with(
        &self,
        poll: impl FnOnce(&wgpu::Device, Duration) -> Result<wgpu::PollStatus, wgpu::PollError>
        + Send
        + 'static,
    ) -> Result<(), String> {
        self.wait_polling(poll)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn wait_polling(
        &self,
        poll: impl FnOnce(&wgpu::Device, Duration) -> Result<wgpu::PollStatus, wgpu::PollError>
        + Send
        + 'static,
    ) -> Result<(), String> {
        self.check_health()?;
        let timeout = self.poll_timeout;
        let device = self.device.clone();
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("megamath-gpu-wait".into())
            .spawn(move || {
                let result = catch_unwind(AssertUnwindSafe(|| poll(&device, timeout)));
                let _ = tx.send(result.map_err(|p| panic_text(&*p)));
            })
            .map_err(|e| format!("cannot start the GPU wait thread: {e}"))?;
        let ms = timeout.as_secs_f64() * 1e3;
        match rx.recv_timeout(timeout + WAIT_GRACE) {
            Ok(Ok(Ok(_status))) => {}
            Ok(Ok(Err(wgpu::PollError::Timeout))) => {
                let why = format!(
                    "GPU wait timed out after {ms:.3} ms (the GPU poll timeout); the device may never finish its work"
                );
                self.health.poison(why.clone());
                return Err(why);
            }
            Ok(Ok(Err(e))) => return Err(self.explain(format!("GPU poll failed: {e}"))),
            Ok(Err(panic)) => {
                self.health
                    .mark_lost(format!("poll panicked: {panic}"), false);
                return Err(self.health.problem().unwrap_or(panic));
            }
            Err(_) => {
                let why = format!(
                    "GPU wait timed out: the poll did not return within {ms:.3} ms plus a {} s grace",
                    WAIT_GRACE.as_secs()
                );
                self.health.poison(why.clone());
                return Err(why);
            }
        }
        self.check_health()
    }

    /// [`Gpu::wait`] as a future: resolves when the work submitted so far has finished.
    ///
    /// Natively this is `wait` (it blocks the calling thread while it runs, with the same timeout
    /// and device-loss handling). In a browser it awaits the queue's work-done callback, which fires
    /// from the JS event loop; there is no timer there, so a device that hangs without being lost
    /// keeps the future pending, but a device-lost report resolves it with an `Err`.
    pub async fn wait_async(&self) -> Result<(), String> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.wait()
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.check_health()?;
            let (tx, rx) = crate::signal::channel();
            self.queue.on_submitted_work_done(move || tx.send(()));
            rx.recv_or(|waker| self.unhealthy_waker(waker)).await?;
            self.check_health()
        }
    }

    /// Submits `commands` and returns a handle to wait for exactly that submission with
    /// [`Gpu::wait_submitted_async`], while submissions made after it go on running. For keeping the
    /// queue full: submit the next batch, then wait for the one before.
    pub fn submit_tracked(&self, commands: wgpu::CommandBuffer) -> Submitted {
        #[cfg(not(target_arch = "wasm32"))]
        {
            Submitted {
                index: self.queue.submit([commands]),
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.queue.submit([commands]);
            let (tx, rx) = crate::signal::channel();
            self.queue.on_submitted_work_done(move || tx.send(()));
            Submitted { done: rx }
        }
    }

    /// Resolves when `submitted` has finished, as [`Gpu::wait_async`] does for all the work so far
    /// (the same timeout, device-loss and health handling), without waiting for submissions after it.
    pub async fn wait_submitted_async(&self, submitted: Submitted) -> Result<(), String> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.wait_polling(move |device, timeout| {
                device.poll(wgpu::PollType::Wait {
                    submission_index: submitted.index,
                    timeout: Some(timeout),
                })
            })
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.check_health()?;
            submitted
                .done
                .recv_or(|waker| self.unhealthy_waker(waker))
                .await?;
            self.check_health()
        }
    }

    /// For [`crate::signal`] futures: registers `waker` to be woken on a loss and reports one.
    #[cfg(target_arch = "wasm32")]
    fn unhealthy_waker(&self, waker: &std::task::Waker) -> Option<String> {
        self.health.register(waker);
        self.health.problem()
    }

    /// Copies the first `bytes` of `staging` (a `MAP_READ` buffer whose copy has been submitted)
    /// back to the host. The mapping goes through [`Gpu::wait`] and a channel, so a lost device or a
    /// hung wait is an `Err`, never a panic or a hang.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_back(&self, staging: &wgpu::Buffer, bytes: u64) -> Result<Vec<u32>, String> {
        let slice = staging.slice(..bytes);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.wait()?;
        // The callback runs inside the poll that completed the copy, so it has normally fired
        // already; the short fixed guard only catches a mapping that never completes, which is
        // treated like a timed-out wait (the Gpu is poisoned).
        match rx.recv_timeout(READBACK_GUARD) {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(self.explain(format!("mapping readback buffer failed: {e}"))),
            Err(_) => {
                let why = format!(
                    "GPU wait timed out: the readback mapping did not complete within {} s after the wait",
                    READBACK_GUARD.as_secs()
                );
                self.health.poison(why.clone());
                return Err(self.explain(why));
            }
        }
        self.copy_mapped(staging, bytes)
    }

    /// [`Gpu::read_back`] as a future (see [`Gpu::wait_async`] for how waiting differs in a browser).
    pub async fn read_back_async(
        &self,
        staging: &wgpu::Buffer,
        bytes: u64,
    ) -> Result<Vec<u32>, String> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.read_back(staging, bytes)
        }
        #[cfg(target_arch = "wasm32")]
        {
            let slice = staging.slice(..bytes);
            let (tx, rx) = crate::signal::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| tx.send(r));
            match rx.recv_or(|waker| self.unhealthy_waker(waker)).await {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    return Err(self.explain(format!("mapping readback buffer failed: {e}")));
                }
                Err(why) => return Err(self.explain(why)),
            }
            self.copy_mapped(staging, bytes)
        }
    }

    /// Reads the mapped `staging` range into a vector and unmaps it.
    fn copy_mapped(&self, staging: &wgpu::Buffer, bytes: u64) -> Result<Vec<u32>, String> {
        let slice = staging.slice(..bytes);
        let x = {
            let view = slice
                .get_mapped_range()
                .map_err(|e| self.explain(format!("readback buffer not mapped: {e}")))?;
            bytemuck::cast_slice::<u8, u32>(&view).to_vec()
        };
        staging.unmap();
        Ok(x)
    }

    /// One line per adapter wgpu can enumerate (name, backend, driver, subgroup support).
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn list_adapters_async(instance_backends: Option<wgpu::Backends>) -> Vec<String> {
        let instance = shared_instance(instance_backends);
        instance
            .enumerate_adapters(wgpu::Backends::all())
            .await
            .iter()
            .map(|a| {
                let i = a.get_info();
                format!(
                    "{} subgroups={}",
                    describe(&i),
                    a.features().contains(wgpu::Features::SUBGROUP)
                )
            })
            .collect()
    }

    pub fn describe(&self) -> String {
        describe(&self.info)
    }

    /// Whether `tpi` lanes per number fit this adapter's subgroups. One lane per number always does: it
    /// uses no subgroup operation.
    pub fn check_subgroups(&self, tpi: u32) -> Result<(), String> {
        if tpi == 1 {
            return Ok(());
        }
        if !self.has_subgroups {
            return Err("adapter lacks wgpu::Features::SUBGROUP".into());
        }
        let (lo, hi) = (self.info.subgroup_min_size, self.info.subgroup_max_size);
        if lo < tpi || lo % tpi != 0 || hi % tpi != 0 {
            return Err(format!(
                "subgroup size {lo}..{hi} is not a multiple of tpi {tpi}"
            ));
        }
        Ok(())
    }
}

/// Input arrays, one entry per instance: moduli, -n^-1 mod 2^limb_bits, and starting values, as limbs.
///
/// A `Batch` does not record which [`LimbScheme`] packed it: [`run_async`] only checks that the limb count
/// matches the configuration's. A batch packed for one scheme and run with a configuration of the
/// other scheme (with the same limb count) gives garbage without an error. Build the batch for the
/// configuration you run it with (`Batch::from_values_cfg`).
pub struct Batch {
    pub count: u32,
    /// Limbs per number.
    pub limbs: usize,
    pub n: Vec<u32>,
    pub ninv: Vec<u32>,
    pub x: Vec<u32>,
}

impl Batch {
    /// Batch at the Phase 0 size class (160 limbs).
    pub fn from_values(values: &[(BigUint, BigUint)]) -> Batch {
        Self::from_values_n(values, LIMBS)
    }

    /// Batch of `limbs`-limb numbers (every value must fit in `limbs` limbs).
    pub fn from_values_n(values: &[(BigUint, BigUint)], limbs: usize) -> Batch {
        Self::from_values_scheme(LimbScheme::Limb13, values, limbs)
    }

    /// Batch for `cfg`: its limb count, packed with its scheme's radix (every value must fit).
    pub fn from_values_cfg(values: &[(BigUint, BigUint)], cfg: &KernelConfig) -> Batch {
        Self::from_values_scheme(cfg.scheme, values, cfg.limbs as usize)
    }

    fn from_values_scheme(
        scheme: LimbScheme,
        values: &[(BigUint, BigUint)],
        limbs: usize,
    ) -> Batch {
        let mut b = Batch {
            count: values.len() as u32,
            limbs,
            n: Vec::new(),
            ninv: Vec::new(),
            x: Vec::new(),
        };
        for (n, x) in values {
            assert!(x < &(n * 2u32), "x must be below 2n");
            b.n.extend(scheme.pack(n, limbs));
            b.ninv.push(scheme.neg_inv(n));
            b.x.extend(scheme.pack(x, limbs));
        }
        b
    }

    /// `count` random (odd modulus of exactly `bits` bits, x below modulus) pairs.
    pub fn random_values(count: u32, bits: u32, seed: u64) -> Vec<(BigUint, BigUint)> {
        let mut rng = XorShift64::new(seed);
        (0..count)
            .map(|_| {
                let n = random_odd_modulus(&mut rng, bits);
                let x = random_below(&mut rng, &n);
                (n, x)
            })
            .collect()
    }
}

pub struct Run {
    pub x: Vec<u32>,
    pub best_secs: f64,
}

/// Runs `f` with Validation, Internal and OutOfMemory error scopes active, so that errors raised
/// while creating shader modules, pipelines, buffers or bind groups come back as `Err` instead of
/// reaching wgpu's uncaptured-error handler (which panics).
pub(crate) async fn guarded<T>(
    device: &wgpu::Device,
    what: &str,
    f: impl FnOnce() -> T,
) -> Result<T, String> {
    let scopes = [
        wgpu::ErrorFilter::OutOfMemory,
        wgpu::ErrorFilter::Internal,
        wgpu::ErrorFilter::Validation,
    ]
    .map(|filter| device.push_error_scope(filter));
    let out = f();
    let mut first = None;
    for scope in scopes.into_iter().rev() {
        let popped = scope.pop().await;
        first = first.or(popped);
    }
    match first {
        Some(e) => Err(format!("{what} rejected: {e}")),
        None => Ok(out),
    }
}

/// Uploads `batch`, runs `repeats` dispatches of `squarings` Montgomery squarings each (every
/// dispatch continues from the previous one's output), and reads the result back. A lost device, a
/// timed-out wait or an uncaptured wgpu error is an `Err` (see [`Gpu::check_health`]).
///
/// `batch` must have been packed for `cfg`'s limb scheme (see the warning on [`Batch`]): only the
/// limb count is checked.
///
/// This compiles the kernel on every call. To run one configuration many times (timing, tuning),
/// get it once from [`Gpu::kernel_async`] with [`Mode::Squaring`] and call
/// [`Kernel::run_squarings_async`].
///
/// Errors come in this order: the configuration, the adapter's capabilities, the batch, then the
/// device (compiling, then buffers and the dispatch).
pub async fn run_async(
    gpu: &Gpu,
    cfg: KernelConfig,
    batch: &Batch,
    squarings: u32,
    repeats: u32,
) -> Result<Run, String> {
    cfg.validate()?;
    cfg.check_caps(gpu.caps())?;
    check_batch(&cfg, batch)?;
    Kernel::compile_async(gpu, cfg, Mode::Squaring)
        .await?
        .run_squarings_async(gpu, batch, squarings, repeats)
        .await
}

/// Checks `batch` against `cfg` (count, limb count, lengths, dispatch size) and returns the number of
/// workgroups a dispatch needs.
fn check_batch(cfg: &KernelConfig, batch: &Batch) -> Result<u32, String> {
    let count = batch.count as usize;
    let limbs = cfg.limbs as usize;
    if count == 0 {
        return Err("batch is empty".into());
    }
    if batch.limbs != limbs {
        return Err(format!(
            "batch has {} limbs per number but the configuration expects {limbs}",
            batch.limbs
        ));
    }
    if batch.x.len() != count * limbs || batch.n.len() != count * limbs || batch.ninv.len() != count
    {
        return Err(format!(
            "batch lengths do not match count {count}: x {}, n {}, ninv {} (expected {}, {}, {count})",
            batch.x.len(),
            batch.n.len(),
            batch.ninv.len(),
            count * limbs,
            count * limbs
        ));
    }
    let groups = batch.count.div_ceil(cfg.instances_per_workgroup());
    if groups > 65535 {
        return Err(format!(
            "{groups} workgroups exceeds the 65535 per dispatch limit"
        ));
    }
    Ok(groups)
}

/// The device part of [`Kernel::run_squarings_async`] (inputs already validated); any `Err` is passed
/// through [`Gpu::explain`] by the caller.
async fn run_on_device(
    gpu: &Gpu,
    pipeline: &wgpu::ComputePipeline,
    cfg: KernelConfig,
    batch: &Batch,
    squarings: u32,
    repeats: u32,
    groups: u32,
) -> Result<Run, String> {
    let (count, limbs) = (batch.count as usize, cfg.limbs as usize);
    let (device, queue) = (&gpu.device, &gpu.queue);
    let words = (count * limbs) as u64;
    let (params, n_buf, ninv_buf, x_buf, staging) = guarded(device, "buffer creation", || {
        let storage = |label: &str, size: u64, extra: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
                mapped_at_creation: false,
            })
        };
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let n_buf = storage("n", words * 4, wgpu::BufferUsages::empty());
        let ninv_buf = storage(
            "ninv",
            u64::from(batch.count) * 4,
            wgpu::BufferUsages::empty(),
        );
        let x_buf = storage("x", words * 4, wgpu::BufferUsages::COPY_SRC);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size: words * 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &params,
            0,
            bytemuck::cast_slice(&[batch.count, squarings, 0u32, 0u32]),
        );
        queue.write_buffer(&n_buf, 0, bytemuck::cast_slice(&batch.n));
        queue.write_buffer(&ninv_buf, 0, bytemuck::cast_slice(&batch.ninv));
        queue.write_buffer(&x_buf, 0, bytemuck::cast_slice(&batch.x));
        (params, n_buf, ninv_buf, x_buf, staging)
    })
    .await?;

    let bind_group = guarded(device, "bind group creation", || {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: n_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ninv_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: x_buf.as_entire_binding(),
                },
            ],
        })
    })
    .await?;
    let mut best = f64::MAX;
    for _ in 0..repeats.max(1) {
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        let t = Instant::now();
        queue.submit([enc.finish()]);
        gpu.wait_async().await?;
        best = best.min(t.elapsed().as_secs_f64());
    }
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(&x_buf, 0, &staging, 0, words * 4);
    queue.submit([enc.finish()]);
    let x = gpu.read_back_async(&staging, words * 4).await?;
    Ok(Run { x, best_secs: best })
}

/// Multiplies each `(n, a, b)` `times` times on the device (`a <- a * b * R^-1 mod n`) and returns the
/// result limbs (`values.len() * cfg.limbs` words, in `cfg`'s limb scheme). Every `n` must be odd
/// with `16n < R`, and every `a` and `b` below `4n`. A differential-test harness for the multiply
/// kernel the Gerbicz check uses.
pub async fn run_mul_async(
    gpu: &Gpu,
    cfg: KernelConfig,
    values: &[(BigUint, BigUint, BigUint)],
    times: u32,
) -> Result<Vec<u32>, String> {
    cfg.validate()?;
    cfg.check_caps(gpu.caps())?;
    check_mul_values(&cfg, values)?;
    Kernel::compile_async(gpu, cfg, Mode::Multiply)
        .await?
        .run_multiplies_async(gpu, values, times)
        .await
}

/// Checks the operands of a multiply run against `cfg` and returns the instance count and the
/// number of workgroups a dispatch needs.
fn check_mul_values(
    cfg: &KernelConfig,
    values: &[(BigUint, BigUint, BigUint)],
) -> Result<(u32, u32), String> {
    if values.is_empty() {
        return Err("no values to multiply".into());
    }
    let count = u32::try_from(values.len())
        .map_err(|_| format!("{} values exceed the u32 instance count", values.len()))?;
    let r_bits = u64::from(cfg.r_bits());
    for (i, (n, a, b)) in values.iter().enumerate() {
        // R > 16n: n has at most r_bits - 4 bits.
        if !n.bit(0) || n.bits() + 4 > r_bits {
            return Err(format!(
                "value {i}: n must be odd with 16n < R = 2^{r_bits} for {cfg:?}"
            ));
        }
        let four_n = n * 4u32;
        if *a >= four_n || *b >= four_n {
            return Err(format!("value {i}: operands must be below 4n"));
        }
    }
    let groups = count.div_ceil(cfg.instances_per_workgroup());
    if groups > 65535 {
        return Err(format!(
            "{groups} workgroups exceeds the 65535 per dispatch limit"
        ));
    }
    Ok((count, groups))
}

/// The device part of [`Kernel::run_multiplies_async`] (inputs already validated); any `Err` is passed through
/// [`Gpu::explain`] by the caller.
async fn mul_on_device(
    gpu: &Gpu,
    pipeline: &wgpu::ComputePipeline,
    cfg: KernelConfig,
    values: &[(BigUint, BigUint, BigUint)],
    times: u32,
    count: u32,
    groups: u32,
) -> Result<Vec<u32>, String> {
    let limbs = cfg.limbs as usize;
    let scheme = cfg.scheme;
    let mut n_words = Vec::with_capacity(values.len() * limbs);
    let mut ninv_words = Vec::with_capacity(values.len());
    let mut a_words = Vec::with_capacity(values.len() * limbs);
    let mut b_words = Vec::with_capacity(values.len() * limbs);
    for (n, a, b) in values {
        n_words.extend(scheme.pack(n, limbs));
        ninv_words.push(scheme.neg_inv(n));
        a_words.extend(scheme.pack(a, limbs));
        b_words.extend(scheme.pack(b, limbs));
    }
    let (device, queue) = (&gpu.device, &gpu.queue);
    let bytes = (values.len() * limbs * 4) as u64;
    let (params, n_buf, ninv_buf, x_buf, b_buf, staging) =
        guarded(device, "buffer creation", || {
            let storage = |label: &str, size: u64, extra: wgpu::BufferUsages| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
                    mapped_at_creation: false,
                })
            };
            let params = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("params"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let n_buf = storage("n", bytes, wgpu::BufferUsages::empty());
            let ninv_buf = storage("ninv", u64::from(count) * 4, wgpu::BufferUsages::empty());
            let x_buf = storage("x", bytes, wgpu::BufferUsages::COPY_SRC);
            let b_buf = storage("b", bytes, wgpu::BufferUsages::empty());
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("staging"),
                size: bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(
                &params,
                0,
                bytemuck::cast_slice(&[count, times, 0u32, 0u32]),
            );
            queue.write_buffer(&n_buf, 0, bytemuck::cast_slice(&n_words));
            queue.write_buffer(&ninv_buf, 0, bytemuck::cast_slice(&ninv_words));
            queue.write_buffer(&x_buf, 0, bytemuck::cast_slice(&a_words));
            queue.write_buffer(&b_buf, 0, bytemuck::cast_slice(&b_words));
            (params, n_buf, ninv_buf, x_buf, b_buf, staging)
        })
        .await?;

    let bind_group = guarded(device, "bind group creation", || {
        let entries: Vec<wgpu::BindGroupEntry> = [&params, &n_buf, &ninv_buf, &x_buf, &b_buf]
            .into_iter()
            .zip(0u32..)
            .map(|(buf, binding)| wgpu::BindGroupEntry {
                binding,
                resource: buf.as_entire_binding(),
            })
            .collect();
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        })
    })
    .await?;
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(groups, 1, 1);
    }
    enc.copy_buffer_to_buffer(&x_buf, 0, &staging, 0, bytes);
    queue.submit([enc.finish()]);
    gpu.wait_async().await?;
    gpu.read_back_async(&staging, bytes).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn the_device_index_counts_within_the_first_backend_whatever_the_enumeration_order() {
        use wgpu::Backend::{Dx12, Gl, Metal, Vulkan};
        assert_eq!(preferred_backend([Dx12, Vulkan, Gl]), Some(Vulkan));
        assert_eq!(preferred_backend([Gl, Dx12]), Some(Dx12));
        assert_eq!(preferred_backend([Gl, Metal]), Some(Metal));
        assert_eq!(preferred_backend([Gl]), Some(Gl));
        assert_eq!(preferred_backend([]), None);
    }

    #[test]
    fn parses_backend_lists() {
        assert_eq!(
            parse_instance_backends("vulkan").unwrap(),
            wgpu::Backends::VULKAN
        );
        assert_eq!(
            parse_instance_backends(" Vulkan , DX12 ").unwrap(),
            wgpu::Backends::VULKAN | wgpu::Backends::DX12
        );
        assert_eq!(
            parse_instance_backends("primary").unwrap(),
            wgpu::Backends::PRIMARY
        );
        assert_eq!(
            parse_instance_backends("primary,gl").unwrap(),
            wgpu::Backends::PRIMARY | wgpu::Backends::GL
        );
        assert_eq!(
            parse_instance_backends("all").unwrap(),
            wgpu::Backends::all()
        );
        assert_eq!(
            parse_instance_backends("vulkan,,").unwrap(),
            wgpu::Backends::VULKAN
        );
    }

    #[test]
    fn classifies_device_level_errors() {
        assert!(is_device_error("device lost: Destroyed"));
        assert!(is_device_error(
            "buffer creation rejected: Parent device is lost"
        ));
        assert!(is_device_error("GPU wait timed out after 1.000 ms"));
        assert!(is_device_error("uncaptured wgpu error: Validation Error"));
        assert!(!is_device_error(
            "compute pipeline for KernelConfig { .. } rejected: Validation Error"
        ));
        assert!(!is_device_error(
            "subgroup size 32..32 is not a multiple of tpi 64"
        ));
    }

    #[test]
    fn health_reports_the_most_serious_problem_first() {
        let h = Health::default();
        assert_eq!(h.problem(), None);
        lock(&h.errors).push("bad usage".into());
        assert_eq!(h.problem().unwrap(), "uncaptured wgpu error: bad usage");
        h.mark_lost("Unknown: driver".into(), false);
        assert!(h.leak_on_drop(), "a driver loss leaks the device on drop");
        // A later destroy() (for instance the engine's test hook) must not make it look idle.
        h.mark_lost("second loss is ignored".into(), true);
        assert_eq!(h.problem().unwrap(), "device lost: Unknown: driver");
        assert!(
            !h.destroyed.load(Ordering::SeqCst),
            "the second loss did not set destroyed"
        );
        assert!(h.leak_on_drop(), "still a driver loss");
        h.poison("GPU wait timed out after 1 ms".into());
        assert_eq!(h.problem().unwrap(), "GPU wait timed out after 1 ms");
    }

    #[test]
    fn a_first_loss_by_destroy_is_idle_and_dropped_normally() {
        let h = Health::default();
        assert!(!h.leak_on_drop());
        h.mark_lost("Destroyed".into(), true);
        assert!(!h.leak_on_drop());
        h.poison("GPU wait timed out".into());
        assert!(h.leak_on_drop(), "a timeout always leaks");
    }

    fn adapter(name: &str) -> wgpu::AdapterInfo {
        let mut a = wgpu::AdapterInfo::new(wgpu::DeviceType::DiscreteGpu, wgpu::Backend::Vulkan);
        a.name = name.into();
        a.vendor = 0x10de;
        a.device = 0x2860;
        a.driver = "NVIDIA".into();
        a.driver_info = "580.178.04".into();
        a.subgroup_min_size = 32;
        a.subgroup_max_size = 32;
        a
    }

    #[test]
    fn same_adapter_compares_identity_and_driver() {
        let a = adapter("NVIDIA GeForce RTX 4070 Laptop GPU");
        assert!(same_adapter(&a, &a.clone()));
        type Change = (&'static str, fn(&mut wgpu::AdapterInfo));
        let changes: [Change; 9] = [
            ("name", |b| b.name = "AMD Radeon 780M".into()),
            ("vendor", |b| b.vendor = 0x1002),
            ("device id", |b| b.device = 0x15bf),
            ("device type", |b| b.device_type = wgpu::DeviceType::Cpu),
            ("pci bus", |b| b.device_pci_bus_id = "0000:65:00.0".into()),
            ("backend", |b| b.backend = wgpu::Backend::Gl),
            ("driver", |b| b.driver = "llvmpipe".into()),
            ("driver version", |b| b.driver_info = "590.1".into()),
            ("subgroups", |b| b.subgroup_min_size = 16),
        ];
        for (what, change) in changes {
            let mut b = a.clone();
            change(&mut b);
            assert!(
                !same_adapter(&a, &b),
                "a different {what} is a different adapter"
            );
        }
    }

    #[test]
    fn rejects_unknown_or_empty_lists() {
        assert!(parse_instance_backends("opengl").is_err());
        assert!(parse_instance_backends("").is_err());
        assert!(parse_instance_backends(" , ").is_err());
    }

    #[test]
    fn the_default_leaves_gl_out() {
        assert_eq!(DEFAULT_INSTANCE_BACKENDS, wgpu::Backends::PRIMARY);
        assert!(!DEFAULT_INSTANCE_BACKENDS.contains(wgpu::Backends::GL));
    }
}
