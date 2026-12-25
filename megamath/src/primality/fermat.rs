//! The base-2 Fermat test as a [`PrimalityTest`], on either executor.

use super::{PrimalityTest, Verdict};
use crate::error::Error;
use crate::executor::Executor;
use crate::executor::cpu;
use crate::executor::gpu::Gpu;
use crate::executor::gpu::runner::{DEFAULT_CAPACITY, Runner, capacity_for};
use crate::kernel::KernelConfig;
use num_bigint::BigUint;
use std::collections::BTreeMap;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::Arc;

/// The base-2 Fermat probable-prime test (`2^(n-1) = 1 mod n`) for odd `n >= 3` of any mix of bit
/// lengths, on the CPU ([`Fermat::cpu`]) or the GPU ([`Fermat::gpu`]), optionally with the
/// Gerbicz-Li error check ([`Fermat::with_gerbicz`], which turns a failed check into
/// [`Verdict::Retest`]).
///
/// On the GPU the configuration is a *shape* (scheme, lanes per number, workgroup size, squaring
/// structure): it is applied at each number's own bit length ([`KernelConfig::retarget`]), and one
/// runner per length is built on first use and kept, so a second call with the same lengths (and no
/// more numbers of each) compiles and allocates nothing. Kernels come from the device's shared cache
/// ([`Gpu::kernel_async`]).
pub struct Fermat {
    backend: Backend,
    gerbicz: bool,
}

enum Backend {
    Cpu {
        threads: usize,
    },
    Gpu {
        gpu: Arc<Gpu>,
        shape: KernelConfig,
        capacity: u32,
        runners: HashMap<u32, Runner>,
    },
}

impl Fermat {
    /// The test on the CPU: `threads` workers (`0` is every core; one inline thread on wasm32).
    pub fn cpu(threads: usize) -> Fermat {
        Fermat {
            backend: Backend::Cpu { threads },
            gerbicz: false,
        }
    }

    /// The test on `gpu`, with `shape` retargeted to each number's bit length. At most
    /// [`DEFAULT_CAPACITY`] numbers per dispatch (see [`Fermat::with_capacity`]).
    pub fn gpu(gpu: Arc<Gpu>, shape: KernelConfig) -> Fermat {
        Fermat {
            backend: Backend::Gpu {
                gpu,
                shape,
                capacity: DEFAULT_CAPACITY,
                runners: HashMap::new(),
            },
            gerbicz: false,
        }
    }

    /// The test on `executor`, which is what the tuner chooses. A GPU executor needs the device it
    /// runs on in `gpu`; a CPU executor ignores it.
    pub fn on(executor: Executor, gpu: Option<Arc<Gpu>>) -> Result<Fermat, Error> {
        match (executor, gpu) {
            (Executor::Cpu { threads }, _) => Ok(Fermat::cpu(threads)),
            (Executor::Gpu(shape), Some(gpu)) => Ok(Fermat::gpu(gpu, shape)),
            (Executor::Gpu(_), None) => Err(Error::Invalid(
                "a GPU executor needs the device it runs on".into(),
            )),
        }
    }

    /// Turns the Gerbicz-Li check on or off (off by default). Set it before the first call.
    pub fn with_gerbicz(mut self, on: bool) -> Fermat {
        self.gerbicz = on;
        self
    }

    /// The most numbers per GPU dispatch (clamped to the device's limits). Set it before the first
    /// call; the CPU executor ignores it.
    pub fn with_capacity(mut self, capacity: u32) -> Fermat {
        if let Backend::Gpu { capacity: c, .. } = &mut self.backend {
            *c = capacity;
        }
        self
    }

    /// Where this test runs.
    pub fn executor(&self) -> Executor {
        match &self.backend {
            Backend::Cpu { threads } => Executor::Cpu { threads: *threads },
            Backend::Gpu { shape, .. } => Executor::Gpu(*shape),
        }
    }
}

/// `Err` unless every number is odd and at least 3 (the smallest candidate has 2 bits).
fn check_inputs(ns: &[BigUint]) -> Result<(), Error> {
    match ns.iter().position(|n| !n.bit(0) || n.bits() < 2) {
        Some(i) => Err(Error::Invalid(format!(
            "number {i} is not an odd number of at least 3"
        ))),
        None => Ok(()),
    }
}

impl PrimalityTest for Fermat {
    async fn verdicts(&mut self, ns: &[BigUint]) -> Result<Vec<Verdict>, Error> {
        check_inputs(ns)?;
        match &mut self.backend {
            Backend::Cpu { threads } => Ok(if self.gerbicz {
                cpu::fermat_batch_gec(ns, *threads)
            } else {
                cpu::fermat_batch(ns, *threads)
            }),
            Backend::Gpu {
                gpu,
                shape,
                capacity,
                runners,
            } => gpu_verdicts(gpu, *shape, *capacity, runners, self.gerbicz, ns).await,
        }
    }
}

/// The GPU path: the numbers grouped by bit length, one runner per length, the verdicts put back
/// in the order of `ns`.
async fn gpu_verdicts(
    gpu: &Gpu,
    shape: KernelConfig,
    capacity: u32,
    runners: &mut HashMap<u32, Runner>,
    gerbicz: bool,
    ns: &[BigUint],
) -> Result<Vec<Verdict>, Error> {
    let mut groups: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (i, n) in ns.iter().enumerate() {
        let bits = u32::try_from(n.bits())
            .map_err(|_| Error::Invalid(format!("number {i} has too many bits")))?;
        groups.entry(bits).or_default().push(i);
    }
    let mut out = vec![Verdict::Retest; ns.len()];
    for (bits, indices) in groups {
        let capacity = capacity_for(indices.len(), capacity);
        if runners.get(&bits).is_some_and(|r| r.outgrown_by(capacity)) {
            runners.remove(&bits);
        }
        let runner = match runners.entry(bits) {
            Entry::Occupied(o) => o.into_mut(),
            Entry::Vacant(v) => {
                let built = async {
                    let mut runner =
                        Runner::new_async(gpu, shape.retarget(bits), bits, capacity).await?;
                    if gerbicz {
                        runner.enable_gec_async(gpu).await?;
                    }
                    Ok::<Runner, String>(runner)
                }
                .await;
                v.insert(built.map_err(|e| Error::classify(gpu, e))?)
            }
        };
        let group: Vec<BigUint> = indices.iter().map(|&i| ns[i].clone()).collect();
        let run = if gerbicz {
            runner.fermat_checked_async(gpu, &group).await
        } else {
            runner.fermat_async(gpu, &group).await
        };
        match run {
            Ok(verdicts) => {
                for (&i, v) in indices.iter().zip(verdicts) {
                    out[i] = v;
                }
            }
            Err(e) => {
                let err = Error::classify(gpu, e);
                if !err.is_device() {
                    // The runner's buffers may be in an unknown state: build a fresh one next time.
                    runners.remove(&bits);
                }
                return Err(err);
            }
        }
    }
    Ok(out)
}
