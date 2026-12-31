//! The Rust Fermat runner, the huge multiply and the Mersenne engine on the page's own WebGPU (wasm32
//! only; `lib.rs` has the build steps).
//!
//! A browser has no 64-bit shader integers, so the Fermat runner uses the 13-bit limb scheme, and the
//! huge multiply and the Mersenne engine their emulated form (`Int64Mode::Emulated`, which they pick
//! by themselves on such a device). The Fermat kernel shape is fixed by the caller (`tpi`, `wg`);
//! there is no autotuner in the browser yet.
//!
//! [`cpu_fermat_hex`] and [`cpu_fermat_checked_hex`] are the library's CPU Fermat test compiled to
//! wasm. They need no [`Engine`] and no WebGPU, and run on the calling thread.

use megamath::executor::gpu::hugemul::HugeMul;
use megamath::executor::gpu::mersenne::{
    CheckOptions, Checkpoint, MersenneEngine, Prp3Outcome, StopAt, prp3_checked_async,
    prp3_run_async,
};
use megamath::executor::gpu::runner::Runner;
use megamath::executor::gpu::{AdapterSelector, Gpu};
use megamath::kernel::{KernelConfig, Variant, parse_squaring};
use megamath::ntheory::modexp::{fermat_base2, fermat_base2_gec};
use megamath::primality::Verdict;
use megamath::scheme::LimbScheme;
use num_bigint::BigUint;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use wasm_bindgen::prelude::*;

/// The most candidates one dispatch takes (the runner clamps it further to the device limits).
const CAPACITY: u32 = 4096;

fn js(e: String) -> JsError {
    JsError::new(&e)
}

/// One number given as a hex string.
fn hex(what: &str, h: &str) -> Result<BigUint, JsError> {
    BigUint::parse_bytes(h.as_bytes(), 16)
        .ok_or_else(|| JsError::new(&format!("{what} is not a hex number")))
}

/// Candidates given as hex strings.
fn parse_hex(candidates: &[String]) -> Result<Vec<BigUint>, JsError> {
    candidates
        .iter()
        .enumerate()
        .map(|(i, h)| {
            BigUint::parse_bytes(h.as_bytes(), 16)
                .ok_or_else(|| JsError::new(&format!("candidate {i} is not a hex number")))
        })
        .collect()
}

/// The CPU's base-2 Fermat verdict (1 = probable prime, 0 = composite) for one non-negative number of
/// any size, given as a hex string. Numbers below 2 and even numbers are composite, except 2, which
/// passes. Blocks the calling thread until it is done. A malformed number is thrown as a JS error.
#[wasm_bindgen]
pub fn cpu_fermat_hex(candidate: &str) -> Result<u8, JsError> {
    Ok(Verdict::from_prp(fermat_base2(&hex("candidate", candidate)?)).byte())
}

/// [`cpu_fermat_hex`] with the Gerbicz error check: the verdict byte is 0 (composite), 1 (probable
/// prime) or 2 (the check failed, so the verdict cannot be trusted).
#[wasm_bindgen]
pub fn cpu_fermat_checked_hex(candidate: &str) -> Result<u8, JsError> {
    Ok(fermat_base2_gec(&hex("candidate", candidate)?).byte())
}

/// An open WebGPU device.
#[wasm_bindgen]
pub struct Engine {
    gpu: Gpu,
    stop: Arc<AtomicBool>,
}

/// Where a call of [`Engine::mersenne_prp3_piece`] left the test.
#[wasm_bindgen]
pub struct Prp3Piece {
    outcome: Prp3Outcome,
}

#[wasm_bindgen]
impl Prp3Piece {
    /// The checkpoint to continue from, or `undefined` when the test is complete.
    pub fn checkpoint(&self) -> Option<Vec<u8>> {
        match &self.outcome {
            Prp3Outcome::Stopped(c) => Some(c.to_bytes()),
            Prp3Outcome::Finished(_) => None,
        }
    }

    /// Squarings done, or `undefined` when the test is complete.
    pub fn iterations(&self) -> Option<f64> {
        match &self.outcome {
            Prp3Outcome::Stopped(c) => Some(c.iterations() as f64),
            Prp3Outcome::Finished(_) => None,
        }
    }

    /// The residue as hex (9 for a probable prime), or `undefined` when the test is not complete.
    pub fn residue(&self) -> Option<String> {
        match &self.outcome {
            Prp3Outcome::Stopped(_) => None,
            Prp3Outcome::Finished(r) => Some(r.residue.to_str_radix(16)),
        }
    }

    /// Verifications passed in the whole test so far.
    pub fn verifications(&self) -> f64 {
        match &self.outcome {
            Prp3Outcome::Stopped(c) => c.verifications() as f64,
            Prp3Outcome::Finished(r) => r.verifications as f64,
        }
    }

    /// Failed verifications, and reads that disagreed, in the whole test so far.
    pub fn errors(&self) -> u32 {
        match &self.outcome {
            Prp3Outcome::Stopped(c) => c.errors(),
            Prp3Outcome::Finished(r) => r.errors,
        }
    }
}

#[wasm_bindgen]
impl Engine {
    /// Opens the page's WebGPU adapter and device (13-bit kernels need subgroups, except at one lane
    /// per number, `tpi` 1).
    pub async fn open() -> Result<Engine, JsError> {
        let gpu = Gpu::open_async(&AdapterSelector::default())
            .await
            .map_err(js)?;
        Ok(Engine {
            gpu,
            stop: Arc::new(AtomicBool::new(false)),
        })
    }

    /// What was opened: adapter, backend, subgroup sizes and the capabilities the kernels need.
    pub fn describe(&self) -> String {
        format!(
            "{} | subgroups: {} | int64: {}",
            self.gpu.describe(),
            self.gpu.has_subgroups,
            self.gpu.has_int64
        )
    }

    /// Base-2 Fermat verdicts (1 = probable prime) for `candidates`, hex strings of odd numbers that
    /// each have exactly `bits` bits, using the 13-bit unrolled kernel with `tpi` lanes per number,
    /// workgroup size `wg` and the squaring named by `squaring` (`fused`, `symmetric` or
    /// `symmetric-pairs`). Verdicts come back in input order. Errors (a lost device, a rejected
    /// kernel, an unknown squaring name, a malformed candidate) are thrown as JS errors.
    pub async fn fermat_hex(
        &self,
        bits: u32,
        candidates: Vec<String>,
        tpi: u32,
        wg: u32,
        squaring: String,
    ) -> Result<Vec<u8>, JsError> {
        let ns = parse_hex(&candidates)?;
        let cfg = config(bits, tpi, wg, &squaring)?;
        let mut runner = Runner::new_async(&self.gpu, cfg, bits, CAPACITY)
            .await
            .map_err(js)?;
        let verdicts = runner.fermat_async(&self.gpu, &ns).await.map_err(js)?;
        Ok(verdicts.into_iter().map(|v| v.byte()).collect())
    }

    /// [`Engine::fermat_hex`] with the Gerbicz error check: verdict bytes are 0 (composite), 1
    /// (probable prime) or 2 (the check failed, so the verdict cannot be trusted).
    pub async fn fermat_checked_hex(
        &self,
        bits: u32,
        candidates: Vec<String>,
        tpi: u32,
        wg: u32,
        squaring: String,
    ) -> Result<Vec<u8>, JsError> {
        let ns = parse_hex(&candidates)?;
        let cfg = config(bits, tpi, wg, &squaring)?;
        let mut runner = Runner::new_async(&self.gpu, cfg, bits, CAPACITY)
            .await
            .map_err(js)?;
        runner.enable_gec_async(&self.gpu).await.map_err(js)?;
        let verdicts = runner
            .fermat_checked_async(&self.gpu, &ns)
            .await
            .map_err(js)?;
        Ok(verdicts.into_iter().map(|v| v.byte()).collect())
    }

    /// The product of two non-negative hex numbers on the GPU huge multiply, as hex, with the
    /// multiply's residue check on when `checked`. The form the multiply runs in is
    /// [`Engine::huge_mul_mode`].
    pub async fn huge_mul_hex(
        &self,
        a: String,
        b: String,
        checked: bool,
    ) -> Result<String, JsError> {
        let (a, b) = (hex("a", &a)?, hex("b", &b)?);
        let mul = HugeMul::new_async(&self.gpu)
            .await
            .map_err(js)?
            .with_check(checked);
        let product = mul
            .mul_limbs_async(&self.gpu, &a.to_u32_digits(), &b.to_u32_digits())
            .await
            .map_err(js)?;
        Ok(BigUint::new(product).to_str_radix(16))
    }

    /// The name of the form the huge multiply and the Mersenne engine pick on this device.
    pub fn huge_mul_mode(&self) -> String {
        megamath::kernel::Int64Mode::for_caps(self.gpu.caps())
            .name()
            .to_string()
    }

    /// On the Mersenne engine for `2^p - 1`: `x^(2^k) mod 2^p - 1` and `d x mod 2^p - 1` (through the
    /// Gerbicz-Li check product), both as hex, from hex `x` and `d`.
    pub async fn mersenne_square_mul_hex(
        &self,
        p: u32,
        x: String,
        d: String,
        k: u32,
    ) -> Result<Vec<String>, JsError> {
        let (x, d) = (hex("x", &x)?, hex("d", &d)?);
        let mut engine = MersenneEngine::new_async(&self.gpu, p).await.map_err(js)?;
        engine.enable_check_async(&self.gpu).await.map_err(js)?;
        let t = engine.ibdwt().clone();
        engine.set_words(&self.gpu, &t.to_words(&x)).map_err(js)?;
        engine.set_check(&self.gpu, &t.to_words(&d)).map_err(js)?;
        engine.mul_check_async(&self.gpu).await.map_err(js)?;
        engine
            .square_async(&self.gpu, u64::from(k))
            .await
            .map_err(js)?;
        let squared = engine.words_async(&self.gpu).await.map_err(js)?;
        let product = engine.check_words_async(&self.gpu).await.map_err(js)?;
        Ok(vec![
            t.value(&squared).to_str_radix(16),
            t.value(&product).to_str_radix(16),
        ])
    }

    /// The Gerbicz-Li checked probable-prime test of `2^p - 1` (`block` squarings per block, a
    /// verification every `blocks_per_verify` blocks): `[residue hex, verifications, errors]`; the
    /// residue is 9 for a probable prime.
    pub async fn mersenne_prp3(
        &self,
        p: u32,
        block: u32,
        blocks_per_verify: u32,
    ) -> Result<Vec<String>, JsError> {
        let opts = CheckOptions {
            block,
            blocks_per_verify,
            ..CheckOptions::default()
        };
        let report = prp3_checked_async(&self.gpu, p, &opts, |_, _| {})
            .await
            .map_err(js)?;
        Ok(vec![
            report.residue.to_str_radix(16),
            report.verifications.to_string(),
            report.errors.to_string(),
        ])
    }

    /// One piece of the test [`Engine::mersenne_prp3`] runs whole: from `checkpoint` (bytes of an
    /// earlier piece; the settings are then the checkpoint's) or from the start, for about `seconds`
    /// or until [`Engine::mersenne_stop`], at least one block.
    pub async fn mersenne_prp3_piece(
        &self,
        p: u32,
        block: u32,
        blocks_per_verify: u32,
        checkpoint: Option<Vec<u8>>,
        seconds: f64,
    ) -> Result<Prp3Piece, JsError> {
        let budget = Duration::try_from_secs_f64(seconds)
            .map_err(|e| JsError::new(&format!("seconds: {e}")))?;
        let from = checkpoint
            .map(|bytes| Checkpoint::from_bytes(&bytes))
            .transpose()
            .map_err(js)?;
        let opts = from.as_ref().map_or_else(
            || CheckOptions {
                block,
                blocks_per_verify,
                ..CheckOptions::default()
            },
            Checkpoint::options,
        );
        self.stop.store(false, Ordering::Relaxed);
        let rules = [StopAt::Elapsed(budget), StopAt::Flag(self.stop.clone())];
        let outcome = prp3_run_async(
            &self.gpu,
            p,
            from.as_ref(),
            &opts,
            |at| StopAt::any(&rules, at),
            |_| {},
        )
        .await
        .map_err(js)?;
        Ok(Prp3Piece { outcome })
    }

    /// Stops the running [`Engine::mersenne_prp3_piece`] at the end of its block.
    pub fn mersenne_stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// The 13-bit unrolled configuration the entry points run, with the squaring named `squaring`.
fn config(bits: u32, tpi: u32, wg: u32, squaring: &str) -> Result<KernelConfig, JsError> {
    let (squaring, packing) = parse_squaring(squaring)
        .ok_or_else(|| JsError::new("squaring must be fused, symmetric or symmetric-pairs"))?;
    Ok(
        KernelConfig::for_bits_scheme(LimbScheme::Limb13, bits, tpi, wg, Variant::Unrolled)
            .with_squaring(squaring)
            .with_packing(packing),
    )
}
