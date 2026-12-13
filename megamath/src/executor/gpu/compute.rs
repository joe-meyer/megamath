//! A small generic compute helper: compile a WGSL entry point `main` and run it once over buffers the
//! caller supplies.
//!
//! The Fermat [`Runner`](super::runner::Runner) keeps persistent buffers for speed. This helper is for
//! kernels built from generated source that run once over a batch (the fixed-width multiply, the exact
//! primality test). Everything is async and every failure is an `Err` (see [`Gpu::check_health`]).

use super::{Gpu, guarded};

/// The most workgroups one dispatch may use (the WebGPU default limit).
const MAX_GROUPS: u32 = 65_535;

/// A compiled compute pipeline: entry point `main`, bind group 0.
pub struct Program {
    pipeline: wgpu::ComputePipeline,
}

impl Program {
    /// Compiles `source`, whose compute entry point must be called `main`.
    pub async fn compile_async(gpu: &Gpu, label: &str, source: String) -> Result<Program, String> {
        Self::compile_with_async(gpu, label, source, true).await
    }

    /// [`Program::compile_async`], choosing whether the pipeline zero-fills its workgroup memory
    /// before the entry point runs. WGSL requires that fill, so `false` is only for a shader that
    /// writes every workgroup word before reading it.
    pub async fn compile_with_async(
        gpu: &Gpu,
        label: &str,
        source: String,
        zero_workgroup_memory: bool,
    ) -> Result<Program, String> {
        gpu.check_health()?;
        let device = &gpu.device;
        let compiled = async {
            let module = guarded(device, &format!("{label} shader module"), || {
                device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                })
            })
            .await?;
            guarded(device, &format!("{label} compute pipeline"), || {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: None,
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        zero_initialize_workgroup_memory: zero_workgroup_memory,
                        ..Default::default()
                    },
                    cache: None,
                })
            })
            .await
        };
        let pipeline = compiled.await.map_err(|e| gpu.explain(e))?;
        Ok(Program { pipeline })
    }

    /// The compiled pipeline, for callers that build their own bind groups and passes.
    pub(crate) fn pipeline(&self) -> &wgpu::ComputePipeline {
        &self.pipeline
    }

    /// Runs the program once and returns its output.
    ///
    /// Binding 0 is a uniform buffer holding `params` (zero-padded to a multiple of four words, at
    /// least four); bindings `1..=inputs.len()` are read-only storage buffers holding `inputs`; the
    /// next binding is the read-write output of `out_words` words, zero-initialised. `groups`
    /// workgroups are dispatched (`1..=65535`). Every binding must be used by the entry point.
    pub async fn run_async(
        &self,
        gpu: &Gpu,
        params: &[u32],
        inputs: &[&[u32]],
        out_words: usize,
        groups: u32,
    ) -> Result<Vec<u32>, String> {
        gpu.check_health()?;
        if groups == 0 || groups > MAX_GROUPS {
            return Err(format!(
                "{groups} workgroups is outside 1..={MAX_GROUPS} per dispatch"
            ));
        }
        let limit = gpu.device.limits().max_storage_buffer_binding_size;
        let sizes = inputs
            .iter()
            .map(|s| s.len())
            .chain(std::iter::once(out_words));
        for (i, words) in sizes.enumerate() {
            let bytes = words as u64 * 4;
            if bytes > limit {
                return Err(format!(
                    "buffer {i} needs {bytes} bytes, over the device's storage binding limit of {limit}"
                ));
            }
        }
        self.run_on_device(gpu, params, inputs, out_words, groups)
            .await
            .map_err(|e| gpu.explain(e))
    }

    async fn run_on_device(
        &self,
        gpu: &Gpu,
        params: &[u32],
        inputs: &[&[u32]],
        out_words: usize,
        groups: u32,
    ) -> Result<Vec<u32>, String> {
        let (device, queue) = (&gpu.device, &gpu.queue);
        let out_bytes = (out_words.max(1) * 4) as u64;
        let mut padded = params.to_vec();
        padded.resize(padded.len().div_ceil(4).max(1) * 4, 0);
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let (param_buf, in_bufs, out_buf, staging) = guarded(device, "buffer creation", || {
            let param_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("params"),
                size: (padded.len() * 4) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&param_buf, 0, bytemuck::cast_slice(&padded));
            let in_bufs: Vec<wgpu::Buffer> = inputs
                .iter()
                .map(|data| {
                    let buf = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("input"),
                        size: (data.len().max(1) * 4) as u64,
                        usage: storage,
                        mapped_at_creation: false,
                    });
                    if !data.is_empty() {
                        queue.write_buffer(&buf, 0, bytemuck::cast_slice(data));
                    }
                    buf
                })
                .collect();
            let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("output"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("staging"),
                size: out_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (param_buf, in_bufs, out_buf, staging)
        })
        .await?;

        let bind_group = guarded(device, "bind group creation", || {
            let mut entries = vec![wgpu::BindGroupEntry {
                binding: 0,
                resource: param_buf.as_entire_binding(),
            }];
            for (i, buf) in in_bufs.iter().enumerate() {
                entries.push(wgpu::BindGroupEntry {
                    binding: i as u32 + 1,
                    resource: buf.as_entire_binding(),
                });
            }
            entries.push(wgpu::BindGroupEntry {
                binding: in_bufs.len() as u32 + 1,
                resource: out_buf.as_entire_binding(),
            });
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.pipeline.get_bind_group_layout(0),
                entries: &entries,
            })
        })
        .await?;

        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, out_bytes);
        queue.submit([enc.finish()]);
        let mut words = gpu.read_back_async(&staging, out_bytes).await?;
        words.truncate(out_words);
        Ok(words)
    }
}
