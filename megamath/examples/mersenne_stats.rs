//! Compile every Mersenne engine stage through the real Vulkan driver and print what the driver
//! reports about it (VK_KHR_pipeline_executable_properties): registers, shared memory, spills and
//! the like, for working out occupancy. Based on `pipeline_stats`, with the same SPIR-V options as
//! wgpu-hal, plus `Int64` for the native form.
//!
//!   cargo run --release -p megamath --example mersenne_stats -- [DEVICE_SUBSTRING [native|emulated [narrow|wide]]]
//!
//! Prints one block per stage and executable; what the statistics are called depends on the driver.

use std::ffi::{CStr, CString};

use ash::vk;
use megamath::arith::mersenne::WordWidth;
use megamath::kernel::Int64Mode;
use megamath::kernel::mersenne::Stage;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let want = args.first().map(|s| s.to_lowercase());
    let mode = match args.get(1).map(String::as_str) {
        None | Some("native") => Int64Mode::Native,
        Some("emulated") => Int64Mode::Emulated,
        Some(other) => panic!("second argument must be native or emulated, got {other}"),
    };
    let width = match args.get(2).map(String::as_str) {
        None | Some("narrow") => WordWidth::Narrow,
        Some("medium") => WordWidth::Medium,
        Some("wide") => WordWidth::Wide,
        Some(other) => panic!("third argument must be narrow, medium or wide, got {other}"),
    };
    let int64 = mode == Int64Mode::Native;

    // SAFETY: raw Vulkan through `ash`. Every handle is created here, used only while its parent
    // (instance, device) is alive, and destroyed child first, on every path that continues; the
    // statistic and name pointers the driver returns are read before the pipeline that owns them
    // is destroyed. A failed check panics, ending the process, which the driver cleans up after.
    unsafe {
        let entry = ash::Entry::load().expect("no Vulkan loader");
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = entry
            .create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )
            .unwrap();
        let pdev = instance
            .enumerate_physical_devices()
            .unwrap()
            .into_iter()
            .find(|&d| {
                let p = instance.get_physical_device_properties(d);
                let n = CStr::from_ptr(p.device_name.as_ptr())
                    .to_string_lossy()
                    .to_lowercase();
                want.as_ref().is_none_or(|w| n.contains(w))
            })
            .expect("no matching Vulkan device");
        let props = instance.get_physical_device_properties(pdev);
        // Check everything the device is created with, so a missing one is named.
        assert!(
            props.api_version >= vk::API_VERSION_1_3,
            "the device supports Vulkan {}.{}, this needs 1.3",
            vk::api_version_major(props.api_version),
            vk::api_version_minor(props.api_version)
        );
        let has_extension = instance
            .enumerate_device_extension_properties(pdev)
            .unwrap()
            .iter()
            .any(|e| {
                e.extension_name_as_c_str() == Ok(ash::khr::pipeline_executable_properties::NAME)
            });
        assert!(
            has_extension,
            "the device lacks VK_KHR_pipeline_executable_properties"
        );
        let mut have_exec = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default();
        let mut have13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut have = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut have_exec)
            .push_next(&mut have13);
        instance.get_physical_device_features2(pdev, &mut have);
        let have_int64 = have.features.shader_int64 != 0;
        for (ok, name) in [
            (
                have_exec.pipeline_executable_info != 0,
                "pipelineExecutableInfo",
            ),
            (have13.subgroup_size_control != 0, "subgroupSizeControl"),
            (
                have13.shader_zero_initialize_workgroup_memory != 0,
                "shaderZeroInitializeWorkgroupMemory",
            ),
            (!int64 || have_int64, "shaderInt64 (try `emulated`)"),
        ] {
            assert!(ok, "the device lacks the {name} feature");
        }
        println!(
            "device: {}, driver {:#x}, {mode:?}, {width:?} words",
            CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy(),
            props.driver_version
        );
        let family = instance
            .get_physical_device_queue_family_properties(pdev)
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .unwrap() as u32;
        let priorities = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities)];
        let extensions = [ash::khr::pipeline_executable_properties::NAME.as_ptr()];
        let mut exec_props = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default()
            .pipeline_executable_info(true);
        let mut vk13 = vk::PhysicalDeviceVulkan13Features::default()
            .shader_zero_initialize_workgroup_memory(true)
            .subgroup_size_control(true);
        let features = vk::PhysicalDeviceFeatures::default().shader_int64(int64);
        let device = instance
            .create_device(
                pdev,
                &vk::DeviceCreateInfo::default()
                    .queue_create_infos(&queues)
                    .enabled_extension_names(&extensions)
                    .enabled_features(&features)
                    .push_next(&mut exec_props)
                    .push_next(&mut vk13),
                None,
            )
            .expect("create the device");
        let pep = ash::khr::pipeline_executable_properties::Device::new(&instance, &device);

        for stage in Stage::ALL {
            let source = stage.source(mode, width);
            let module = naga::front::wgsl::parse_str(&source).expect("WGSL parse");
            let caps = if int64 {
                naga::valid::Capabilities::SHADER_INT64
            } else {
                naga::valid::Capabilities::empty()
            };
            let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps)
                .validate(&module)
                .expect("WGSL validation");
            let bindings: Vec<_> = module
                .global_variables
                .iter()
                .filter_map(|(_, var)| {
                    let b = var.binding.as_ref()?;
                    let ty = match var.space {
                        naga::AddressSpace::Uniform => vk::DescriptorType::UNIFORM_BUFFER,
                        naga::AddressSpace::Storage { .. } => vk::DescriptorType::STORAGE_BUFFER,
                        _ => return None,
                    };
                    Some(
                        vk::DescriptorSetLayoutBinding::default()
                            .binding(b.binding)
                            .descriptor_type(ty)
                            .descriptor_count(1)
                            .stage_flags(vk::ShaderStageFlags::COMPUTE),
                    )
                })
                .collect();
            let set_layout = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .unwrap();
            let set_layouts = [set_layout];
            let layout = device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts),
                    None,
                )
                .unwrap();
            // As wgpu-hal's `naga_options` (see `pipeline_stats`), plus Int64 for the native form.
            use naga::back::spv::Capability as C;
            let mut capabilities = vec![
                C::Shader,
                C::Matrix,
                C::Sampled1D,
                C::Image1D,
                C::ImageQuery,
                C::DerivativeControl,
                C::StorageImageExtendedFormats,
                C::GroupNonUniform,
                C::GroupNonUniformVote,
                C::GroupNonUniformArithmetic,
                C::GroupNonUniformBallot,
                C::GroupNonUniformShuffle,
                C::GroupNonUniformShuffleRelative,
                C::GroupNonUniformQuad,
            ];
            if int64 {
                capabilities.push(C::Int64);
            }
            let options = naga::back::spv::Options {
                lang_version: (1, 6),
                flags: naga::back::spv::WriterFlags::FORCE_POINT_SIZE,
                capabilities: Some(capabilities.into_iter().collect()),
                bounds_check_policies: naga::proc::BoundsCheckPolicies {
                    index: naga::proc::BoundsCheckPolicy::Restrict,
                    buffer: naga::proc::BoundsCheckPolicy::Restrict,
                    image_load: naga::proc::BoundsCheckPolicy::Restrict,
                    binding_array: naga::proc::BoundsCheckPolicy::Unchecked,
                },
                zero_initialize_workgroup_memory:
                    naga::back::spv::ZeroInitializeWorkgroupMemoryMode::Native,
                force_loop_bounding: true,
                fake_missing_bindings: false,
                binding_map: bindings
                    .iter()
                    .map(|b| {
                        (
                            naga::ResourceBinding {
                                group: 0,
                                binding: b.binding,
                            },
                            naga::back::spv::BindingInfo {
                                descriptor_set: 0,
                                binding: b.binding,
                                binding_array_size: None,
                                external_texture: false,
                            },
                        )
                    })
                    .collect(),
                ..Default::default()
            };
            let spirv = naga::back::spv::write_vec(&module, &info, &options, None).expect("SPIR-V");
            let shader = device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spirv), None)
                .unwrap();
            let main = CString::new("main").unwrap();
            let create = [vk::ComputePipelineCreateInfo::default()
                .stage(
                    vk::PipelineShaderStageCreateInfo::default()
                        .flags(vk::PipelineShaderStageCreateFlags::ALLOW_VARYING_SUBGROUP_SIZE)
                        .stage(vk::ShaderStageFlags::COMPUTE)
                        .module(shader)
                        .name(&main),
                )
                .layout(layout)
                .flags(vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR)];
            let pipeline =
                match device.create_compute_pipelines(vk::PipelineCache::null(), &create, None) {
                    Ok(p) => p[0],
                    Err((_, e)) => {
                        println!("{}: pipeline creation failed: {e:?}", stage.name());
                        device.destroy_shader_module(shader, None);
                        device.destroy_pipeline_layout(layout, None);
                        device.destroy_descriptor_set_layout(set_layout, None);
                        continue;
                    }
                };
            let executables = pep
                .get_pipeline_executable_properties(
                    &vk::PipelineInfoKHR::default().pipeline(pipeline),
                )
                .unwrap();
            for (ei, ex) in executables.iter().enumerate() {
                println!(
                    "== {} ({}, subgroup size {})",
                    stage.name(),
                    CStr::from_ptr(ex.name.as_ptr()).to_string_lossy(),
                    ex.subgroup_size
                );
                let exec = vk::PipelineExecutableInfoKHR::default()
                    .pipeline(pipeline)
                    .executable_index(ei as u32);
                for st in pep.get_pipeline_executable_statistics(&exec).unwrap() {
                    let value = match st.format {
                        vk::PipelineExecutableStatisticFormatKHR::BOOL32 => {
                            (st.value.b32 != 0).to_string()
                        }
                        vk::PipelineExecutableStatisticFormatKHR::INT64 => st.value.i64.to_string(),
                        vk::PipelineExecutableStatisticFormatKHR::UINT64 => {
                            st.value.u64.to_string()
                        }
                        vk::PipelineExecutableStatisticFormatKHR::FLOAT64 => {
                            st.value.f64.to_string()
                        }
                        _ => "?".into(),
                    };
                    println!(
                        "   {:<32} {value}",
                        CStr::from_ptr(st.name.as_ptr()).to_string_lossy()
                    );
                }
            }
            device.destroy_pipeline(pipeline, None);
            device.destroy_shader_module(shader, None);
            device.destroy_pipeline_layout(layout, None);
            device.destroy_descriptor_set_layout(set_layout, None);
        }
        device.destroy_device(None);
        instance.destroy_instance(None);
    }
}
