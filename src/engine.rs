//! What runs a stage on a device: a Meganeura session on a GPU, an `npu`
//! session on the NPU, an `npu` session of the CPU.

use std::{
    collections::HashMap,
    panic::{AssertUnwindSafe, catch_unwind},
};

use meganeura::graph::Graph;

use crate::{
    Device, DeviceKind, Error, HostOperation, Precision,
    lower::{Binding, lower},
};

/// A stage on a device. Names and sizes are checked by the stage before a
/// call gets here, and no run is going during any call but `wait`. Errors
/// are reasons, which the stage puts its name to.
pub(crate) trait Engine: Send {
    fn set_parameter(&mut self, name: &str, data: &[f32]) -> Result<(), String>;
    fn set_input(&mut self, name: &str, data: &[f32]) -> Result<(), String>;
    fn set_input_u32(&mut self, name: &str, data: &[u32]) -> Result<(), String>;
    /// Zeroes the caches, given with their sizes.
    fn reset(&mut self, caches: &[(String, usize)]) -> Result<(), String>;
    /// Starts a run, and ends it where the device has no way to return
    /// before its end.
    fn submit(&mut self) -> Result<(), String>;
    /// Waits for the end of the run.
    fn wait(&mut self) -> Result<(), String>;
    fn read_output(&mut self, index: usize, out: &mut [f32]) -> Result<(), String>;
    /// The operations that a device other than the stage's own runs.
    fn host_operations(&self) -> Vec<HostOperation>;
}

/// What a panic said.
pub(crate) fn panic_message(panic: Box<dyn std::any::Any + Send>) -> String {
    if let Some(message) = panic.downcast_ref::<String>() {
        return message.clone();
    }
    match panic.downcast_ref::<&str>() {
        Some(message) => message.to_string(),
        None => "a panic without a message".to_string(),
    }
}

/// A Meganeura session on the context of a GPU.
pub(crate) struct GpuEngine {
    session: meganeura::Session,
}

impl GpuEngine {
    pub fn new(
        stage: &str,
        graph: &Graph,
        device: &Device,
        precision: Precision,
    ) -> Result<Self, Error> {
        let context = device.gpu_context()?;
        let half;
        let graph = match precision {
            Precision::F16 => {
                half = {
                    let mut graph = graph.deep_clone();
                    graph.store_weights_f16();
                    graph
                };
                &half
            }
            _ => graph,
        };
        let config = meganeura::SessionConfig {
            mode: meganeura::Mode::Inference,
            gpu: Some(context),
            ..Default::default()
        };
        // Meganeura panics where it has no kernel for an operation on this
        // GPU. That is the device refusing the stage, which callers are
        // told of as of any other refusal.
        let built = catch_unwind(AssertUnwindSafe(|| meganeura::build(graph, config)));
        match built {
            Ok((session, _)) => Ok(Self { session }),
            Err(panic) => Err(Error::Refused {
                stage: stage.to_string(),
                device: device.name().to_string(),
                reason: panic_message(panic),
            }),
        }
    }
}

impl Engine for GpuEngine {
    fn set_parameter(&mut self, name: &str, data: &[f32]) -> Result<(), String> {
        // A parameter that no output reads has no storage in the plan.
        if self.session.has_parameter(name) {
            self.session.set_parameter(name, data);
        }
        Ok(())
    }

    fn set_input(&mut self, name: &str, data: &[f32]) -> Result<(), String> {
        if self.session.has_input(name) {
            self.session.set_input(name, data);
        }
        Ok(())
    }

    fn set_input_u32(&mut self, name: &str, data: &[u32]) -> Result<(), String> {
        if self.session.has_input(name) {
            self.session.set_input_u32(name, data);
        }
        Ok(())
    }

    fn reset(&mut self, caches: &[(String, usize)]) -> Result<(), String> {
        for &(ref name, len) in caches {
            self.set_parameter(name, &vec![0.0; len])?;
        }
        Ok(())
    }

    fn submit(&mut self) -> Result<(), String> {
        self.session.step();
        Ok(())
    }

    fn wait(&mut self) -> Result<(), String> {
        // Meganeura logs a wait that the device fails, and returns: see
        // "What the libraries owe" in PLAN.md.
        self.session.wait();
        Ok(())
    }

    fn read_output(&mut self, index: usize, out: &mut [f32]) -> Result<(), String> {
        self.session.read_output_by_index(index, out);
        Ok(())
    }

    fn host_operations(&self) -> Vec<HostOperation> {
        Vec::new()
    }
}

/// An `npu` session: of the NPU, with the CPU for the operations the NPU
/// has no kernel for, or of the CPU alone.
pub(crate) struct NpuEngine {
    session: npu::Session,
    bindings: HashMap<String, Binding>,
}

impl NpuEngine {
    pub fn new(
        stage: &str,
        graph: &Graph,
        device: &Device,
        precision: Precision,
    ) -> Result<Self, Error> {
        let lowered = lower(graph, precision).map_err(|operations| Error::Unsupported {
            stage: stage.to_string(),
            device: device.name().to_string(),
            operations,
        })?;
        let desc = npu::SessionDesc {
            npu: device.kind() == DeviceKind::Npu,
            ..Default::default()
        };
        let session = (npu::Session::try_with_desc(lowered.graph, &desc)).map_err(|reason| {
            Error::Refused {
                stage: stage.to_string(),
                device: device.name().to_string(),
                reason,
            }
        })?;
        Ok(Self {
            session,
            bindings: lowered.bindings,
        })
    }
}

fn bytes_of<T: Copy>(values: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, size_of_val(values)) }
}

impl Engine for NpuEngine {
    fn set_parameter(&mut self, name: &str, data: &[f32]) -> Result<(), String> {
        let binding = self.bindings[name];
        self.session.try_set_bytes(name, &binding.store(data))
    }

    fn set_input(&mut self, name: &str, data: &[f32]) -> Result<(), String> {
        self.session.try_set_bytes(name, bytes_of(data))
    }

    fn set_input_u32(&mut self, name: &str, data: &[u32]) -> Result<(), String> {
        self.session.try_set_bytes(name, bytes_of(data))
    }

    fn reset(&mut self, _caches: &[(String, usize)]) -> Result<(), String> {
        // The caches are the states of the session, and its only ones.
        self.session.reset();
        Ok(())
    }

    fn submit(&mut self) -> Result<(), String> {
        // `npu` has no call that returns before the end of a run.
        self.session.try_run()
    }

    fn wait(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn read_output(&mut self, index: usize, out: &mut [f32]) -> Result<(), String> {
        let graph = self.session.graph();
        let dtype = graph.node(graph.outputs()[index]).ty.dtype;
        match dtype {
            npu::DType::F32 => out.copy_from_slice(self.session.output::<f32>(index)),
            npu::DType::BF16 => {
                let values = self.session.output::<npu::Bf16>(index);
                for (out, value) in out.iter_mut().zip(values) {
                    *out = value.to_f32();
                }
            }
            npu::DType::F16 => {
                let values = self.session.output::<npu::F16>(index);
                for (out, value) in out.iter_mut().zip(values) {
                    *out = value.to_f32();
                }
            }
            other => return Err(format!("output {index} is of {other:?}, not of floats")),
        }
        Ok(())
    }

    fn host_operations(&self) -> Vec<HostOperation> {
        if !self.session.has_npu() {
            return Vec::new();
        }
        let graph = self.session.graph();
        (self.session.cpu_operations().into_iter())
            .map(|(id, reason)| {
                let node = graph.node(id);
                HostOperation {
                    operation: format!("{:?} of {:?}", node.op, node.ty.shape),
                    reason,
                }
            })
            .collect()
    }
}
