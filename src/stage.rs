//! A graph compiled for one device.

use std::{
    collections::HashMap,
    fmt,
    panic::{AssertUnwindSafe, catch_unwind},
};

use meganeura::graph::{DType, Graph, Op};

use crate::{
    Device, DeviceKind, Error, Precision,
    engine::{Engine, GpuEngine, NpuEngine, panic_message},
    placement::Placed,
};

/// An operation of a stage of the NPU that the CPU runs, because the NPU
/// has no kernel for it.
#[derive(Clone, Debug, PartialEq)]
pub struct HostOperation {
    /// The operation and the shape of its value, in the words of `npu`.
    pub operation: String,
    /// Why the NPU does not take it.
    pub reason: String,
}

impl fmt::Display for HostOperation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.operation, self.reason)
    }
}

/// How a stage is compiled.
#[derive(Clone, Copy, Debug, Default)]
pub struct StageOptions {
    /// How its weights are stored: by default, the first of
    /// [`Device::precisions`].
    pub precision: Option<Precision>,
    /// Whether it is an error for the NPU to leave any of its operations to
    /// the CPU. They are listed by [`Stage::host_operations`] otherwise.
    pub strict: bool,
}

/// A value of a stage that calls name: its elements, and whether they are
/// integers.
#[derive(Clone, Debug)]
struct Slot {
    shape: Vec<usize>,
    integer: bool,
}

impl Slot {
    fn len(&self) -> usize {
        self.shape.iter().product()
    }
}

/// A graph compiled for one device, with storage for its values there. The
/// device is the one it was made with, for as long as it lives.
pub struct Stage {
    name: String,
    device: Device,
    precision: Precision,
    strict: bool,
    engine: Box<dyn Engine>,
    parameters: HashMap<String, Slot>,
    /// The parameters that are caches, written in place by the graph.
    caches: Vec<String>,
    inputs: HashMap<String, Slot>,
    outputs: Vec<Vec<usize>>,
    host_operations: Vec<HostOperation>,
    submitted: bool,
}

impl Stage {
    /// Compiles `graph` for `device`. An error tells what the device lacks:
    /// the precision, an operation, or the room; the caller is the one to
    /// name another device.
    pub fn new(
        name: &str,
        graph: &Graph,
        device: &Device,
        options: StageOptions,
    ) -> Result<Self, Error> {
        let precision = options.precision.unwrap_or(device.precisions()[0]);
        if !device.precisions().contains(&precision) {
            return Err(Error::Precision {
                stage: name.to_string(),
                device: device.name().to_string(),
                precision,
                supported: device.precisions(),
            });
        }

        let mut parameters = HashMap::new();
        let mut inputs = HashMap::new();
        let mut caches = Vec::new();
        for node in graph.nodes() {
            let slot = Slot {
                shape: node.ty.shape.clone(),
                integer: node.ty.dtype == DType::U32,
            };
            match node.op {
                Op::Parameter { ref name } => {
                    parameters.insert(name.clone(), slot);
                }
                Op::Input { ref name } => {
                    inputs.insert(name.clone(), slot);
                }
                Op::CacheWrite | Op::CacheWritePrefix => {
                    if let Op::Parameter { ref name } = graph.node(node.inputs[1]).op
                        && !caches.contains(name)
                    {
                        caches.push(name.clone());
                    }
                }
                _ => {}
            }
        }
        let outputs = (graph.outputs().iter())
            .map(|&id| graph.node(id).ty.shape.clone())
            .collect();

        let engine: Box<dyn Engine> = match device.kind() {
            DeviceKind::Gpu => Box::new(GpuEngine::new(name, graph, device, precision)?),
            DeviceKind::Npu | DeviceKind::Cpu => {
                Box::new(NpuEngine::new(name, graph, device, precision)?)
            }
        };
        let host_operations = engine.host_operations();
        if options.strict && !host_operations.is_empty() {
            return Err(Error::HostOperations {
                stage: name.to_string(),
                device: device.name().to_string(),
                operations: host_operations,
            });
        }
        Ok(Self {
            name: name.to_string(),
            device: device.clone(),
            precision,
            strict: options.strict,
            engine,
            parameters,
            caches,
            inputs,
            outputs,
            host_operations,
            submitted: false,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// The operations of a stage of the NPU that the CPU runs, each with
    /// why. Empty on other devices.
    pub fn host_operations(&self) -> &[HostOperation] {
        &self.host_operations
    }

    /// The parameters of the graph with their shapes, caches included.
    pub fn parameters(&self) -> impl Iterator<Item = (&str, &[usize])> {
        (self.parameters.iter()).map(|(name, slot)| (name.as_str(), &slot.shape[..]))
    }

    /// The parameters that the graph writes in place, as caches of keys and
    /// values: they start as zeros, and [`Self::reset`] zeroes them again.
    pub fn caches(&self) -> &[String] {
        &self.caches
    }

    /// The inputs of the graph with their shapes.
    pub fn inputs(&self) -> impl Iterator<Item = (&str, &[usize])> {
        (self.inputs.iter()).map(|(name, slot)| (name.as_str(), &slot.shape[..]))
    }

    /// The shape of each output of the graph.
    pub fn outputs(&self) -> &[Vec<usize>] {
        &self.outputs
    }

    fn binding(&self, reason: String) -> Error {
        Error::Binding {
            stage: self.name.clone(),
            reason,
        }
    }

    fn run_error(&self, reason: String) -> Error {
        Error::Run {
            stage: self.name.clone(),
            device: self.device.name().to_string(),
            reason,
        }
    }

    /// The slot of a name among `slots`, if `len` values of the kind fit it.
    fn check(
        &self,
        slots: &HashMap<String, Slot>,
        what: &str,
        name: &str,
        len: usize,
        integer: bool,
    ) -> Result<(), Error> {
        let Some(slot) = slots.get(name) else {
            return Err(self.binding(format!("no {what} '{name}'")));
        };
        if slot.integer != integer {
            let kind = |integer| if integer { "u32" } else { "f32" };
            return Err(self.binding(format!(
                "{what} '{name}' is of {}, not {}",
                kind(slot.integer),
                kind(integer)
            )));
        }
        if slot.len() != len {
            return Err(self.binding(format!(
                "{what} '{name}' is {:?}, of {} values, not {len}",
                slot.shape,
                slot.len()
            )));
        }
        Ok(())
    }

    /// Stores a parameter from values laid out as the graph shapes it. The
    /// stage rounds them to its precision.
    pub fn set_parameter(&mut self, name: &str, data: &[f32]) -> Result<(), Error> {
        self.check(&self.parameters, "parameter", name, data.len(), false)?;
        self.wait()?;
        (self.engine.set_parameter(name, data)).map_err(|reason| self.binding(reason))
    }

    pub fn set_input(&mut self, name: &str, data: &[f32]) -> Result<(), Error> {
        self.check(&self.inputs, "input", name, data.len(), false)?;
        self.wait()?;
        (self.engine.set_input(name, data)).map_err(|reason| self.binding(reason))
    }

    pub fn set_input_u32(&mut self, name: &str, data: &[u32]) -> Result<(), Error> {
        self.check(&self.inputs, "input", name, data.len(), true)?;
        self.wait()?;
        (self.engine.set_input_u32(name, data)).map_err(|reason| self.binding(reason))
    }

    /// Zeroes the caches.
    pub fn reset(&mut self) -> Result<(), Error> {
        self.wait()?;
        let caches: Vec<(String, usize)> = (self.caches.iter())
            .map(|name| (name.clone(), self.parameters[name].len()))
            .collect();
        (self.engine.reset(&caches)).map_err(|reason| self.binding(reason))
    }

    /// Starts a run on the device, and returns where the device lets work
    /// go on while it runs: a GPU does, the NPU and the CPU end the run
    /// here. [`Self::wait`] ends it either way.
    pub fn submit(&mut self) -> Result<(), Error> {
        self.wait()?;
        // The libraries panic where an input is not one they can run, as
        // an id past the rows of a table: that is a run that failed.
        let engine = &mut self.engine;
        catch_unwind(AssertUnwindSafe(|| engine.submit()))
            .unwrap_or_else(|panic| Err(format!("it panicked: {}", panic_message(panic))))
            .map_err(|reason| self.run_error(reason))?;
        self.submitted = true;
        Ok(())
    }

    /// Waits for the run that [`Self::submit`] started, if one is going.
    pub fn wait(&mut self) -> Result<(), Error> {
        if std::mem::take(&mut self.submitted) {
            let engine = &mut self.engine;
            catch_unwind(AssertUnwindSafe(|| engine.wait()))
                .unwrap_or_else(|panic| Err(format!("it panicked: {}", panic_message(panic))))
                .map_err(|reason| self.run_error(reason))?;
        }
        Ok(())
    }

    /// A run from start to end.
    pub fn run(&mut self) -> Result<(), Error> {
        self.submit()?;
        self.wait()
    }

    /// Reads output `index` of the last run into `out`, waiting for it.
    pub fn read_output(&mut self, index: usize, out: &mut [f32]) -> Result<(), Error> {
        let Some(shape) = self.outputs.get(index) else {
            let count = self.outputs.len();
            return Err(self.binding(format!("no output {index} of {count}")));
        };
        let len: usize = shape.iter().product();
        if len != out.len() {
            return Err(self.binding(format!(
                "output {index} is {shape:?}, of {len} values, not {}",
                out.len()
            )));
        }
        self.wait()?;
        (self.engine.read_output(index, out)).map_err(|reason| self.run_error(reason))
    }

    /// Output `index` of the last run.
    pub fn output(&mut self, index: usize) -> Result<Vec<f32>, Error> {
        let len = self.outputs.get(index).map_or(0, |s| s.iter().product());
        let mut out = vec![0.0; len];
        self.read_output(index, &mut out)?;
        Ok(out)
    }
}

/// The line of a printed plan: the stage, its device and its precision,
/// and under it what an NPU leaves to the CPU.
impl fmt::Display for Stage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let options = StageOptions {
            precision: Some(self.precision),
            strict: self.strict,
        };
        write!(f, "{}", Placed::new(&self.name, &self.device, options))?;
        if !self.host_operations.is_empty() {
            write!(f, ", {} operations on the CPU:", self.host_operations.len())?;
            for operation in &self.host_operations {
                write!(f, "\n  {operation}")?;
            }
        }
        Ok(())
    }
}
