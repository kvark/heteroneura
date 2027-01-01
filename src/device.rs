//! The devices of the machine: its GPUs, its NPU and its CPU.

use std::{
    collections::HashMap,
    fmt,
    str::FromStr,
    sync::{Arc, Condvar, Mutex, OnceLock},
};

use crate::Error;

/// How a stage stores its weights, which is what its device computes from.
/// Results depend on it, so it belongs to the plan: nothing chooses it at
/// run time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Precision {
    F32,
    /// Matrices of products and of lookups in IEEE half floats.
    F16,
    /// Matrices and the weights of norms in `bfloat16`.
    Bf16,
    /// Matrices in 8-bit integers with a scale per row, the weights of
    /// norms in `bfloat16`.
    Int8,
}

impl Precision {
    pub const ALL: [Self; 4] = [Self::F32, Self::F16, Self::Bf16, Self::Int8];

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::Int8 => "int8",
        }
    }
}

impl fmt::Display for Precision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for Precision {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, String> {
        (Self::ALL.into_iter())
            .find(|precision| precision.name() == name)
            .ok_or_else(|| format!("no precision '{name}': f32, f16, bf16 or int8"))
    }
}

/// What a device is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeviceKind {
    /// A GPU, through a Meganeura session on a context of its own.
    Gpu,
    /// The NPU, through an `npu` session.
    Npu,
    /// The CPU, through an `npu` session of the CPU.
    Cpu,
}

enum Target {
    Gpu {
        /// The id Blade creates a context by.
        id: u32,
        /// The name the GPU was listed with, which the context that opens
        /// is to have.
        listed: String,
        /// The context of the GPU, made by the first stage on it and shared
        /// by the others.
        context: Mutex<Option<Arc<blade_graphics::Context>>>,
    },
    Npu,
    Cpu,
}

struct Inner {
    name: String,
    description: String,
    target: Target,
    /// The stages that pipelines run on the device, one at a time: the
    /// same turns for the device however many times it is listed.
    turns: Arc<Turns>,
}

/// Whose turn it is on a device: stages take it in the order they ask, so
/// that two stages that run again and again on one device alternate. A
/// mutex would let the one that just ran run again.
#[derive(Default)]
struct Turns {
    /// The next turn to give out, and the one that has the device.
    state: Mutex<(u64, u64)>,
    passed: Condvar,
}

/// A turn on a device, which ends when this is dropped.
pub(crate) struct Turn<'a>(&'a Turns);

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        let mut state = (self.0.state.lock()).unwrap_or_else(|poisoned| poisoned.into_inner());
        state.1 += 1;
        self.0.passed.notify_all();
    }
}

/// A device of the machine. Cheap to clone; clones are the same device.
#[derive(Clone)]
pub struct Device {
    inner: Arc<Inner>,
}

impl Device {
    fn new(name: String, description: String, target: Target) -> Self {
        // A device is one, whichever call of `devices` listed it.
        static TURNS: OnceLock<Mutex<HashMap<String, Arc<Turns>>>> = OnceLock::new();
        let key = match target {
            Target::Gpu { id, ref listed, .. } => format!("gpu {id} {listed}"),
            Target::Npu => "npu".to_string(),
            Target::Cpu => "cpu".to_string(),
        };
        let mut turns = (TURNS.get_or_init(Default::default).lock())
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let turns = turns.entry(key).or_default().clone();
        Self {
            inner: Arc::new(Inner {
                name,
                description,
                target,
                turns,
            }),
        }
    }

    /// The name plans are written with: `gpu0`, `gpu1`, `npu` or `cpu`.
    pub fn name(&self) -> &str {
        &self.inner.name
    }

    /// What the device is, in its driver's words.
    pub fn description(&self) -> &str {
        &self.inner.description
    }

    pub fn kind(&self) -> DeviceKind {
        match self.inner.target {
            Target::Gpu { .. } => DeviceKind::Gpu,
            Target::Npu => DeviceKind::Npu,
            Target::Cpu => DeviceKind::Cpu,
        }
    }

    /// The precisions the device computes in. A stage that names none takes
    /// the first.
    pub fn precisions(&self) -> &'static [Precision] {
        match self.kind() {
            DeviceKind::Gpu => &[Precision::F32, Precision::F16],
            DeviceKind::Npu => &[Precision::Bf16, Precision::Int8],
            // `npu` reads `f16` matrices on the CPU a value at a time, at a
            // fifth of the speed of `f32`: `bf16` is as small, and fast.
            DeviceKind::Cpu => &[Precision::F32, Precision::Bf16, Precision::Int8],
        }
    }

    /// Waits for the device to be free of the stages that pipelines run on
    /// it, behind those that asked before: it is taken until the turn is
    /// dropped.
    pub(crate) fn occupy(&self) -> Turn<'_> {
        let turns = &self.inner.turns;
        let mut state = (turns.state.lock()).unwrap_or_else(|poisoned| poisoned.into_inner());
        let turn = state.0;
        state.0 += 1;
        while state.1 != turn {
            state = (turns.passed.wait(state)).unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        Turn(turns)
    }

    /// The context of a GPU, which all of its stages share: made on the
    /// first call, and an error for a device that is not a GPU or does not
    /// open.
    pub fn gpu_context(&self) -> Result<Arc<blade_graphics::Context>, Error> {
        let Target::Gpu {
            id,
            ref listed,
            ref context,
        } = self.inner.target
        else {
            return Err(Error::NoDevice {
                device: self.inner.name.clone(),
                reason: "it is not a GPU, and has no context".to_string(),
            });
        };
        let mut context = context.lock().unwrap();
        if let Some(ref context) = *context {
            return Ok(context.clone());
        }
        let options = meganeura::GpuOptions {
            device_id: Some(id),
            ..Default::default()
        };
        let created =
            meganeura::init_gpu_context_with(options).map_err(|error| Error::NoDevice {
                device: self.inner.name.clone(),
                reason: format!("{} does not open: {error:?}", self.inner.description),
            })?;
        // Blade opens by an id, and where it has no way to it opens the
        // default GPU: a context of another GPU is not this device.
        let opened = &created.device_information().device_name;
        if opened != listed {
            return Err(Error::NoDevice {
                device: self.inner.name.clone(),
                reason: format!("asked to open '{listed}', Blade opened '{opened}'"),
            });
        }
        let created = Arc::new(created);
        *context = Some(created.clone());
        Ok(created)
    }
}

impl PartialEq for Device {
    fn eq(&self, other: &Self) -> bool {
        self.inner.name == other.inner.name
    }
}

impl Eq for Device {}

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({})", self.inner.name, self.inner.description)
    }
}

/// The name of the device: what a printed plan says, and what
/// [`Devices::get`] reads back.
impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.inner.name)
    }
}

/// The devices of the machine, as [`devices`] found them.
pub struct Devices {
    gpus: Vec<Device>,
    /// GPUs that are there and cannot be used, each with why.
    rejected: Vec<(String, String)>,
    npu: Result<Device, String>,
    cpu: Device,
}

/// Looks for the devices of the machine: its GPUs in the order Vulkan or
/// Metal lists them, software ones last, its NPU, and its CPU. Nothing is
/// opened yet: a GPU opens with its first stage, the NPU with each of its
/// stages.
pub fn devices() -> Devices {
    let mut found = Vec::<(bool, u32, String, String)>::new();
    let mut rejected = Vec::new();
    match blade_graphics::Context::enumerate() {
        Ok(reports) => {
            for report in reports {
                let information = report.information;
                let mut description = information.device_name.clone();
                if !information.driver_name.is_empty() {
                    description = format!("{description}, {}", information.driver_name);
                }
                if information.is_software_emulated {
                    description.push_str(", software");
                }
                match report.status {
                    // Blade opens a GPU by this id, which two boards of one
                    // model share: it has no way to the second of them.
                    blade_graphics::DeviceReportStatus::Available { .. }
                        if found.iter().any(|&(_, id, ..)| id == report.device_id) =>
                    {
                        let reason = format!(
                            "its id {:#x} is that of a GPU listed before it, and Blade \
                             opens a GPU by its id",
                            report.device_id
                        );
                        rejected.push((description, reason))
                    }
                    blade_graphics::DeviceReportStatus::Available { .. } => found.push((
                        information.is_software_emulated,
                        report.device_id,
                        description,
                        information.device_name,
                    )),
                    blade_graphics::DeviceReportStatus::Rejected(reason) => {
                        rejected.push((description, reason))
                    }
                }
            }
        }
        Err(error) => rejected.push(("any GPU".to_string(), format!("{error:?}"))),
    }
    // Stable: GPUs keep the order of the system among their kind.
    found.sort_by_key(|&(software, ..)| software);
    let gpus = (found.into_iter().enumerate())
        .map(|(index, (_, id, description, listed))| {
            let target = Target::Gpu {
                id,
                listed,
                context: Mutex::new(None),
            };
            Device::new(format!("gpu{index}"), description, target)
        })
        .collect();

    let npu = match npu::device() {
        Ok(device) => {
            let description = format!("{}, {}", device.name, device.driver);
            Ok(Device::new("npu".to_string(), description, Target::Npu))
        }
        Err(error) => Err(error.to_string()),
    };

    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let description = match cpu_model() {
        Some(model) => format!("{model}, {threads} threads"),
        None => format!("{threads} threads"),
    };
    let cpu = Device::new("cpu".to_string(), description, Target::Cpu);
    Devices {
        gpus,
        rejected,
        npu,
        cpu,
    }
}

/// The model of the CPU, where the system tells.
fn cpu_model() -> Option<String> {
    let info = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    let line = info.lines().find(|line| line.starts_with("model name"))?;
    Some(line.split_once(':')?.1.trim().to_string())
}

impl Devices {
    /// The GPUs that can be used.
    pub fn gpus(&self) -> &[Device] {
        &self.gpus
    }

    /// GPU `index`, or an error that tells what GPUs there are.
    pub fn gpu(&self, index: usize) -> Result<Device, Error> {
        if let Some(gpu) = self.gpus.get(index) {
            return Ok(gpu.clone());
        }
        let mut reason = match self.gpus.len() {
            0 => "the machine has no GPU that can be used".to_string(),
            1 => "the machine has one GPU, gpu0".to_string(),
            count => format!("the machine has {count} GPUs, gpu0 to gpu{}", count - 1),
        };
        for (description, why) in &self.rejected {
            reason.push_str(&format!("; {description} is rejected: {why}"));
        }
        Err(Error::NoDevice {
            device: format!("gpu{index}"),
            reason,
        })
    }

    /// The NPU, or why the machine has none that can be used.
    pub fn npu(&self) -> Result<Device, Error> {
        self.npu.clone().map_err(|reason| Error::NoDevice {
            device: "npu".to_string(),
            reason,
        })
    }

    pub fn cpu(&self) -> Device {
        self.cpu.clone()
    }

    /// The device of a name, as [`Device::name`] gives it and as plans are
    /// written: `gpu0`, `npu`, `cpu`.
    pub fn get(&self, name: &str) -> Result<Device, Error> {
        match name {
            "npu" => self.npu(),
            "cpu" => Ok(self.cpu()),
            _ => match name.strip_prefix("gpu").map(str::parse) {
                Some(Ok(index)) => self.gpu(index),
                _ => Err(Error::NoDevice {
                    device: name.to_string(),
                    reason: "devices are named gpu0, gpu1 and so on, npu, and cpu".to_string(),
                }),
            },
        }
    }

    /// Every device that can be used: the GPUs, the NPU, the CPU.
    pub fn iter(&self) -> impl Iterator<Item = &Device> {
        (self.gpus.iter())
            .chain(self.npu.as_ref().ok())
            .chain(std::iter::once(&self.cpu))
    }
}

/// A line for each device with its precisions, and one for each device
/// that is missing with why.
impl fmt::Display for Devices {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for device in self.iter() {
            let precisions: Vec<&str> = device.precisions().iter().map(|p| p.name()).collect();
            writeln!(
                f,
                "{:<5} {} [{}]",
                device.name(),
                device.description(),
                precisions.join(", ")
            )?;
        }
        if self.gpus.is_empty() && self.rejected.is_empty() {
            writeln!(f, "no GPU")?;
        }
        for (description, why) in &self.rejected {
            writeln!(f, "no GPU of {description}: {why}")?;
        }
        if let Err(ref why) = self.npu {
            writeln!(f, "no NPU: {why}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A device listed twice is one device: its stages take turns on it
    /// whichever listing they were made from.
    #[test]
    fn a_device_listed_twice_has_one_queue() {
        let (first, second) = (devices(), devices());
        for (a, b) in first.iter().zip(second.iter()) {
            assert_eq!(a, b);
            assert!(Arc::ptr_eq(&a.inner.turns, &b.inner.turns), "{a}");
        }
        let (cpu, gpus) = (first.cpu(), first.gpus());
        assert!(
            gpus.iter()
                .all(|gpu| !Arc::ptr_eq(&gpu.inner.turns, &cpu.inner.turns))
        );
    }
}
