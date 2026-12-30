//! Inference across the devices of one machine: its GPUs, each through a
//! [Meganeura](https://github.com/kvark/meganeura) session, its NPU through
//! [npu](https://github.com/kvark/npu), and its CPU.
//!
//! A model is a Meganeura [`Graph`]. A [`Stage`] is a graph compiled for one
//! device, which the caller names: [`devices`] lists what the machine has.
//! A [`Plan`] is stages with the connections between them, and the
//! [`Pipeline`] built from it runs them, at once where they read nothing of
//! each other. [`Plan::measure`] times a plan on the devices its stages
//! are offered, and the [`Placement`] it finds is text to save:
//! [`Plan::place`] puts a plan where a saved one says. [`Replicas`] are
//! one graph on several devices, with inputs dealt between them.
//!
//! ```no_run
//! use heteroneura::{Stage, StageOptions};
//!
//! # fn main() -> Result<(), heteroneura::Error> {
//! # let graph = heteroneura::Graph::new();
//! let devices = heteroneura::devices();
//! print!("{devices}");
//! // An error if the machine has no NPU: nothing runs elsewhere instead.
//! let npu = devices.npu()?;
//! let mut stage = Stage::new("encoder", &graph, &npu, StageOptions::default())?;
//! println!("{stage}");
//! stage.set_input("mel", &[0.0; 80 * 3000])?;
//! stage.run()?;
//! let encoded = stage.output(0)?;
//! # Ok(())
//! # }
//! ```
//!
//! The rules, from `PLAN.md`:
//!
//! - **A stage names its device**, and stays there.
//! - **No silent switch.** A device that is missing, or that refuses a
//!   stage, is an [`Error`] that names the stage and the reason.
//! - **Precision belongs to the stage.** The NPU computes in `bf16` or
//!   `int8`, a GPU in `f32` or `f16`, so results depend on the device. Two
//!   runs of one stage give the same result.

mod device;
mod engine;
mod error;
mod lower;
mod placement;
mod plan;
mod replicas;
mod stage;

pub use device::{Device, DeviceKind, Devices, Precision, devices};
pub use error::Error;
pub use meganeura::Graph;
pub use placement::{Measured, Placed, Placement, Trial};
pub use plan::{Input, Output, Pipeline, Plan, StageId};
pub use replicas::{Deal, Dealt, Replicas};
pub use stage::{HostOperation, Stage, StageOptions};

/// Whether `graph` lowers to the operations of `npu`, which its NPU and
/// its CPU both run: the error lists the operations that do not. Needs no
/// device, and says nothing of what an NPU would leave to the CPU.
pub fn lowers(graph: &Graph) -> Result<(), Vec<String>> {
    lower::lower(graph, Precision::Bf16).map(|_| ())
}
