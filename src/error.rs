//! What can go wrong, each with the stage and the device it went wrong on.

use std::fmt;

use crate::{HostOperation, Precision};

/// Why a stage is not on its device, or did not run there. Nothing moves to
/// another device because of one: the caller decides what happens next.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// The machine has no such device, or it does not open.
    NoDevice { device: String, reason: String },
    /// The device does not compute in this precision.
    Precision {
        stage: String,
        device: String,
        precision: Precision,
        supported: &'static [Precision],
    },
    /// The device has no operation for parts of the stage.
    Unsupported {
        stage: String,
        device: String,
        operations: Vec<String>,
    },
    /// The device has the operations, and does not take the stage.
    Refused {
        stage: String,
        device: String,
        reason: String,
    },
    /// A strict stage of the NPU has operations that the CPU would run.
    HostOperations {
        stage: String,
        device: String,
        operations: Vec<HostOperation>,
    },
    /// No parameter, input or output of the stage is what the call names,
    /// or it is of another size.
    Binding { stage: String, reason: String },
    /// The plan does not hold together: a connection between what is not
    /// there or of different sizes, or stages that feed each other.
    Plan { reason: String },
    /// The device failed a run of the stage, or the stage panicked in it.
    /// Its outputs and caches are of no use until the caches are set again
    /// and a run succeeds.
    Run {
        stage: String,
        device: String,
        reason: String,
    },
    /// A stage of a pipeline was run with nothing to read from a
    /// connection: the stage it reads from has not run, or failed since.
    Unfed { link: String, reason: String },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::NoDevice {
                ref device,
                ref reason,
            } => write!(f, "no device {device}: {reason}"),
            Self::Precision {
                ref stage,
                ref device,
                precision,
                supported,
            } => {
                write!(
                    f,
                    "stage '{stage}': {device} does not compute in {precision}, only in "
                )?;
                for (index, precision) in supported.iter().enumerate() {
                    let separator = if index == 0 { "" } else { ", " };
                    write!(f, "{separator}{precision}")?;
                }
                Ok(())
            }
            Self::Unsupported {
                ref stage,
                ref device,
                ref operations,
            } => write!(
                f,
                "stage '{stage}': {device} has no operation for {}",
                operations.join(", ")
            ),
            Self::Refused {
                ref stage,
                ref device,
                ref reason,
            } => write!(f, "stage '{stage}': {device} refused it: {reason}"),
            Self::HostOperations {
                ref stage,
                ref device,
                ref operations,
            } => {
                write!(
                    f,
                    "stage '{stage}' is strict, and {device} leaves {} operations to the CPU:",
                    operations.len()
                )?;
                for operation in operations {
                    write!(f, "\n  {operation}")?;
                }
                Ok(())
            }
            Self::Binding {
                ref stage,
                ref reason,
            } => write!(f, "stage '{stage}': {reason}"),
            Self::Plan { ref reason } => write!(f, "the plan does not hold: {reason}"),
            Self::Run {
                ref stage,
                ref device,
                ref reason,
            } => write!(f, "stage '{stage}': {device} failed the run: {reason}"),
            Self::Unfed {
                ref link,
                ref reason,
            } => write!(f, "nothing to read from {link}: {reason}"),
        }
    }
}

impl std::error::Error for Error {}
