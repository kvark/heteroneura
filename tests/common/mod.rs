//! What the tests of stages share: weights, the reference, and the
//! machine's devices one at a time.

#![allow(dead_code)]

use std::sync::{Mutex, MutexGuard};

use heteroneura::{Device, DeviceKind, Graph, Precision, Stage, StageOptions};
use meganeura::{
    graph::Op,
    reference::{Feeds, evaluate},
};

/// Tests take the devices in turns: an NPU has few contexts, and times
/// mean little on a machine that is busy.
pub fn machine() -> MutexGuard<'static, ()> {
    static MACHINE: Mutex<()> = Mutex::new(());
    MACHINE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Values for the parameters of `g`, already `bf16`, so that every
/// precision but `int8` stores them exactly.
pub fn weights(g: &Graph) -> Vec<(String, Vec<f32>)> {
    let mut seed = 1u32;
    let parameters = g.nodes().iter().filter_map(|node| match node.op {
        Op::Parameter { ref name } => Some((name.clone(), node.ty.num_elements())),
        _ => None,
    });
    (parameters.map(|(name, len)| {
        let data = (0..len).map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let value = (seed >> 8) as f32 / (1 << 24) as f32 - 0.5;
            f32::from_bits(value.to_bits() & 0xFFFF_0000)
        });
        (name, data.collect())
    }))
    .collect()
}

/// The largest difference of `got` from `want`, relative to the largest
/// value wanted.
pub fn error(got: &[f32], want: &[f64]) -> f64 {
    let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    (got.iter().zip(want))
        .map(|(&got, &want)| (f64::from(got) - want).abs() / scale)
        .fold(0f64, f64::max)
}

/// Whether a stage rounds more than `f32` does: the NPU computes in
/// `bf16`, and `int8` rounds the weights of [`weights`], which every other
/// precision stores exactly.
pub fn rounds(device: &Device, precision: Precision) -> bool {
    device.kind() == DeviceKind::Npu || precision == Precision::Int8
}

/// How far a stage may be from the reference, which computes in `f64`
/// from weights that are not rounded. Measured on the small models here,
/// on a Ryzen 7 7840HS: up to 1e-2 on the NPU and 2e-2 in `int8`, up to
/// 1e-4 on its GPU, and 1e-6 on the CPU.
pub fn tolerance(device: &Device, precision: Precision) -> f64 {
    match device.kind() {
        _ if rounds(device, precision) => 5e-2,
        DeviceKind::Gpu => 1e-3,
        _ => 1e-4,
    }
}

/// Every device of the machine with every precision it computes in.
pub fn placements() -> Vec<(Device, Precision)> {
    let devices = heteroneura::devices();
    (devices.iter())
        .flat_map(|device| {
            (device.precisions().iter()).map(move |&precision| (device.clone(), precision))
        })
        .collect()
}

pub fn stage(g: &Graph, device: &Device, precision: Precision) -> Stage {
    let options = StageOptions {
        precision: Some(precision),
        ..Default::default()
    };
    Stage::new("test", g, device, options).unwrap_or_else(|error| panic!("{error}"))
}

/// `g` on a device against the reference, with the parameters of
/// [`weights`] and inputs between -1 and 1: the error of each output.
pub fn compare(g: &Graph, device: &Device, precision: Precision) -> Vec<f64> {
    let mut stage = stage(g, device, precision);
    let mut feeds = Feeds::new();
    for (name, data) in weights(g) {
        stage.set_parameter(&name, &data).unwrap();
        feeds.set(&name, &data);
    }
    for node in g.nodes() {
        if let Op::Input { ref name } = node.op {
            let len = node.ty.num_elements();
            let data: Vec<f32> = (0..len)
                .map(|i| (i * 7919 % 2001) as f32 / 1000.0 - 1.0)
                .collect();
            stage.set_input(name, &data).unwrap();
            feeds.set(name, &data);
        }
    }
    stage.run().unwrap();
    let want = evaluate(g, &feeds).unwrap();
    (g.outputs().iter().enumerate())
        .map(|(index, &output)| error(&stage.output(index).unwrap(), &want[output as usize].data))
        .collect()
}
