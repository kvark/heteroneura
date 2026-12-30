//! No silent switch: what a device lacks is an error that names the stage
//! and the reason, and nothing runs elsewhere instead.

mod common;

use common::machine;
use heteroneura::{DeviceKind, Error, Graph, Precision, Stage, StageOptions};

/// `y = x * w`, of 4 rows of 64.
fn product() -> Graph {
    let mut g = Graph::new();
    let x = g.input("x", &[4, 64]);
    let w = g.parameter("w", &[64, 64]);
    let y = g.matmul(x, w);
    g.set_outputs(vec![y]);
    g
}

#[test]
fn missing_devices_are_errors() {
    let devices = heteroneura::devices();
    let count = devices.gpus().len();
    let Err(Error::NoDevice { device, reason }) = devices.gpu(count) else {
        panic!("a GPU past the last");
    };
    assert_eq!(device, format!("gpu{count}"));
    assert!(reason.contains("the machine has"), "{reason}");

    let Err(Error::NoDevice { device, .. }) = devices.get("tpu") else {
        panic!("a device of no kind");
    };
    assert_eq!(device, "tpu");

    // The names plans are written with read back.
    for device in devices.iter() {
        assert_eq!(devices.get(device.name()).unwrap(), *device);
    }
    assert_eq!(devices.cpu().kind(), DeviceKind::Cpu);
    // Where there is no NPU, asking for it says why.
    if let Err(error) = devices.npu() {
        assert!(matches!(error, Error::NoDevice { ref device, .. } if device == "npu"));
        assert!(devices.get("npu").is_err());
    }
}

/// A device does not take a precision it has none of, and no other
/// precision is taken for it.
#[test]
fn precisions_are_not_replaced() {
    let devices = heteroneura::devices();
    let g = product();
    for device in devices.iter() {
        for precision in Precision::ALL {
            if device.precisions().contains(&precision) {
                continue;
            }
            let options = StageOptions {
                precision: Some(precision),
                ..Default::default()
            };
            let Err(error) = Stage::new("product", &g, device, options) else {
                panic!("{device} took {precision}");
            };
            let message = error.to_string();
            assert!(matches!(error, Error::Precision { .. }), "{message}");
            assert!(message.contains("'product'"), "{message}");
            assert!(message.contains(device.name()), "{message}");
        }
    }
}

/// An operation `npu` has none for is an error on its devices, with the
/// stage and the operation, while a GPU takes the graph.
#[test]
fn unsupported_operations_are_errors() {
    let _machine = machine();
    let mut g = Graph::new();
    let x = g.input("x", &[4, 64]);
    let top = g.top_k(x, 2);
    g.set_outputs(vec![top]);
    let devices = heteroneura::devices();
    for device in devices.iter() {
        let stage = Stage::new("top", &g, device, StageOptions::default());
        match device.kind() {
            DeviceKind::Gpu => {
                stage.unwrap_or_else(|error| panic!("{error}"));
            }
            DeviceKind::Npu | DeviceKind::Cpu => {
                let Err(Error::Unsupported {
                    stage,
                    device: on,
                    operations,
                }) = stage
                else {
                    panic!("{device} took TopK");
                };
                assert_eq!((stage.as_str(), on.as_str()), ("top", device.name()));
                assert!(operations[0].starts_with("TopK"), "{operations:?}");
            }
        }
    }
}

/// A strict stage of the NPU with an operation that the CPU would run is
/// an error that lists it, and the same stage is made when not strict.
#[test]
fn strict_stages_leave_nothing_to_the_cpu() {
    let _machine = machine();
    let Ok(npu) = heteroneura::devices().npu() else {
        return;
    };
    // The NPU has no kernel for a lookup.
    let mut g = Graph::new();
    let ids = g.input_u32("ids", &[1]);
    let table = g.parameter("table", &[32, 64]);
    let rows = g.embedding(ids, table);
    let w = g.parameter("w", &[64, 64]);
    let y = g.matmul(rows, w);
    g.set_outputs(vec![y]);

    let stage = Stage::new("lookup", &g, &npu, StageOptions::default()).unwrap();
    let left = stage.host_operations().to_vec();
    assert!(!left.is_empty(), "{stage}");
    assert!(stage.to_string().contains("on the CPU"), "{stage}");
    drop(stage);

    let strict = StageOptions {
        strict: true,
        ..Default::default()
    };
    let Err(Error::HostOperations { operations, .. }) = Stage::new("lookup", &g, &npu, strict)
    else {
        panic!("a strict stage with a lookup");
    };
    assert_eq!(operations, left);

    // All of a product is the NPU's, strict or not.
    let stage = Stage::new("product", &product(), &npu, strict).unwrap();
    assert!(stage.host_operations().is_empty());
}

/// Names, kinds and sizes are checked on every device, before the device
/// sees them.
#[test]
fn bindings_are_checked() {
    let _machine = machine();
    let g = product();
    for device in heteroneura::devices().iter() {
        let mut stage = Stage::new("product", &g, device, StageOptions::default()).unwrap();
        let binding = |result: Result<(), Error>| match result {
            Err(Error::Binding { stage, reason }) => {
                assert_eq!(stage, "product");
                reason
            }
            other => panic!("{other:?}"),
        };
        assert!(binding(stage.set_parameter("v", &[0.0; 64 * 64])).contains("no parameter 'v'"));
        assert!(binding(stage.set_parameter("w", &[0.0; 64])).contains("not 64"));
        assert!(binding(stage.set_input("w", &[0.0; 64 * 64])).contains("no input 'w'"));
        assert!(binding(stage.set_input_u32("x", &[0; 4 * 64])).contains("is of f32"));
        assert!(binding(stage.read_output(1, &mut [0.0; 4 * 64])).contains("no output 1"));
        assert!(binding(stage.read_output(0, &mut [0.0; 4])).contains("not 4"));

        // The stage is as good as before.
        let mut w = vec![0.0; 64 * 64];
        for i in 0..64 {
            w[i * 64 + i] = 2.0;
        }
        stage.set_parameter("w", &w).unwrap();
        let x: Vec<f32> = (0..4 * 64).map(|i| i as f32 / 64.0).collect();
        stage.set_input("x", &x).unwrap();
        stage.run().unwrap();
        let y = stage.output(0).unwrap();
        for (y, x) in y.iter().zip(&x) {
            assert!(
                (y - 2.0 * x).abs() <= 0.02 * x.abs(),
                "{device}: {y} of {x}"
            );
        }
    }
}
