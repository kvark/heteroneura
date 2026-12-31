//! Plans of stages on the devices of the machine: what passes between
//! stages, which of them run, and what a plan that does not hold says.

mod common;

use common::{error, machine, rounds, tolerance, weights};
use heteroneura::{Device, Error, Graph, Plan, StageId};
use meganeura::reference::{Feeds, evaluate};

const ROWS: usize = 4;
const WIDTH: usize = 64;

/// The first half of a model: `h = relu(x * w1)`.
fn first() -> Graph {
    let mut g = Graph::new();
    let x = g.input("x", &[ROWS, WIDTH]);
    let w1 = g.parameter("w1", &[WIDTH, WIDTH]);
    let h = g.matmul(x, w1);
    let h = g.relu(h);
    g.set_outputs(vec![h]);
    g
}

/// The second half: `y = h * w2 + bias`.
fn second() -> Graph {
    let mut g = Graph::new();
    let h = g.input("h", &[ROWS, WIDTH]);
    let bias = g.input("bias", &[ROWS, WIDTH]);
    let w2 = g.parameter("w2", &[WIDTH, WIDTH]);
    let y = g.matmul(h, w2);
    let y = g.add(y, bias);
    g.set_outputs(vec![y]);
    g
}

/// Both halves as one graph, for the reference.
fn whole() -> Graph {
    let mut g = Graph::new();
    let x = g.input("x", &[ROWS, WIDTH]);
    let bias = g.input("bias", &[ROWS, WIDTH]);
    let w1 = g.parameter("w1", &[WIDTH, WIDTH]);
    let w2 = g.parameter("w2", &[WIDTH, WIDTH]);
    let h = g.matmul(x, w1);
    let h = g.relu(h);
    let y = g.matmul(h, w2);
    let y = g.add(y, bias);
    g.set_outputs(vec![y]);
    g
}

fn input(seed: usize) -> Vec<f32> {
    (0..ROWS * WIDTH)
        .map(|i| ((i + seed) * 7919 % 2001) as f32 / 1000.0 - 1.0)
        .collect()
}

/// What the reference gives for `x` and `bias`.
fn reference(x: &[f32], bias: &[f32]) -> Vec<f64> {
    let g = whole();
    let mut feeds = Feeds::new();
    for (name, data) in weights(&g) {
        feeds.set(&name, &data);
    }
    feeds.set("x", x).set("bias", bias);
    let values = evaluate(&g, &feeds).unwrap();
    values[g.outputs()[0] as usize].data.clone()
}

/// The two halves on two devices, connected, with their weights stored.
fn halves(a: &Device, b: &Device) -> (heteroneura::Pipeline, StageId, StageId) {
    let mut plan = Plan::new();
    let first = plan.stage("first", first(), a);
    let second = plan.stage("second", second(), b);
    plan.connect(first.output(0), second.input("h"));
    let mut pipeline = plan.build().unwrap_or_else(|error| panic!("{error}"));
    // The weights of the whole graph, so that they are the reference's.
    for (name, data) in weights(&whole()) {
        let stage = if name == "w1" { first } else { second };
        pipeline
            .stage_mut(stage)
            .set_parameter(&name, &data)
            .unwrap();
    }
    (pipeline, first, second)
}

/// A model cut in two runs as the whole does, on every pair of devices:
/// what the first stage writes is what the second reads.
#[test]
fn connected_stages_match_the_whole() {
    let _machine = machine();
    let devices = heteroneura::devices();
    let (x, bias) = (input(0), input(100));
    let want = reference(&x, &bias);
    for a in devices.iter() {
        for b in devices.iter() {
            let (mut pipeline, first, second) = halves(a, b);
            pipeline.stage_mut(first).set_input("x", &x).unwrap();
            pipeline.stage_mut(second).set_input("bias", &bias).unwrap();
            pipeline.run().unwrap();
            let got = pipeline.stage_mut(second).output(0).unwrap();
            let error = error(&got, &want);
            let precisions = (a.precisions()[0], b.precisions()[0]);
            let tolerance = tolerance(a, precisions.0).max(tolerance(b, precisions.1));
            println!("{a} -> {b}: {error:.1e}");
            assert!(error < tolerance, "{a} -> {b}: off by {error}");
        }
    }
}

/// A stage runs again over what the stage before it wrote once, and reads
/// what a later run of that stage writes.
#[test]
fn a_stage_runs_again_over_what_it_was_fed() {
    let _machine = machine();
    let devices = heteroneura::devices();
    // The devices furthest apart that the machine has.
    let a = devices.gpu(0).unwrap_or(devices.cpu());
    let b = devices.npu().unwrap_or(devices.cpu());
    let (mut pipeline, first, second) = halves(&a, &b);
    let check = |pipeline: &mut heteroneura::Pipeline, x: usize, bias: usize| {
        let want = reference(&input(x), &input(bias));
        let got = pipeline.stage_mut(second).output(0).unwrap();
        let error = error(&got, &want);
        let limit = tolerance(&a, a.precisions()[0]).max(tolerance(&b, b.precisions()[0]));
        assert!(error < limit, "x {x}, bias {bias}: off by {error}");
    };

    pipeline.stage_mut(first).set_input("x", &input(0)).unwrap();
    pipeline
        .stage_mut(second)
        .set_input("bias", &input(100))
        .unwrap();
    pipeline.run().unwrap();
    check(&mut pipeline, 0, 100);

    // The second stage alone, three times: the first is not run again.
    for bias in [200, 300, 400] {
        pipeline
            .stage_mut(second)
            .set_input("bias", &input(bias))
            .unwrap();
        pipeline.run_only(&[second]).unwrap();
        check(&mut pipeline, 0, bias);
    }

    // The first stage alone: the second has not read it yet.
    pipeline.stage_mut(first).set_input("x", &input(7)).unwrap();
    pipeline.run_only(&[first]).unwrap();
    check(&mut pipeline, 0, 400);
    pipeline.run_only(&[second]).unwrap();
    check(&mut pipeline, 7, 400);
}

/// Two threads run a stage each, at once: the second stage goes on with
/// one input, a bias after another, while the first stage reads the next.
/// Each result is of its own input.
#[test]
fn threads_run_parts_at_once() {
    use std::sync::mpsc::sync_channel;

    let _machine = machine();
    let devices = heteroneura::devices();
    let a = devices.gpu(0).unwrap_or(devices.cpu());
    let b = devices.npu().unwrap_or(devices.cpu());
    let (pipeline, first, second) = halves(&a, &b);
    let limit = tolerance(&a, a.precisions()[0]).max(tolerance(&b, b.precisions()[0]));
    const INPUTS: usize = 6;
    // Biases enough for the second stage to go on while the first runs.
    const BIASES: usize = 3;

    // What the first stage wrote is replaced by its next run, so it waits
    // until the second has taken it, which then runs again over it.
    let (written, next) = sync_channel::<usize>(0);
    let (took, taken) = sync_channel::<()>(0);
    std::thread::scope(|scope| {
        let pipeline = &pipeline;
        scope.spawn(move || {
            for x in 0..INPUTS {
                pipeline.lock(first).set_input("x", &input(x)).unwrap();
                pipeline.run_only(&[first]).unwrap();
                written.send(x).unwrap();
                taken.recv().unwrap();
            }
        });
        for x in next {
            for bias in 0..BIASES {
                let bias = 100 * (bias + 1);
                (pipeline.lock(second))
                    .set_input("bias", &input(bias))
                    .unwrap();
                if bias == 100 {
                    pipeline.run_only(&[second]).unwrap();
                    took.send(()).unwrap();
                } else {
                    pipeline.run_again(&[second]).unwrap();
                }
                let got = pipeline.lock(second).output(0).unwrap();
                let error = error(&got, &reference(&input(x), &input(bias)));
                assert!(error < limit, "x {x}, bias {bias}: off by {error}");
            }
        }
    });
}

/// Stages that read nothing of each other all run, each with its own
/// result, however many share a device.
#[test]
fn independent_stages_all_run() {
    let _machine = machine();
    let devices = heteroneura::devices();
    let mut plan = Plan::new();
    let mut stages = Vec::new();
    for round in 0..2 {
        for device in devices.iter() {
            let name = format!("{}-{round}", device.name());
            stages.push((plan.stage(&name, first(), device), device.clone()));
        }
    }
    let mut pipeline = plan.build().unwrap();
    let g = first();
    let w1 = &weights(&g)[0].1;
    let mut feeds = Feeds::new();
    feeds.set("w1", w1);
    for (index, &(stage, _)) in stages.iter().enumerate() {
        pipeline.stage_mut(stage).set_parameter("w1", w1).unwrap();
        pipeline
            .stage_mut(stage)
            .set_input("x", &input(index))
            .unwrap();
    }
    for _ in 0..3 {
        pipeline.run().unwrap();
    }
    for (index, &(stage, ref device)) in stages.iter().enumerate() {
        feeds.set("x", &input(index));
        let want = &evaluate(&g, &feeds).unwrap()[g.outputs()[0] as usize].data;
        let error = error(&pipeline.stage_mut(stage).output(0).unwrap(), want);
        let precision = device.precisions()[0];
        assert!(
            error < tolerance(device, precision),
            "{device}, stage {index}: off by {error}"
        );
        assert_eq!(
            rounds(device, precision),
            pipeline.stage(stage).device().name() == "npu"
        );
    }
}

/// A plan prints every stage with its device and its precision, and every
/// connection; so does the pipeline built from it.
#[test]
fn plans_print_where_everything_runs() {
    let _machine = machine();
    let devices = heteroneura::devices();
    let cpu = devices.cpu();
    let mut plan = Plan::new();
    let first = plan.stage("first", first(), &cpu);
    let second = plan.stage("second", second(), &cpu);
    plan.connect(first.output(0), second.input("h"));
    let printed = plan.to_string();
    let what = cpu.description();
    assert_eq!(
        printed,
        format!(
            "first on cpu ({what}) in f32\nsecond on cpu ({what}) in f32\nfirst.0 -> second.h\n"
        )
    );
    let mut pipeline = plan.build().unwrap();
    assert_eq!(pipeline.to_string(), printed);
    assert_eq!(pipeline.find("second"), Some(second));
    assert_eq!(pipeline.find("third"), None);
}

/// A plan that does not hold is an error that says what is wrong with it,
/// and a stage that its device does not take is that stage's error.
#[test]
fn plans_that_do_not_hold_are_errors() {
    let cpu = heteroneura::devices().cpu();
    let reason = |plan: Plan| match plan.build() {
        Err(Error::Plan { reason }) => reason,
        Err(other) => panic!("{other}"),
        Ok(_) => panic!("the plan held"),
    };

    let mut plan = Plan::new();
    let a = plan.stage("first", first(), &cpu);
    let b = plan.stage("second", second(), &cpu);
    plan.connect(a.output(0), b.input("g"));
    assert!(reason(plan).contains("'second' has no input 'g'"));

    let mut plan = Plan::new();
    let a = plan.stage("first", first(), &cpu);
    let b = plan.stage("second", second(), &cpu);
    plan.connect(a.output(1), b.input("h"));
    assert!(reason(plan).contains("'first' has no output 1 of 1"));

    let mut plan = Plan::new();
    let a = plan.stage("first", first(), &cpu);
    let b = plan.stage("second", second(), &cpu);
    plan.connect(a.output(0), b.input("h"));
    plan.connect(a.output(0), b.input("h"));
    assert!(reason(plan).contains("two outputs are connected to 'h' of 'second'"));

    let mut plan = Plan::new();
    plan.stage("first", first(), &cpu);
    plan.stage("first", second(), &cpu);
    assert!(reason(plan).contains("two stages are named 'first'"));

    // A stage of another size.
    let mut narrow = Graph::new();
    let h = narrow.input("h", &[ROWS, WIDTH / 2]);
    let out = narrow.relu(h);
    narrow.set_outputs(vec![out]);
    let mut plan = Plan::new();
    let a = plan.stage("first", first(), &cpu);
    let b = plan.stage("narrow", narrow, &cpu);
    plan.connect(a.output(0), b.input("h"));
    assert!(reason(plan).contains("does not fill"));

    // Two stages that feed each other.
    let mut plan = Plan::new();
    let a = plan.stage("first", first(), &cpu);
    let b = plan.stage("second", second(), &cpu);
    plan.connect(a.output(0), b.input("h"));
    plan.connect(b.output(0), a.input("x"));
    assert!(reason(plan).contains("form a circle"));

    // An operation that the CPU's engine has none of: the stage's error.
    let mut top = Graph::new();
    let x = top.input("x", &[ROWS, WIDTH]);
    let k = top.top_k(x, 2);
    top.set_outputs(vec![k]);
    let mut plan = Plan::new();
    plan.stage("first", first(), &cpu);
    plan.stage("top", top, &cpu);
    let Err(Error::Unsupported { stage, .. }) = plan.build() else {
        panic!("the CPU took TopK");
    };
    assert_eq!(stage, "top");
}
