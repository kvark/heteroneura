//! Placements of plans: what is written and read back, what a machine
//! that is not the one of the placement says, and what measuring finds.

mod common;

use common::{error, machine, tolerance, weights};
use heteroneura::{
    Error, Graph, Pipeline, Placement, Plan, Precision, StageId, StageOptions, Trial,
};
use meganeura::reference::{Feeds, evaluate};

const ROWS: usize = 64;
const WIDTH: usize = 256;

/// `h = relu(x * w1)`.
fn first() -> Graph {
    let mut g = Graph::new();
    let x = g.input("x", &[ROWS, WIDTH]);
    let w1 = g.parameter("w1", &[WIDTH, WIDTH]);
    let h = g.matmul(x, w1);
    let h = g.relu(h);
    g.set_outputs(vec![h]);
    g
}

/// `y = h * w2`.
fn second() -> Graph {
    let mut g = Graph::new();
    let h = g.input("h", &[ROWS, WIDTH]);
    let w2 = g.parameter("w2", &[WIDTH, WIDTH]);
    let y = g.matmul(h, w2);
    g.set_outputs(vec![y]);
    g
}

fn input() -> Vec<f32> {
    (0..ROWS * WIDTH)
        .map(|i| (i * 7919 % 2001) as f32 / 1000.0 - 1.0)
        .collect()
}

/// Both stages as one graph, for the reference and for the weights.
fn whole() -> Graph {
    let mut g = Graph::new();
    let x = g.input("x", &[ROWS, WIDTH]);
    let w1 = g.parameter("w1", &[WIDTH, WIDTH]);
    let w2 = g.parameter("w2", &[WIDTH, WIDTH]);
    let h = g.matmul(x, w1);
    let h = g.relu(h);
    let y = g.matmul(h, w2);
    g.set_outputs(vec![y]);
    g
}

/// What the reference gives for both stages in a row.
fn reference() -> Vec<f64> {
    let g = whole();
    let mut feeds = Feeds::new();
    for (name, data) in weights(&g) {
        feeds.set(&name, &data);
    }
    feeds.set("x", &input());
    let values = evaluate(&g, &feeds).unwrap();
    values[g.outputs()[0] as usize].data.clone()
}

/// The two stages connected, both on the CPU.
fn plan() -> (Plan, StageId, StageId) {
    let cpu = heteroneura::devices().cpu();
    let mut plan = Plan::new();
    let a = plan.stage("first", first(), &cpu);
    let b = plan.stage("second", second(), &cpu);
    plan.connect(a.output(0), b.input("h"));
    (plan, a, b)
}

/// Stores the weights and the input of a pipeline of [`plan`]: the
/// weights of the whole graph, which are the reference's.
fn prepare(pipeline: &mut Pipeline, a: StageId, b: StageId) -> Result<(), Error> {
    for (name, data) in weights(&whole()) {
        let stage = if name == "w1" { a } else { b };
        pipeline.stage_mut(stage).set_parameter(&name, &data)?;
    }
    pipeline.stage_mut(a).set_input("x", &input())
}

/// A placement prints as lines that read back as the same placement, with
/// comments and empty lines passed over.
#[test]
fn placements_are_read_as_written() {
    let devices = heteroneura::devices();
    let cpu = devices.cpu();
    let mut plan = Plan::new();
    plan.stage("first", first(), &cpu);
    let strict = StageOptions {
        precision: Some(Precision::Int8),
        strict: true,
    };
    plan.stage_with("the one on top", second(), &cpu, strict);
    let placement = plan.placement();
    let text = placement.to_string();
    let what = cpu.description();
    assert_eq!(
        text,
        format!("first on cpu ({what}) in f32\nthe one on top on cpu ({what}) in int8, strict\n")
    );
    assert_eq!(text.parse::<Placement>().unwrap(), placement);
    let commented = format!("# measured\n\n  {}\n# 1.00 ms", text.replace('\n', "\n\n"));
    assert_eq!(commented.parse::<Placement>().unwrap(), placement);

    for wrong in ["first on cpu in f32", "first on cpu (x) in f64", "first"] {
        match wrong.parse::<Placement>() {
            Err(Error::Plan { reason }) => {
                assert!(reason.contains("f64") || reason.contains(wrong))
            }
            other => panic!("'{wrong}' was read as {other:?}"),
        }
    }
}

/// A placement moves the stages of a plan, and the pipeline built from it
/// is where the placement says.
#[test]
fn a_placement_moves_a_plan() {
    let _machine = machine();
    let devices = heteroneura::devices();
    let (mut plan, a, b) = plan();
    // Every stage on the last device of the machine, in its last precision.
    let device = devices.iter().last().unwrap();
    let precision = *device.precisions().last().unwrap();
    let text: String = ["first", "second"]
        .iter()
        .map(|stage| {
            format!(
                "{stage} on {} ({}) in {precision}\n",
                device.name(),
                device.description()
            )
        })
        .collect();
    plan.place(&text.parse().unwrap(), &devices).unwrap();
    assert_eq!(plan.placement().to_string(), text);
    let mut pipeline = plan.build().unwrap();
    for id in [a, b] {
        assert_eq!(pipeline.stage(id).device(), device);
        assert_eq!(pipeline.stage(id).precision(), precision);
    }
}

/// A placement that is not of this plan or not of this machine is an
/// error, and leaves the plan where it was.
#[test]
fn placements_of_elsewhere_are_errors() {
    let devices = heteroneura::devices();
    let what = devices.cpu().description().to_string();
    let (mut plan, ..) = plan();
    let before = plan.placement();
    let mut place = |text: &str| plan.place(&text.parse().unwrap(), &devices).unwrap_err();

    let one = format!("first on cpu ({what}) in f32\n");
    match place(&one) {
        Error::Plan { reason } => assert!(reason.contains("'second'"), "{reason}"),
        other => panic!("{other}"),
    }
    let three = format!("{one}second on cpu ({what}) in f32\nthird on cpu ({what}) in f32\n");
    match place(&three) {
        Error::Plan { reason } => assert!(reason.contains("'third'"), "{reason}"),
        other => panic!("{other}"),
    }
    let twice = format!("{one}{one}second on cpu ({what}) in f32\n");
    match place(&twice) {
        Error::Plan { reason } => assert!(reason.contains("'first'"), "{reason}"),
        other => panic!("{other}"),
    }
    let missing = format!("{one}second on gpu9 (a GPU) in f32\n");
    match place(&missing) {
        Error::NoDevice { device, .. } => assert_eq!(device, "gpu9"),
        other => panic!("{other}"),
    }
    let another = format!("{one}second on cpu (the CPU of another machine) in f32\n");
    match place(&another) {
        Error::NoDevice { device, reason } => {
            assert_eq!(device, "cpu");
            assert!(reason.contains("the CPU of another machine"), "{reason}");
        }
        other => panic!("{other}"),
    }
    assert_eq!(plan.placement(), before);

    // A precision the device does not have is the stage's error, at build.
    let f16 = format!("{one}second on cpu ({what}) in f16\n");
    plan.place(&f16.parse().unwrap(), &devices).unwrap();
    match plan.build() {
        Err(Error::Precision {
            stage, precision, ..
        }) => {
            assert_eq!((stage.as_str(), precision), ("second", Precision::F16));
        }
        Err(other) => panic!("{other}"),
        Ok(_) => panic!("the CPU computed in f16"),
    }
}

/// Measuring tries every placement that the candidates allow, with a time
/// for each that ran and a reason for each that did not, and what it
/// prints is read back as the fastest, which runs and gives the result.
#[test]
fn measuring_tries_every_placement() {
    let _machine = machine();
    let devices = heteroneura::devices();
    let (mut plan, a, b) = plan();
    // The first stage on every device, and the second on every device in
    // every precision, one of which the CPU does not have.
    let mut counts = [1, 1];
    for device in devices.iter().filter(|&device| *device != devices.cpu()) {
        plan.candidate(a, device, StageOptions::default());
        counts[0] += 1;
    }
    for device in devices.iter() {
        for &precision in device.precisions() {
            let options = StageOptions {
                precision: Some(precision),
                strict: false,
            };
            if (device.name(), precision) != ("cpu", Precision::F32) {
                plan.candidate(b, device, options);
                counts[1] += 1;
            }
        }
    }
    let f16 = StageOptions {
        precision: Some(Precision::F16),
        strict: false,
    };
    plan.candidate(b, &devices.cpu(), f16);
    counts[1] += 1;

    let measured = plan
        .measure(
            3,
            |pipeline| prepare(pipeline, a, b),
            |pipeline| pipeline.run(),
        )
        .unwrap_or_else(|error| panic!("{error}"));
    println!("{measured}");
    let trials = measured.trials();
    assert_eq!(trials.len(), counts[0] * counts[1]);
    let ran = |trial: &&Trial| trial.time.is_ok();
    assert_eq!(
        trials.iter().filter(ran).count(),
        counts[0] * (counts[1] - 1)
    );
    // Those that ran come first, the fastest of them before the others.
    let times: Vec<_> = trials
        .iter()
        .map_while(|trial| trial.time.clone().ok())
        .collect();
    assert_eq!(times.len(), counts[0] * (counts[1] - 1));
    assert!(times.is_sorted());
    assert_eq!(times[0], measured.time());
    for trial in trials.iter().filter(|trial| trial.time.is_err()) {
        let second = &trial.placement.stages[1];
        assert_eq!(
            (second.device.as_str(), second.precision),
            ("cpu", Precision::F16)
        );
        assert!(trial.time.as_ref().unwrap_err().contains("f16"));
    }
    // Every stage alone on every candidate that its device took.
    assert_eq!(measured.alone().len(), counts[0] + counts[1] - 1);
    assert!(measured.alone().iter().all(|(_, time)| time.is_ok()));

    // What is printed is read back as the fastest placement, and the plan
    // placed by it gives the result of the model.
    let saved = measured.to_string();
    let placement: Placement = saved.parse().unwrap();
    assert_eq!(placement, *measured.best());
    plan.place(&placement, &devices).unwrap();
    let mut pipeline = plan.build().unwrap();
    prepare(&mut pipeline, a, b).unwrap();
    pipeline.run().unwrap();
    let got = pipeline.stage_mut(b).output(0).unwrap();
    let worst = (placement.stages.iter())
        .map(|placed| tolerance(&devices.get(&placed.device).unwrap(), placed.precision))
        .fold(0.0, f64::max);
    let off = error(&got, &reference());
    assert!(off < worst, "{off} from the reference under\n{placement}");
}

/// A plan of which no placement runs is an error of measuring, and so is
/// one that does not hold.
#[test]
fn measuring_what_cannot_run_is_an_error() {
    let cpu = heteroneura::devices().cpu();
    let f16 = StageOptions {
        precision: Some(Precision::F16),
        strict: false,
    };
    let mut plan = Plan::new();
    plan.stage_with("first", first(), &cpu, f16);
    match plan.measure(1, |_| Ok(()), |pipeline| pipeline.run()) {
        Err(Error::Plan { reason }) => {
            assert!(reason.contains("no placement of 1 ran"), "{reason}")
        }
        other => panic!("{:?}", other.map(|measured| measured.to_string())),
    }

    let mut plan = Plan::new();
    let a = plan.stage("first", first(), &cpu);
    plan.connect(a.output(0), a.input("x"));
    match plan.measure(1, |_| Ok(()), |pipeline| pipeline.run()) {
        Err(Error::Plan { reason }) => assert!(reason.contains("circle"), "{reason}"),
        other => panic!("{:?}", other.map(|measured| measured.to_string())),
    }
}

/// What is measured reads back as its best placement, with trials that
/// failed for reasons of several lines among the comments.
#[test]
fn a_trial_that_failed_in_lines_is_a_comment() {
    let _machine = machine();
    let cpu = heteroneura::devices().cpu();
    let mut plan = Plan::new();
    let a = plan.stage("first", first(), &cpu);
    let bf16 = StageOptions {
        precision: Some(Precision::Bf16),
        strict: false,
    };
    plan.candidate(a, &cpu, bf16);
    let trial = std::cell::Cell::new(0);
    let measured = plan
        .measure(
            1,
            |pipeline| {
                trial.set(trial.get() + 1);
                let stage = pipeline.stage_mut(a);
                for (name, data) in weights(&first()) {
                    stage.set_parameter(&name, &data)?;
                }
                stage.set_input("x", &input())
            },
            |pipeline| match trial.get() {
                1 => Err(Error::Run {
                    stage: "first".into(),
                    device: "cpu".into(),
                    reason: "one\ntwo\nfirst on cpu (a CPU) in f32".into(),
                }),
                _ => pipeline.run(),
            },
        )
        .unwrap();
    let text = measured.to_string();
    assert!(text.contains("\n#   two\n#   first on cpu"), "{text}");
    assert_eq!(&text.parse::<Placement>().unwrap(), measured.best());
    assert_eq!(measured.best().stages[0].precision, Precision::Bf16);
}
