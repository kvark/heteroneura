//! Every device alone: SmolLM2-135M and the encoder of Whisper-tiny on
//! each device of the machine, in each precision it computes in. For each,
//! the time to compile, the median time of a run, and how far the result
//! is from the CPU's in `f32`: at its worst value, and over all of them.
//! Meganeura alone, on the GPU it takes by default, is a row of its own.
//!
//! Usage: placements [--runs N] [--only DEVICE] <SmolLM2-135M dir> <whisper-tiny dir>
//!
//! The directories hold `model.safetensors` of `HuggingFaceTB/SmolLM2-135M`
//! and of `openai/whisper-tiny`.

mod support;

use std::{path::PathBuf, time::Instant};

use heteroneura::{Device, Graph, Precision, Stage, StageOptions};
use support::Weights;

/// Rows of the caches of the decoder.
const CONTEXT: usize = 1024;
/// Tokens of the prompt read at once.
const PROMPT: usize = 64;
/// Frames of 30 seconds of audio.
const FRAMES: u32 = 3000;

/// A graph with its weights, and what a run reads.
struct Workload {
    name: String,
    graph: Graph,
    weights: Weights,
    floats: Vec<(&'static str, Vec<f32>)>,
    integers: Vec<(&'static str, Vec<u32>)>,
}

/// A run of a workload on a device: the seconds to compile, the median
/// milliseconds of a run, and the output.
struct Run {
    compile: f64,
    median: f64,
    output: Vec<f32>,
    host_operations: usize,
}

fn run(
    workload: &Workload,
    device: &Device,
    precision: Precision,
    runs: usize,
) -> Result<Run, heteroneura::Error> {
    let options = StageOptions {
        precision: Some(precision),
        ..Default::default()
    };
    let start = Instant::now();
    let mut stage = Stage::new(&workload.name, &workload.graph, device, options)?;
    support::store(&mut stage, &workload.weights)?;
    for &(name, ref data) in &workload.floats {
        stage.set_input(name, data)?;
    }
    for &(name, ref data) in &workload.integers {
        stage.set_input_u32(name, data)?;
    }
    // The first run ends what the device compiles late.
    stage.run()?;
    let compile = start.elapsed().as_secs_f64();
    let mut times = Vec::with_capacity(runs);
    for _ in 0..runs {
        // A decoder writes its cache at the same row each time.
        let start = Instant::now();
        stage.run()?;
        times.push(start.elapsed().as_secs_f64() * 1e3);
    }
    Ok(Run {
        compile,
        median: support::median(&mut times),
        output: stage.output(0)?,
        host_operations: stage.host_operations().len(),
    })
}

/// The workload on a Meganeura session of its own making, with no
/// heteroneura between: the GPU and the context are the ones it takes by
/// default.
fn alone(workload: &Workload, runs: usize) -> Run {
    let start = Instant::now();
    let mut session = meganeura::build_inference_session(&workload.graph);
    for (name, data) in &workload.weights {
        if session.has_parameter(name) {
            session.set_parameter(name, data);
        }
    }
    for &(name, ref data) in &workload.floats {
        session.set_input(name, data);
    }
    for &(name, ref data) in &workload.integers {
        session.set_input_u32(name, data);
    }
    session.step();
    session.wait();
    let compile = start.elapsed().as_secs_f64();
    let mut times = Vec::with_capacity(runs);
    for _ in 0..runs {
        let start = Instant::now();
        session.step();
        session.wait();
        times.push(start.elapsed().as_secs_f64() * 1e3);
    }
    let output = workload.graph.outputs()[0];
    let mut values = vec![0.0; workload.graph.node(output).ty.num_elements()];
    session.read_output_by_index(0, &mut values);
    Run {
        compile,
        median: support::median(&mut times),
        output: values,
        host_operations: 0,
    }
}

fn main() {
    env_logger::init();
    let mut args = std::env::args().skip(1).peekable();
    let mut runs = 20;
    let mut only = None;
    loop {
        if args.next_if(|a| a == "--runs").is_some() {
            runs = args.next().and_then(|n| n.parse().ok()).expect("runs");
        } else if args.next_if(|a| a == "--only").is_some() {
            only = Some(args.next().expect("device"));
        } else {
            break;
        }
    }
    let smollm2 = PathBuf::from(args.next().expect("SmolLM2-135M directory"));
    let whisper = PathBuf::from(args.next().expect("whisper-tiny directory"));

    let devices = heteroneura::devices();
    print!("{devices}");

    let mut workloads = Vec::new();
    let graph = support::smollm2_decode(CONTEXT);
    workloads.push(Workload {
        name: "SmolLM2-135M, one token".to_string(),
        weights: support::smollm2_weights(&graph, &smollm2),
        graph,
        floats: Vec::new(),
        integers: vec![("token_ids", vec![504]), ("kv_pos", vec![0])],
    });
    let graph = support::smollm2_prompt(PROMPT);
    workloads.push(Workload {
        name: format!("SmolLM2-135M, prompt of {PROMPT} tokens"),
        weights: support::smollm2_weights(&graph, &smollm2),
        graph,
        floats: Vec::new(),
        integers: vec![(
            "token_ids",
            (0..PROMPT as u32).map(|i| 100 + i * 37 % 40000).collect(),
        )],
    });
    let graph = support::whisper_encoder(FRAMES);
    workloads.push(Workload {
        name: format!("Whisper-tiny encoder, {FRAMES} frames"),
        weights: support::whisper_weights(&graph, &whisper),
        graph,
        floats: vec![("mel", support::mel(80 * FRAMES as usize))],
        integers: Vec::new(),
    });

    for workload in &workloads {
        println!("\n{}", workload.name);
        println!(
            "{:<10} {:<5} {:>9} {:>9} {:>9} {:>9}  on the CPU",
            "device", "", "compile s", "run ms", "worst", "overall"
        );
        // What the others are compared with.
        let reference = run(workload, &devices.cpu(), Precision::F32, runs.min(3));
        let reference = reference.unwrap_or_else(|error| panic!("{error}"));
        let row = |device: &str, precision: Precision, run: &Run| {
            let (worst, overall) = support::errors(&run.output, &reference.output);
            println!(
                "{device:<10} {:<5} {:>9.2} {:>9.2} {worst:>9.1e} {overall:>9.1e}  {}",
                precision.name(),
                run.compile,
                run.median,
                run.host_operations,
            );
        };
        let mut gpu = None;
        for device in devices.iter() {
            if only.as_ref().is_some_and(|only| only != device.name()) {
                continue;
            }
            for &precision in device.precisions() {
                match run(workload, device, precision, runs) {
                    Ok(run) => {
                        row(device.name(), precision, &run);
                        if device.name() == "gpu0" && precision == Precision::F32 {
                            gpu = Some(run.output);
                        }
                    }
                    Err(error) => println!("{:<10} {:<5} {error}", device.name(), precision.name()),
                }
            }
        }
        // Each library alone. `npu` has no graph of Meganeura to run: its
        // own SmolLM2 example is what the `smollm2` example here is held
        // against.
        if let Some(gpu) = gpu {
            let alone = alone(workload, runs);
            row("Meganeura", Precision::F32, &alone);
            let same = alone
                .output
                .iter()
                .zip(&gpu)
                .all(|(a, b)| a.to_bits() == b.to_bits());
            let (worst, _) = support::errors(&gpu, &alone.output);
            match same {
                true => println!("  gpu0 in f32 gives the values of Meganeura alone, bit for bit"),
                false => println!("  gpu0 in f32 is {worst:.1e} from Meganeura alone"),
            }
        }
    }
}
