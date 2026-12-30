//! Replicas: one model on several devices at once, and inputs dealt
//! between them. Each replica alone, then all together with the shares
//! that were measured, and with each taking the next input when it is
//! free.
//!
//! Usage: replicas [--inputs N] [--seconds S] resnet50 [DEVICE:PRECISION ...]
//!        replicas [--inputs N] [--seconds S] <whisper-tiny dir> [DEVICE:PRECISION ...]
//!
//! `resnet50` is ResNet-50 over images of 224 by 224, with weights that
//! are not those of a trained model: times do not depend on them. A
//! directory is that of Whisper-tiny, whose encoder runs over stretches of
//! 30 seconds of audio. Without replicas: the GPU in `f16`, the NPU in
//! `bf16` and the CPU in `f32`.

mod support;

use std::{
    path::Path,
    time::{Duration, Instant},
};

use heteroneura::{Deal, Dealt, Error, Graph, Precision, Replicas, StageOptions};
use meganeura::models::resnet;

const FRAMES: u32 = 3000;

/// Runs the inputs, and says how many a second and who ran which.
fn run(
    replicas: &mut Replicas,
    input: &str,
    items: &[&[f32]],
    deal: &Deal,
) -> Result<(f64, Dealt), Error> {
    let start = Instant::now();
    let dealt = replicas.run(input, items, deal)?;
    Ok((items.len() as f64 / start.elapsed().as_secs_f64(), dealt))
}

/// How many inputs each replica ran.
fn counts(dealt: &Dealt, replicas: usize) -> Vec<usize> {
    (0..replicas)
        .map(|replica| dealt.replicas.iter().filter(|&&r| r == replica).count())
        .collect()
}

fn main() -> Result<(), Error> {
    env_logger::init();
    let mut args = std::env::args().skip(1).peekable();
    let (mut count, mut seconds) = (96, 3.0);
    loop {
        if args.next_if(|a| a == "--inputs").is_some() {
            count = args.next().and_then(|n| n.parse().ok()).expect("inputs");
        } else if args.next_if(|a| a == "--seconds").is_some() {
            seconds = args.next().and_then(|n| n.parse().ok()).expect("seconds");
        } else {
            break;
        }
    }
    let model = args
        .next()
        .expect("resnet50, or the directory of Whisper-tiny");
    let mut specs: Vec<String> = args.collect();
    if specs.is_empty() {
        specs = ["gpu0:f16", "npu:bf16", "cpu:f32"]
            .map(String::from)
            .to_vec();
    }

    let devices = heteroneura::devices();
    let mut on = Vec::new();
    for spec in &specs {
        let (device, precision) = spec.split_once(':').expect("DEVICE:PRECISION");
        let precision: Precision = precision.parse().unwrap_or_else(|error| panic!("{error}"));
        let options = StageOptions {
            precision: Some(precision),
            strict: false,
        };
        on.push((devices.get(device)?, options));
    }

    // The model: its graph and weights, the input that is dealt, and how
    // many values one has.
    let (what, graph, weights, input, len) = match model.as_str() {
        "resnet50" => {
            let mut graph = Graph::new();
            let logits = resnet::build_resnet50(&mut graph, 1);
            graph.set_outputs(vec![logits]);
            let weights = support::random_weights(&graph);
            let what = "ResNet-50 over images of 224 by 224";
            (what, graph, weights, "image", 3 * 224 * 224)
        }
        dir => {
            let graph = support::whisper_encoder(FRAMES);
            let weights = support::whisper_weights(&graph, Path::new(dir));
            let what = "the encoder of Whisper-tiny over 30 seconds of audio";
            (what, graph, weights, "mel", 80 * FRAMES as usize)
        }
    };
    let items: Vec<Vec<f32>> = (0..count)
        .map(|item| {
            (0..len)
                .map(|i| ((i + 977 * item) * 7919 % 2001) as f32 / 1000.0 - 1.0)
                .collect()
        })
        .collect();
    let items: Vec<&[f32]> = items.iter().map(Vec::as_slice).collect();
    let build = |on: &[(heteroneura::Device, StageOptions)]| -> Result<Replicas, Error> {
        let mut replicas = Replicas::new("model", &graph, on)?;
        for (name, data) in &weights {
            replicas.set_parameter(name, data)?;
        }
        // What a device compiles late is not timed.
        let each = Deal::Shares(vec![1; on.len()]);
        replicas.run(input, &items[..on.len()], &each)?;
        Ok(replicas)
    };

    println!("{what}, {count} inputs");
    let mut alone = Vec::new();
    for (spec, on) in specs.iter().zip(&on) {
        let mut replica = build(std::slice::from_ref(on))?;
        // As many inputs as a few seconds take, and no fewer than 4.
        let few = &items[..4.min(count)];
        let (rate, _) = run(&mut replica, input, few, &Deal::FirstFree)?;
        let enough = ((rate * seconds) as usize).clamp(4, count);
        let (rate, dealt) = run(&mut replica, input, &items[..enough], &Deal::FirstFree)?;
        assert!(dealt.outputs.iter().flatten().all(|v| v.is_finite()));
        println!("{spec:<10} alone: {rate:>6.2} a second");
        alone.push(rate);
    }
    if on.len() < 2 {
        return Ok(());
    }

    let best = alone.iter().copied().fold(0.0, f64::max);
    let sum: f64 = alone.iter().sum();
    let mut replicas = build(&on)?;
    // Each replica, without what an NPU leaves to the CPU.
    for stage in replicas.stages() {
        println!("{}", stage.to_string().lines().next().unwrap_or_default());
    }
    let rates = replicas.rates(input, items[0], Duration::from_secs_f64(seconds))?;
    println!(
        "at once for {seconds} s: {rates:?} runs, {:.2} a second",
        rates.iter().sum::<usize>() as f64 / seconds
    );

    let report = |how: &str, rate: f64, dealt: &Dealt| {
        println!(
            "{how:<16} {rate:>6.2} a second, {:.2}x the best alone, {:.0}% of their sum, {:?} inputs",
            rate / best,
            100.0 * rate / sum,
            counts(dealt, on.len())
        );
    };
    let shares = Deal::Shares(rates);
    let (rate, dealt) = run(&mut replicas, input, &items, &shares)?;
    report("by those shares:", rate, &dealt);
    let (_, again) = run(&mut replicas, input, &items, &shares)?;
    assert_eq!(dealt.replicas, again.replicas);
    println!(
        "  again: the same replica for every input, {}",
        match dealt.outputs == again.outputs {
            true => "and the same values",
            false => "and other values",
        }
    );
    let (rate, dealt) = run(&mut replicas, input, &items, &Deal::FirstFree)?;
    report("first free:", rate, &dealt);
    Ok(())
}
