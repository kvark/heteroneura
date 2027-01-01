//! What a connection costs while values are copied through the host: the
//! encoder of Whisper-tiny on one device feeds a stage on another, which
//! projects the encoded audio as the keys of a decoder's attention would
//! be. The plan of both, against the two stages one after the other with
//! nothing between them, and the two copies of a connection timed by
//! themselves: the output read from its device, and written to the other.
//!
//! Usage: link [--runs N] [--from DEVICE] <whisper-tiny dir>
//!
//! The encoder runs on `gpu0` unless `--from` names another device. The
//! second stage runs on every device in turn. What the plan takes over
//! the stages in a row and the two copies is what is left: the threads of
//! a run, and what a device does with an input that is new.

mod support;

use std::{path::PathBuf, time::Instant};

use heteroneura::{Error, Graph, Pipeline, Plan, StageId};

const FRAMES: u32 = 3000;
const POSITIONS: usize = 1500;
const WIDTH: usize = 384;

/// `keys = audio * w`, the first thing a decoder does with what it hears.
fn projection() -> Graph {
    let mut g = Graph::new();
    let audio = g.input("audio", &[POSITIONS, WIDTH]);
    let w = g.parameter("w", &[WIDTH, WIDTH]);
    let keys = g.matmul(audio, w);
    g.set_outputs(vec![keys]);
    g
}

/// The median milliseconds of a run of some stages of a pipeline.
fn time(pipeline: &mut Pipeline, stages: &[StageId], runs: usize) -> Result<f64, Error> {
    pipeline.run_only(stages)?;
    let mut times = Vec::with_capacity(runs);
    for _ in 0..runs {
        let start = Instant::now();
        pipeline.run_only(stages)?;
        times.push(start.elapsed().as_secs_f64() * 1e3);
    }
    Ok(support::median(&mut times))
}

fn main() -> Result<(), Error> {
    env_logger::init();
    let mut args = std::env::args().skip(1).peekable();
    let (mut runs, mut from) = (20, "gpu0".to_string());
    loop {
        if args.next_if(|a| a == "--runs").is_some() {
            runs = args.next().and_then(|n| n.parse().ok()).expect("runs");
        } else if args.next_if(|a| a == "--from").is_some() {
            from = args.next().expect("device");
        } else {
            break;
        }
    }
    let dir = PathBuf::from(args.next().expect("whisper-tiny directory"));

    let devices = heteroneura::devices();
    let from = devices.get(&from)?;
    let graph = support::whisper_encoder(FRAMES);
    let weights = support::whisper_weights(&graph, &dir);
    let mel = support::mel(80 * FRAMES as usize);
    // A projection that keeps values near their size.
    let w: Vec<f32> = (0..WIDTH * WIDTH)
        .map(|i| ((i * 7919 % 2001) as f32 / 1000.0 - 1.0) / 16.0)
        .collect();

    println!(
        "{POSITIONS} positions of {WIDTH} values, {:.1} MB, from the encoder on {from}",
        (POSITIONS * WIDTH * 4) as f64 / 1e6
    );
    println!(
        "{:<6} {:>10} {:>13} {:>9} {:>8} {:>8} {:>8} {:>8}",
        "to",
        "encoder ms",
        "projection ms",
        "in a row",
        "read ms",
        "write ms",
        "plan ms",
        "left ms"
    );
    for to in devices.iter() {
        let mut plan = Plan::new();
        let encoder = plan.stage("encoder", support::whisper_encoder(FRAMES), &from);
        let keys = plan.stage("keys", projection(), to);
        plan.connect(encoder.output(0), keys.input("audio"));
        let mut pipeline = plan.build()?;
        support::store(pipeline.stage_mut(encoder), &weights)?;
        pipeline.stage_mut(encoder).set_input("mel", &mel)?;
        pipeline.stage_mut(keys).set_parameter("w", &w)?;

        let both = time(&mut pipeline, &[encoder, keys], runs)?;

        // What the stages take with nothing between them.
        let mut alone = Plan::new();
        let encoder = alone.stage("encoder", support::whisper_encoder(FRAMES), &from);
        let keys = alone.stage("keys", projection(), to);
        let mut alone = alone.build()?;
        support::store(alone.stage_mut(encoder), &weights)?;
        alone.stage_mut(encoder).set_input("mel", &mel)?;
        alone.stage_mut(keys).set_parameter("w", &w)?;
        alone
            .stage_mut(keys)
            .set_input("audio", &vec![0.5; POSITIONS * WIDTH])?;
        let encoder_alone = time(&mut alone, &[encoder], runs)?;
        let keys_alone = time(&mut alone, &[keys], runs)?;
        // One after the other, as the plan runs them, and the copies of
        // the connection by themselves.
        let (mut row, mut read, mut write) = (Vec::new(), Vec::new(), Vec::new());
        let mut audio = vec![0.0; POSITIONS * WIDTH];
        for _ in 0..runs {
            let start = Instant::now();
            alone.run_only(&[encoder])?;
            alone.run_only(&[keys])?;
            row.push(start.elapsed().as_secs_f64() * 1e3);
            let start = Instant::now();
            alone.stage_mut(encoder).read_output(0, &mut audio)?;
            read.push(start.elapsed().as_secs_f64() * 1e3);
            let start = Instant::now();
            alone.stage_mut(keys).set_input("audio", &audio)?;
            write.push(start.elapsed().as_secs_f64() * 1e3);
        }
        let row = support::median(&mut row);
        let (read, write) = (support::median(&mut read), support::median(&mut write));
        println!(
            "{:<6} {encoder_alone:>10.2} {keys_alone:>13.2} {row:>9.2} {read:>8.2} {write:>8.2} \
             {both:>8.2} {:>8.2}",
            to.name(),
            both - row - read - write
        );
    }
    Ok(())
}
