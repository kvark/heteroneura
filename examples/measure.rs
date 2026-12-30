//! Measured placement: the stages of a plan on every device they are
//! offered, timed together, and the placement that was fastest written to
//! a file. The file is what runs afterwards, with no measuring.
//!
//! Usage: measure [--runs N] [--save FILE | --load FILE]
//!                <SmolLM2-135M dir> <whisper-tiny dir> [stage ...]
//!
//! A stage is `token`, SmolLM2-135M decoding a token, or `encoder`, the
//! encoder of Whisper-tiny over 30 seconds of audio, with the devices it
//! may run on after an `@`: `token@gpu0:f16,npu:int8`. Without them a
//! token may be on the GPU in `f16`, or on the NPU or the CPU in `int8`,
//! and the encoder on the GPU in `f16`, the NPU in `bf16` or the CPU in
//! `f32`. Without stages: three of `token`, as three conversations that
//! go on in step. The work that is timed is one run of every stage.
//!
//! With `--load` the stages run where the file says, or not at all.

mod support;

use std::{path::PathBuf, time::Instant};

use heteroneura::{Device, Error, Pipeline, Placement, Plan, Precision, StageId, StageOptions};

/// Rows of the caches of the decoder.
const CONTEXT: usize = 1024;
/// Positions that decoding goes around.
const POSITIONS: u32 = 64;
const FRAMES: u32 = 3000;

fn main() -> Result<(), Error> {
    env_logger::init();
    let mut args = std::env::args().skip(1).peekable();
    let (mut runs, mut save, mut load) = (20, None, None);
    loop {
        if args.next_if(|a| a == "--runs").is_some() {
            runs = args.next().and_then(|n| n.parse().ok()).expect("runs");
        } else if args.next_if(|a| a == "--save").is_some() {
            save = Some(PathBuf::from(args.next().expect("a file to save to")));
        } else if args.next_if(|a| a == "--load").is_some() {
            load = Some(PathBuf::from(args.next().expect("a file to load")));
        } else {
            break;
        }
    }
    let smollm2 = PathBuf::from(args.next().expect("SmolLM2-135M directory"));
    let whisper = PathBuf::from(args.next().expect("whisper-tiny directory"));
    let mut specs: Vec<String> = args.collect();
    if specs.is_empty() {
        specs = vec!["token".to_string(); 3];
    }

    let devices = heteroneura::devices();
    let decoder = support::smollm2_decode(CONTEXT);
    let decoder_weights = support::smollm2_weights(&decoder, &smollm2);
    let encoder = support::whisper_encoder(FRAMES);
    let encoder_weights = support::whisper_weights(&encoder, &whisper);
    let mel = support::mel(80 * FRAMES as usize);

    // The devices a stage is offered, as written or by default: one that
    // the machine lacks is an error, and nothing is offered in its place.
    let candidates = |spec: &str| -> Result<Vec<(Device, StageOptions)>, Error> {
        let (work, places) = spec.split_once('@').unwrap_or((spec, ""));
        let places = match (places, work) {
            ("", "token") => "gpu0:f16,npu:int8,cpu:int8",
            ("", _) => "gpu0:f16,npu:bf16,cpu:f32",
            (places, _) => places,
        };
        (places.split(','))
            .map(|place| {
                let (device, precision) = place.split_once(':').expect("DEVICE:PRECISION");
                let precision: Precision =
                    precision.parse().unwrap_or_else(|error| panic!("{error}"));
                let options = StageOptions {
                    precision: Some(precision),
                    strict: false,
                };
                Ok((devices.get(device)?, options))
            })
            .collect()
    };

    let mut plan = Plan::new();
    let mut tokens: Vec<StageId> = Vec::new();
    let mut encoders: Vec<StageId> = Vec::new();
    for (index, spec) in specs.iter().enumerate() {
        let work = spec.split('@').next().unwrap();
        let (graph, stages) = match work {
            "token" => (support::smollm2_decode(CONTEXT), &mut tokens),
            "encoder" => (support::whisper_encoder(FRAMES), &mut encoders),
            _ => panic!("no stage '{work}': token or encoder"),
        };
        let offered = candidates(spec)?;
        let name = format!("{work} {}", index + 1);
        let stage = plan.stage_with(&name, graph, &offered[0].0, offered[0].1);
        for &(ref device, options) in &offered[1..] {
            plan.candidate(stage, device, options);
        }
        stages.push(stage);
    }

    let prepare = |pipeline: &mut Pipeline| -> Result<(), Error> {
        for &stage in &tokens {
            support::store(pipeline.stage_mut(stage), &decoder_weights)?;
        }
        for &stage in &encoders {
            support::store(pipeline.stage_mut(stage), &encoder_weights)?;
            pipeline.stage_mut(stage).set_input("mel", &mel)?;
        }
        Ok(())
    };
    // One run of every stage: the next token of each conversation, and
    // the audio again.
    let mut step = 0;
    let mut work = |pipeline: &mut Pipeline| -> Result<(), Error> {
        for &stage in &tokens {
            let stage = pipeline.stage_mut(stage);
            stage.set_input_u32("token_ids", &[504 + step % 100])?;
            stage.set_input_u32("kv_pos", &[step % POSITIONS])?;
        }
        step += 1;
        pipeline.run()
    };

    match load {
        None => {
            let start = Instant::now();
            let measured = plan.measure(runs, prepare, work)?;
            print!("{measured}");
            println!("# Measured in {:.0?}.", start.elapsed());
            if let Some(path) = save {
                std::fs::write(&path, measured.to_string())
                    .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
            }
        }
        Some(path) => {
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
            let placement: Placement = text.parse()?;
            plan.place(&placement, &devices)?;
            let mut pipeline = plan.build()?;
            print!("{pipeline}");
            prepare(&mut pipeline)?;
            work(&mut pipeline)?;
            let mut times = Vec::with_capacity(runs);
            for _ in 0..runs {
                let start = Instant::now();
                work(&mut pipeline)?;
                times.push(start.elapsed().as_secs_f64() * 1e3);
            }
            println!("{:.2} ms for the work", support::median(&mut times));
        }
    }
    Ok(())
}
