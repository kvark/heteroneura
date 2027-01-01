//! Measured placement: the stages of a plan on every device they are
//! offered, timed together, and the placement that was fastest written to
//! a file. The file is what runs afterwards, with no measuring.
//!
//! Usage: measure [--runs N] [--prefix TOKENS] [--error MOST]
//!                [--save FILE | --load FILE]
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
//! Every placement is given the same work: the caches of a conversation
//! are filled with the same `--prefix` tokens, 64 unless given, and the
//! runs that are timed are the tokens after them. A placement is one to
//! choose if each of its stages is within `--error` of the same stage on
//! the CPU in `f32`, as the distance between their outputs relative to the
//! size of the CPU's: 0.05 unless given. The distance of each stage is
//! told beside the time of its placement, to see what the speed costs.
//!
//! With `--load` the stages run where the file says, or not at all.

mod support;

use std::{cell::Cell, path::PathBuf, time::Instant};

use heteroneura::{
    Device, Error, Pipeline, Placement, Plan, Precision, Stage, StageId, StageOptions,
};

/// Rows of the caches of the decoder.
const CONTEXT: usize = 1024;
const FRAMES: u32 = 3000;

/// The token of a position, the same for every conversation.
fn token(position: u32) -> u32 {
    504 + position * 37 % 1000
}

/// Decodes the token of a position.
fn decode(stage: &mut Stage, position: u32) -> Result<(), Error> {
    stage.set_input_u32("token_ids", &[token(position)])?;
    stage.set_input_u32("kv_pos", &[position])
}

fn main() -> Result<(), Error> {
    env_logger::init();
    let mut args = std::env::args().skip(1).peekable();
    let (mut runs, mut save, mut load) = (20, None, None);
    let (mut prefix, mut most) = (64u32, 0.05f64);
    loop {
        if args.next_if(|a| a == "--runs").is_some() {
            runs = args.next().and_then(|n| n.parse().ok()).expect("runs");
        } else if args.next_if(|a| a == "--prefix").is_some() {
            prefix = args.next().and_then(|n| n.parse().ok()).expect("tokens");
        } else if args.next_if(|a| a == "--error").is_some() {
            most = args.next().and_then(|n| n.parse().ok()).expect("an error");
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

    assert!(
        (prefix as usize + 2 * runs + 2) < CONTEXT,
        "the prefix and the runs are past the {CONTEXT} rows of the caches"
    );
    // What each kind of stage gives on the CPU in `f32` for the work that
    // is checked: the token after the prefix, and the audio.
    let cpu = devices.cpu();
    let mut wanted = [Vec::new(), Vec::new()];
    if !tokens.is_empty() {
        let mut stage = Stage::new("reference", &decoder, &cpu, StageOptions::default())?;
        support::store(&mut stage, &decoder_weights)?;
        for position in 0..=prefix {
            decode(&mut stage, position)?;
            stage.run()?;
        }
        wanted[0] = stage.output(0)?;
    }
    if !encoders.is_empty() {
        let mut stage = Stage::new("reference", &encoder, &cpu, StageOptions::default())?;
        support::store(&mut stage, &encoder_weights)?;
        stage.set_input("mel", &mel)?;
        stage.run()?;
        wanted[1] = stage.output(0)?;
    }

    // The position of the next token: every placement starts at the same.
    let position = Cell::new(0);
    let prepare = |pipeline: &mut Pipeline| -> Result<(), Error> {
        for &stage in &tokens {
            support::store(pipeline.stage_mut(stage), &decoder_weights)?;
        }
        for &stage in &encoders {
            support::store(pipeline.stage_mut(stage), &encoder_weights)?;
            pipeline.stage_mut(stage).set_input("mel", &mel)?;
        }
        // The conversations so far, which the caches are then of.
        for position in 0..prefix {
            for &stage in &tokens {
                decode(pipeline.stage_mut(stage), position)?;
            }
            pipeline.run_only(&tokens)?;
        }
        position.set(prefix);
        Ok(())
    };
    // One run of every stage: the next token of each conversation, and
    // the audio again.
    let work = |pipeline: &mut Pipeline| -> Result<(), Error> {
        for &stage in &tokens {
            decode(pipeline.stage_mut(stage), position.get())?;
        }
        position.set(position.get() + 1);
        pipeline.run()
    };
    // After the first run: how far each stage is from the CPU in `f32`.
    let qualify = |pipeline: &mut Pipeline| -> Result<String, String> {
        let kinds = [(&tokens, &wanted[0]), (&encoders, &wanted[1])];
        let mut errors = Vec::new();
        for (stages, want) in kinds {
            for &stage in stages {
                let stage = pipeline.stage_mut(stage);
                let got = stage.output(0).map_err(|error| error.to_string())?;
                let (_, error) = support::errors(&got, want);
                if error.is_nan() || error > most {
                    return Err(format!(
                        "'{}' is {error:.1e} from the CPU in f32, past {most}",
                        stage.name()
                    ));
                }
                errors.push(format!("{error:.1e}"));
            }
        }
        Ok(format!("{} from the CPU in f32", errors.join(", ")))
    };

    match load {
        None => {
            let start = Instant::now();
            let measured = plan.measure_qualified(runs, prepare, work, qualify)?;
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
            match qualify(&mut pipeline) {
                Ok(note) => println!("{note}"),
                Err(why) => println!("{why}"),
            }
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
