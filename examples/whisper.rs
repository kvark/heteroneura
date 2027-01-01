//! A transcript by Whisper, its encoder and its decoder each on a device
//! of its own: milestone 2's first pair of models.
//!
//! Usage: whisper [--measure] [--runs N] [--stream PIECES]
//!                [--save FILE | --load FILE]
//!                <whisper dir> <speech.wav> [stage ...]
//!
//! The plan has three stages. `encoder` reads 30 seconds of audio once.
//! `cross` makes of what it encoded the keys and values that every layer
//! of the decoder attends to, once as well. `decoder` runs for every token
//! of the transcript over those. A stage is written with the devices it
//! may run on after an `@`: `decoder@cpu:f32,npu:bf16`. It runs on the
//! first of them, and with `--measure` on the one of the placement that
//! transcribes the file soonest, which `--save` writes and `--load` reads.
//!
//! With `--stream` the work is a stream of pieces of audio, each the file
//! again, and what is timed and measured is a piece of it: the encoder
//! reads the next piece in a thread of its own while the decoder is on
//! the tokens of the one before. One after another, a piece takes what a
//! transcript does.
//!
//! The directory holds `config.json`, `model.safetensors` and
//! `tokenizer.json` of `openai/whisper-tiny` or `openai/whisper-base`; the
//! file is 16-bit PCM at 16 kHz, of English.

mod support;

use std::{
    path::PathBuf,
    sync::mpsc::sync_channel,
    time::{Duration, Instant},
};

use heteroneura::{Error, Pipeline, Placement, Plan, Precision, StageId, StageOptions};
use meganeura::models::whisper;

/// 30 seconds of audio: what the model was trained on.
const FRAMES: u32 = 3000;
/// The tokens that start a transcript of English with no timestamps:
/// `<|startoftranscript|>`, `<|en|>`, `<|transcribe|>`, `<|notimestamps|>`.
const PROMPT: [u32; 4] = [50258, 50259, 50359, 50363];
/// `<|endoftext|>`.
const END: u32 = 50257;

const STAGES: [&str; 3] = ["encoder", "cross", "decoder"];
/// Where a stage runs when nothing is written after it: the first, and
/// what `--measure` tries.
const PLACES: [&str; 3] = [
    "gpu0:f16,npu:bf16,cpu:f32",
    "gpu0:f16,npu:bf16,cpu:f32",
    "cpu:f32,npu:bf16,gpu0:f16",
];

fn main() -> Result<(), Error> {
    env_logger::init();
    let mut args = std::env::args().skip(1).peekable();
    let (mut measure, mut runs, mut save, mut load) = (false, 5, None, None);
    let mut pieces = 0usize;
    loop {
        if args.next_if(|a| a == "--measure").is_some() {
            measure = true;
        } else if args.next_if(|a| a == "--stream").is_some() {
            pieces = args.next().and_then(|n| n.parse().ok()).expect("pieces");
        } else if args.next_if(|a| a == "--runs").is_some() {
            runs = args.next().and_then(|n| n.parse().ok()).expect("runs");
        } else if args.next_if(|a| a == "--save").is_some() {
            save = Some(PathBuf::from(args.next().expect("a file to save to")));
        } else if args.next_if(|a| a == "--load").is_some() {
            load = Some(PathBuf::from(args.next().expect("a file to load")));
        } else {
            break;
        }
    }
    let dir = PathBuf::from(args.next().expect("Whisper directory"));
    let speech = PathBuf::from(args.next().expect("a WAV file of speech"));
    let mut places = PLACES.map(str::to_string);
    for spec in args {
        let (stage, written) = spec.split_once('@').expect("STAGE@DEVICE:PRECISION,...");
        let index = (STAGES.iter().position(|&name| name == stage))
            .unwrap_or_else(|| panic!("no stage '{stage}': encoder, cross or decoder"));
        places[index] = written.to_string();
    }

    let devices = heteroneura::devices();
    let config = support::whisper_config(&dir);
    let graphs = support::whisper_stages(&config, FRAMES);
    let weights = graphs
        .each_ref()
        .map(|graph| support::whisper_weights_of(graph, &dir, &config));
    let tokenizer = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json"))
        .unwrap_or_else(|error| panic!("tokenizer.json: {error}"));

    let samples = support::read_wav(&speech);
    let start = Instant::now();
    let mel = whisper::log_mel_spectrogram(&config, &samples, FRAMES as usize);
    println!(
        "{}: {:.1} s of audio, its mel spectrogram in {:.0?}",
        speech.display(),
        samples.len() as f32 / whisper::SAMPLE_RATE as f32,
        start.elapsed()
    );

    // A device that the machine lacks is an error, and nothing is offered
    // in its place.
    let mut plan = Plan::new();
    let mut ids: Vec<StageId> = Vec::new();
    for ((name, graph), places) in STAGES.into_iter().zip(graphs).zip(&places) {
        let (mut graph, mut stage) = (Some(graph), None);
        for place in places.split(',') {
            let (device, precision) = place.split_once(':').expect("DEVICE:PRECISION");
            let precision: Precision = precision.parse().unwrap_or_else(|error| panic!("{error}"));
            let options = StageOptions {
                precision: Some(precision),
                strict: false,
            };
            let device = devices.get(device)?;
            match graph.take() {
                Some(graph) => stage = Some(plan.stage_with(name, graph, &device, options)),
                None => plan.candidate(stage.unwrap(), &device, options),
            }
        }
        ids.push(stage.expect("a device"));
    }
    let [encoder, cross, decoder] = ids[..] else {
        unreachable!()
    };
    plan.connect(encoder.output(0), cross.input("audio"));
    for layer in 0..config.n_decoder_layers {
        plan.connect(
            cross.output(2 * layer),
            decoder.input(&format!("cross.{layer}.k")),
        );
        plan.connect(
            cross.output(2 * layer + 1),
            decoder.input(&format!("cross.{layer}.v")),
        );
    }

    let prepare = |pipeline: &mut Pipeline| -> Result<(), Error> {
        for (&stage, weights) in ids.iter().zip(&weights) {
            support::store(pipeline.stage_mut(stage), weights)?;
        }
        Ok(())
    };
    // The tokens of a piece of audio: `first` runs the decoder on the
    // first token of the prompt with what it takes to give it the audio,
    // then the decoder runs again for every token after it.
    let decode = |pipeline: &Pipeline,
                  first: &mut dyn FnMut() -> Result<(), Error>|
     -> Result<Vec<u32>, Error> {
        let mut tokens = PROMPT.to_vec();
        let mut logits = vec![0f32; config.vocab_size];
        for position in 0..config.max_target_positions {
            {
                let mut stage = pipeline.lock(decoder);
                stage.set_input_u32("token_ids", &[tokens[position]])?;
                stage.set_input_u32("kv_pos", &[position as u32])?;
            }
            match position {
                0 => first()?,
                _ => pipeline.run_again(&[decoder])?,
            }
            if position + 1 < tokens.len() {
                // Still reading the prompt.
                continue;
            }
            pipeline.lock(decoder).read_output(0, &mut logits)?;
            match support::argmax(&logits) {
                END => break,
                next => tokens.push(next),
            }
        }
        Ok(tokens)
    };
    // A transcript: the audio and the first token in one run of the plan.
    // Returns the tokens and how long that run took.
    let transcribe = |pipeline: &Pipeline| -> Result<(Vec<u32>, Duration), Error> {
        pipeline.lock(encoder).set_input("mel", &mel)?;
        let mut audio = Duration::ZERO;
        let tokens = decode(pipeline, &mut || {
            let start = Instant::now();
            pipeline.run()?;
            audio = start.elapsed();
            Ok(())
        })?;
        Ok((tokens, audio))
    };
    // What is timed and measured: a transcript, or a stream of pieces.
    let work = |pipeline: &Pipeline| -> Result<(Vec<u32>, Duration), Error> {
        if pieces == 0 {
            return transcribe(pipeline);
        }
        // The audio is a piece ahead, in a thread of its own. What it
        // wrote is replaced by its next run: it waits to hear that the
        // decoder took a piece before it goes on to the next.
        let (written, next) = sync_channel::<()>(0);
        let (took, taken) = sync_channel::<()>(0);
        let mel = &mel;
        std::thread::scope(|scope| {
            let ahead = scope.spawn(move || -> Result<(), Error> {
                for _ in 0..pieces {
                    pipeline.lock(encoder).set_input("mel", mel)?;
                    pipeline.run_only(&[encoder, cross])?;
                    // The decoder is gone if it failed.
                    if written.send(()).is_err() || taken.recv().is_err() {
                        break;
                    }
                }
                Ok(())
            });
            let mut tokens = Vec::new();
            for () in next {
                tokens = decode(pipeline, &mut || {
                    pipeline.run_only(&[decoder])?;
                    took.send(()).expect("the thread of the encoder");
                    Ok(())
                })?;
            }
            (ahead.join()).unwrap_or_else(|panic| std::panic::resume_unwind(panic))?;
            Ok((tokens, Duration::ZERO))
        })
    };
    if let Some(path) = load {
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        let placement: Placement = text.parse()?;
        plan.place(&placement, &devices)?;
    } else if measure {
        let start = Instant::now();
        let measured = plan.measure(runs, prepare, |pipeline| work(pipeline).map(|_| ()))?;
        print!("{measured}");
        println!("# Measured in {:.0?}.", start.elapsed());
        if let Some(path) = save {
            std::fs::write(&path, measured.to_string())
                .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        }
        plan.place(measured.best(), &devices)?;
    }

    let mut pipeline = plan.build()?;
    print!("{pipeline}");
    prepare(&mut pipeline)?;
    // The first run pays for what a device sets up on its first.
    work(&pipeline)?;
    let mut times = Vec::with_capacity(runs);
    let mut tokens = Vec::new();
    for _ in 0..runs {
        let start = Instant::now();
        let (transcript, audio) = work(&pipeline)?;
        times.push((start.elapsed(), audio));
        tokens = transcript;
    }
    times.sort();
    let (whole, audio) = times[times.len() / 2];
    let ms = |time: Duration| time.as_secs_f64() * 1e3;
    match pieces {
        0 => {
            // Every token of the prompt and of the transcript had a run
            // of the decoder, the last of them giving the end of the
            // text: all but the first are after the audio.
            let later = tokens.len() as u32 - 1;
            println!(
                "{:.1} ms a transcript: {:.1} ms for the audio and the first token, \
                 then {:.2} ms a token for {later} tokens",
                ms(whole),
                ms(audio),
                ms(whole - audio) / f64::from(later),
            );
        }
        _ => println!(
            "{:.1} ms a piece of a stream of {pieces}, the audio a piece ahead of the tokens",
            ms(whole) / pieces as f64,
        ),
    }
    let text = tokenizer
        .decode(&tokens[PROMPT.len()..], true)
        .unwrap_or_else(|error| panic!("tokens: {error}"));
    println!("\n{}", text.trim());
    Ok(())
}
