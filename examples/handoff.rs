//! A prompt read on one device and decoded on another: SmolLM2-135M reads
//! the prompt at once on the first, the keys and values it leaves are
//! copied through the host into the caches of a decoder on the second,
//! and the tokens that follow are decoded there. Every pair of the places
//! given, a place with itself included, against a place alone that reads
//! the prompt a token at a time as it decodes.
//!
//! Usage: handoff [--runs N] [--prompt TOKENS] [--tokens N,N,...]
//!                [--context ROWS] <SmolLM2-135M dir> [DEVICE:PRECISION ...]
//!
//! Without places: `gpu0:f16`, `npu:int8` and `cpu:int8`. The prompt is
//! the first `--prompt` tokens of a text, 64 unless given; a request is
//! the prompt and as many tokens after it as the most of `--tokens`, 8, 32
//! and 128 unless given, and the time of a request is told at each of
//! them. The caches have `--context` rows, 1024 unless given: all of them
//! are sent, whatever the prompt fills.
//!
//! Every request is the same: the tokens decoded are those that the CPU
//! writes in `f32`, whatever a place would have written itself. For each
//! the example tells how far its first logits are from the CPU's, and how
//! many of the tokens it would have written the same.

mod support;

use std::{path::PathBuf, time::Instant};

use heteroneura::{Device, Error, Precision, Stage, StageOptions};
use meganeura::models::smollm2;

const TEXT: &str = "The city of Paris lies on the river Seine, in the north of France. \
    It has been the capital of the country for more than a thousand years, and is known \
    for its museums, its bridges and its bread. Travellers who come for a week often \
    stay for a month, and those who stay for a month begin to speak of the weather as \
    the people of the city do. A guide to its streets would begin with";

/// A place with its name as it was given.
type Place = (String, Device, StageOptions);

/// The times of a request, in milliseconds.
#[derive(Default)]
struct Times {
    prompt: Vec<f64>,
    handoff: Vec<f64>,
    token: Vec<f64>,
    /// The request up to each count of tokens.
    request: Vec<Vec<f64>>,
}

/// What a place gives for the request, beside what the CPU gives in `f32`.
#[derive(Default)]
struct Results {
    /// The logits of the first token that is decoded.
    logits: Vec<f32>,
    /// The token after each token of the request, the first being the one
    /// after the prompt.
    written: Vec<u32>,
}

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}

fn main() -> Result<(), Error> {
    env_logger::init();
    let mut args = std::env::args().skip(1).peekable();
    let (mut runs, mut prompt, mut context) = (5usize, 64usize, 1024usize);
    let mut counts = vec![8usize, 32, 128];
    loop {
        if args.next_if(|a| a == "--runs").is_some() {
            runs = args.next().and_then(|n| n.parse().ok()).expect("runs");
        } else if args.next_if(|a| a == "--prompt").is_some() {
            prompt = args.next().and_then(|n| n.parse().ok()).expect("tokens");
        } else if args.next_if(|a| a == "--context").is_some() {
            context = args.next().and_then(|n| n.parse().ok()).expect("rows");
        } else if args.next_if(|a| a == "--tokens").is_some() {
            let list = args.next().expect("counts of tokens");
            counts = (list.split(','))
                .map(|n| n.parse().expect("a count of tokens"))
                .collect();
        } else {
            break;
        }
    }
    let dir = PathBuf::from(args.next().expect("SmolLM2-135M directory"));
    let mut places: Vec<String> = args.collect();
    if places.is_empty() {
        places = ["gpu0:f16", "npu:int8", "cpu:int8"]
            .map(String::from)
            .to_vec();
    }
    counts.sort();
    let most = *counts.last().expect("a count of tokens");
    assert!(prompt + most < context, "the request is past the caches");

    let devices = heteroneura::devices();
    let places: Vec<Place> = (places.iter())
        .map(|place| {
            let (device, precision) = place.split_once(':').expect("DEVICE:PRECISION");
            let precision: Precision = precision.parse().unwrap_or_else(|error| panic!("{error}"));
            let options = StageOptions {
                precision: Some(precision),
                strict: false,
            };
            Ok((place.clone(), devices.get(device)?, options))
        })
        .collect::<Result<_, Error>>()?;

    let config = smollm2::Config::smollm2_135m();
    let layers = config.num_hidden_layers;
    let row = config.kv_dim();
    // The prompt at once, with the keys and the values of every layer
    // beside the logits.
    let mut reader = heteroneura::Graph::new();
    let (logits, keys, values) = smollm2::build_prefill_graph(&mut reader, &config, prompt);
    reader.set_outputs([logits].into_iter().chain(keys).chain(values).collect());
    let decoder = support::smollm2_decode(context);
    let reader_weights = support::smollm2_weights(&reader, &dir);
    let decoder_weights = support::smollm2_weights(&decoder, &dir);

    let tokenizer =
        tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).expect("tokenizer");
    let encoding = tokenizer.encode(TEXT, false).expect("prompt");
    let ids = encoding.get_ids();
    assert!(
        ids.len() >= prompt,
        "the text has {} tokens only",
        ids.len()
    );
    let ids = &ids[..prompt];

    // A token through a decoder: its logits.
    let decode = |stage: &mut Stage, token: u32, position: usize| -> Result<Vec<f32>, Error> {
        stage.set_input_u32("token_ids", &[token])?;
        stage.set_input_u32("kv_pos", &[position as u32])?;
        stage.run()?;
        stage.output(0)
    };
    // The request on `from` and `to`, `runs` times after a first: `from`
    // is none for a decoder that reads the prompt itself. `forced` are
    // the tokens to decode, and without them those that the decoder
    // writes are.
    let request = |from: Option<&Place>,
                   to: &Place,
                   forced: Option<&[u32]>,
                   runs: usize|
     -> Result<(Times, Results), Error> {
        let mut reading = match from {
            Some(from) => {
                let mut stage = Stage::new("prompt", &reader, &from.1, from.2)?;
                support::store(&mut stage, &reader_weights)?;
                Some(stage)
            }
            None => None,
        };
        let mut decoding = Stage::new("decoder", &decoder, &to.1, to.2)?;
        support::store(&mut decoding, &decoder_weights)?;

        let (mut times, mut results) = (Times::default(), Results::default());
        times.request = vec![Vec::new(); counts.len()];
        for run in 0..=runs {
            let (mut token_times, mut written) = (Vec::new(), Vec::new());
            let start = Instant::now();
            let first = match reading {
                Some(ref mut reading) => {
                    reading.set_input_u32("token_ids", ids)?;
                    reading.run()?;
                    let logits = reading.output(0)?;
                    support::argmax(&logits[(prompt - 1) * config.vocab_size..])
                }
                None => {
                    decoding.reset()?;
                    let mut logits = Vec::new();
                    for (position, &token) in ids.iter().enumerate() {
                        logits = decode(&mut decoding, token, position)?;
                    }
                    support::argmax(&logits)
                }
            };
            let read = ms(start);
            written.push(first);

            let moving = Instant::now();
            if let Some(ref mut reading) = reading {
                for (kind, name) in ["k", "v"].iter().enumerate() {
                    for layer in 0..layers {
                        let mut rows = reading.output(1 + kind * layers + layer)?;
                        rows.resize(context * row, 0.0);
                        let cache = format!("kv_cache.layer.{layer}.{name}");
                        decoding.set_parameter(&cache, &rows)?;
                    }
                }
            }
            let moved = ms(moving);

            let mut at = Vec::new();
            for index in 0..most {
                let token = forced.map_or(written[index], |forced| forced[index]);
                let one = Instant::now();
                let logits = decode(&mut decoding, token, prompt + index)?;
                written.push(support::argmax(&logits));
                token_times.push(ms(one));
                if index == 0 {
                    results.logits = logits;
                }
                if counts.contains(&(index + 1)) {
                    at.push(ms(start));
                }
            }
            results.written = written;
            // The first request is what a device compiles late.
            if run > 0 {
                times.prompt.push(read);
                times.handoff.push(moved);
                times.token.push(support::median(&mut token_times));
                for (times, at) in times.request.iter_mut().zip(at) {
                    times.push(at);
                }
            }
        }
        Ok((times, results))
    };

    // What the CPU writes in `f32`, which every place then decodes.
    let cpu: Place = (
        "cpu:f32".to_string(),
        devices.cpu(),
        StageOptions::default(),
    );
    let (_, wanted) = request(Some(&cpu), &cpu, None, 0)?;
    let forced = &wanted.written[..most];
    println!(
        "{prompt} tokens of prompt, caches of {context} rows: {:.1} MB of keys and values, \
         {:.1} MB sent",
        (2 * layers * prompt * row * 4) as f64 / 1e6,
        (2 * layers * context * row * 4) as f64 / 1e6
    );
    println!(
        "The CPU in f32 goes on: {}",
        tokenizer
            .decode(&wanted.written[..most.min(24)], false)
            .expect("text")
            .trim()
    );
    print!(
        "{:<10} {:<10} {:>9} {:>10} {:>8}",
        "prompt on", "tokens on", "prompt ms", "handoff ms", "token ms"
    );
    for count in &counts {
        print!(" {:>9}", format!("{count} tok ms"));
    }
    println!(" {:>8} {:>8}", "error", "same");

    let mut rows: Vec<(String, Vec<f64>)> = Vec::new();
    let pairs = (places.iter().map(|to| (None, to))).chain(
        places
            .iter()
            .flat_map(|from| places.iter().map(move |to| (Some(from), to))),
    );
    for (from, to) in pairs {
        let name = from.map_or("a token at a time", |from| &from.0);
        let (mut times, results) = match request(from, to, Some(forced), runs) {
            Ok(done) => done,
            Err(error) => {
                println!("{name:<10} {:<10} {error}", to.0);
                continue;
            }
        };
        let (_, error) = support::errors(&results.logits, &wanted.logits);
        let same = (results.written.iter().zip(&wanted.written))
            .filter(|&(got, want)| got == want)
            .count();
        print!(
            "{name:<10} {:<10} {:>9.1} {:>10.1} {:>8.2}",
            to.0,
            support::median(&mut times.prompt),
            support::median(&mut times.handoff),
            support::median(&mut times.token),
        );
        let totals: Vec<f64> = (times.request.iter_mut())
            .map(|times| support::median(times))
            .collect();
        for total in &totals {
            print!(" {total:>9.1}");
        }
        println!(" {error:>8.1e} {same:>4} of {}", results.written.len());
        rows.push((format!("{name} to {}", to.0), totals));
    }
    for (index, count) in counts.iter().enumerate() {
        let best = (rows.iter()).min_by(|a, b| a.1[index].total_cmp(&b.1[index]));
        if let Some(best) = best {
            println!(
                "{count} tokens: {} is first, at {:.1} ms",
                best.0, best.1[index]
            );
        }
    }
    Ok(())
}
