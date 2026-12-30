//! SmolLM2-135M on a device of this machine, by name: the decode graph of
//! Meganeura's model generates text greedily from a checkpoint, a token at
//! a time, with its caches of keys and values on the device.
//!
//! Usage: smollm2 [--device NAME] [--precision NAME] [--strict]
//!                <model dir> [prompt] [tokens]
//!
//! The device is `cpu` unless named: `gpu0`, `npu`, `cpu`, as the
//! `devices` example lists them. The directory holds `model.safetensors`
//! and `tokenizer.json` of `HuggingFaceTB/SmolLM2-135M`.

mod support;

use std::{io::Write as _, path::PathBuf, time::Instant};

use heteroneura::{Stage, StageOptions};

/// Rows of the caches.
const CONTEXT: usize = 1024;

fn main() -> Result<(), heteroneura::Error> {
    env_logger::init();
    let mut args = std::env::args().skip(1).peekable();
    let mut device = "cpu".to_string();
    let mut options = StageOptions::default();
    loop {
        if args.next_if(|a| a == "--device").is_some() {
            device = args.next().expect("device");
        } else if args.next_if(|a| a == "--precision").is_some() {
            let precision = args.next().expect("precision").parse();
            options.precision = Some(precision.unwrap_or_else(|error| panic!("{error}")));
        } else if args.next_if(|a| a == "--strict").is_some() {
            options.strict = true;
        } else {
            break;
        }
    }
    let dir = PathBuf::from(args.next().expect("model directory"));
    let prompt = (args.next()).unwrap_or_else(|| "The capital of France is".to_string());
    let count: usize = args.next().map_or(32, |n| n.parse().expect("tokens"));

    // An error if the machine has no such device: nothing else is taken.
    let device = heteroneura::devices().get(&device)?;
    let graph = support::smollm2_decode(CONTEXT);
    let start = Instant::now();
    let mut stage = Stage::new("SmolLM2-135M", &graph, &device, options)?;
    support::store(&mut stage, &support::smollm2_weights(&graph, &dir))?;
    eprintln!("{stage}");
    eprintln!("{}, ready in {:.2?}", device.description(), start.elapsed());
    let tokenizer =
        tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).expect("tokenizer");

    // The next token after `token` at `pos`.
    let mut step = |token: u32, pos: usize| -> Result<u32, heteroneura::Error> {
        stage.set_input_u32("token_ids", &[token])?;
        stage.set_input_u32("kv_pos", &[pos as u32])?;
        stage.run()?;
        Ok(support::argmax(&stage.output(0)?))
    };
    let encoding = tokenizer.encode(prompt.as_str(), false).expect("prompt");
    let mut tokens = encoding.get_ids().to_vec();
    let start = Instant::now();
    let mut next = 0;
    for (pos, &token) in tokens.iter().enumerate() {
        next = step(token, pos)?;
    }
    let prompt_time = start.elapsed();
    let prompt_tokens = tokens.len();

    print!("{prompt}");
    let start = Instant::now();
    let mut generated = 0;
    while generated < count && tokens.len() < CONTEXT {
        tokens.push(next);
        generated += 1;
        print!("{}", tokenizer.decode(&[next], false).expect("token"));
        std::io::stdout().flush().unwrap();
        next = step(next, tokens.len() - 1)?;
    }
    println!();
    let rate = generated as f64 / start.elapsed().as_secs_f64();
    eprintln!(
        "{prompt_tokens} prompt tokens in {prompt_time:.2?}, {generated} generated at {rate:.1} tokens/s"
    );
    Ok(())
}
