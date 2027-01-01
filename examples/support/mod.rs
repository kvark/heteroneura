//! What the examples share: the graphs of the models, and their weights
//! from checkpoints of Hugging Face.

#![allow(dead_code)]

use std::path::Path;

use heteroneura::{Graph, Stage};
use meganeura::{
    data::safetensors::SafeTensorsModel,
    graph::Op,
    models::{smollm2, whisper},
};

/// Weights by the names of the parameters of a graph, laid out as the
/// graph shapes them.
pub type Weights = Vec<(String, Vec<f32>)>;

/// The weights of `graph` from `model.safetensors` in `dir`. Matrices of
/// `transposed` are stored there the other way around, and `alias` gives
/// the name in the file of a parameter that the graph names otherwise.
/// Parameters that the file lacks, as the caches of a decoder, are left
/// out.
pub fn weights(
    graph: &Graph,
    dir: &Path,
    transposed: &[String],
    alias: impl Fn(&str) -> Option<String>,
) -> Weights {
    let path = dir.join("model.safetensors");
    let model = SafeTensorsModel::load(path.clone())
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let mut weights = Weights::new();
    for node in graph.nodes() {
        let Op::Parameter { ref name } = node.op else {
            continue;
        };
        let stored = alias(name).unwrap_or_else(|| name.clone());
        if !model.tensor_info().contains_key(&stored) {
            continue;
        }
        let data = match transposed.contains(name) {
            true => model.tensor_f32_auto_transposed(&stored, 0),
            false => model.tensor_f32_auto(&stored),
        };
        let mut data = data.unwrap_or_else(|error| panic!("{stored}: {error}"));
        // A graph for a shorter input takes the first rows of the positions.
        if name.ends_with("embed_positions.weight") {
            data.truncate(node.ty.num_elements());
        }
        assert_eq!(data.len(), node.ty.num_elements(), "size of {name}");
        weights.push((name.clone(), data));
    }
    weights
}

/// Stores weights in a stage, which rounds them to its precision.
pub fn store(stage: &mut Stage, weights: &Weights) -> Result<(), heteroneura::Error> {
    for (name, data) in weights {
        stage.set_parameter(name, data)?;
    }
    Ok(())
}

/// SmolLM2-135M decoding a token at a time over caches of `context` rows:
/// the graph, with the logits of the next token as its output.
pub fn smollm2_decode(context: usize) -> Graph {
    let config = smollm2::Config::smollm2_135m();
    let mut g = Graph::new();
    let (logits, _, _) = smollm2::build_decode_graph(&mut g, &config, context);
    g.set_outputs(vec![logits]);
    g
}

/// SmolLM2-135M reading a prompt of `tokens` at once: the graph, with the
/// logits of every token as its output.
pub fn smollm2_prompt(tokens: usize) -> Graph {
    let config = smollm2::Config::smollm2_135m();
    let mut g = Graph::new();
    let (logits, _, _) = smollm2::build_prefill_graph(&mut g, &config, tokens);
    g.set_outputs(vec![logits]);
    g
}

pub fn smollm2_weights(graph: &Graph, dir: &Path) -> Weights {
    let config = smollm2::Config::smollm2_135m();
    let transposed = smollm2::transposed_weight_names(&config);
    weights(graph, dir, &transposed, |_| None)
}

/// The encoder of Whisper-tiny for `frames` of a mel spectrogram: the
/// graph, with the encoded audio as its output.
pub fn whisper_encoder(frames: u32) -> Graph {
    let config = whisper::Config::whisper_tiny();
    let mut g = Graph::new();
    let encoded = whisper::build_encoder(&mut g, &config, 1, frames);
    g.set_outputs(vec![encoded]);
    g
}

pub fn whisper_weights(graph: &Graph, dir: &Path) -> Weights {
    let config = whisper::Config::whisper_tiny();
    let transposed = whisper::transposed_weight_names(&config);
    // The graph adds the biases of the convolutions as a step of its own.
    weights(graph, dir, &transposed, |name| {
        name.strip_suffix(".fused_bias")
            .map(|conv| format!("{conv}.bias"))
    })
}

/// The model of a checkpoint of Whisper, by the width in its
/// `config.json`: tiny or base.
pub fn whisper_config(dir: &Path) -> whisper::Config {
    let path = dir.join("config.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let width = (text.split("\"d_model\":").nth(1))
        .and_then(|rest| rest.split([',', '}']).next())
        .and_then(|width| width.trim().parse::<usize>().ok())
        .unwrap_or_else(|| panic!("{}: no d_model", path.display()));
    match width {
        384 => whisper::Config::whisper_tiny(),
        512 => whisper::Config::whisper_base(),
        _ => panic!("{}: a Whisper of width {width}", path.display()),
    }
}

/// The three graphs of a transcript by Whisper, each a stage of its own:
/// the encoder of `frames` of a mel spectrogram, `"mel"`; the keys and
/// values of every layer of the decoder over the `"audio"` it encoded,
/// two outputs a layer; and the decoder of a token, `"token_ids"` at
/// `"kv_pos"`, over those as `"cross.{layer}.k"` and `"cross.{layer}.v"`,
/// with the logits of the next token as its output.
pub fn whisper_stages(config: &whisper::Config, frames: u32) -> [Graph; 3] {
    let positions = frames as usize / 2;

    let mut encoder = Graph::new();
    let encoded = whisper::build_encoder(&mut encoder, config, 1, frames);
    encoder.set_outputs(vec![encoded]);

    let mut cross = Graph::new();
    let audio = cross.input("audio", &[positions, config.d_model]);
    let states = whisper::build_cross_states(&mut cross, config, audio);
    cross.set_outputs(states.iter().flat_map(|&(k, v)| [k, v]).collect());

    let mut decoder = Graph::new();
    let states = whisper::cross_inputs(&mut decoder, config, positions);
    let (logits, _, _) = whisper::build_decode_graph(&mut decoder, config, &states);
    decoder.set_outputs(vec![logits]);

    [encoder, cross, decoder]
}

/// The weights of a graph of Whisper, of the encoder or of the decoder.
pub fn whisper_weights_of(graph: &Graph, dir: &Path, config: &whisper::Config) -> Weights {
    let transposed = whisper::transposed_weight_names(config);
    weights(graph, dir, &transposed, |name| {
        name.strip_suffix(".fused_bias")
            .map(|conv| format!("{conv}.bias"))
    })
}

/// The samples of a WAV file of 16-bit PCM at 16 kHz, as Whisper reads
/// audio, its channels averaged.
pub fn read_wav(path: &Path) -> Vec<f32> {
    let name = path.display();
    let bytes = std::fs::read(path).unwrap_or_else(|error| panic!("{name}: {error}"));
    assert!(
        bytes.len() > 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE",
        "{name} is not a WAV file"
    );
    let u16_at = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
    let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    let mut channels = 0;
    let mut at = 12;
    while at + 8 <= bytes.len() {
        let len = u32_at(at + 4) as usize;
        let body = at + 8;
        match &bytes[at..at + 4] {
            b"fmt " => {
                assert_eq!(u16_at(body), 1, "{name} is not PCM");
                assert_eq!(u16_at(body + 14), 16, "{name} is not of 16 bits");
                let rate = u32_at(body + 4) as usize;
                assert_eq!(rate, whisper::SAMPLE_RATE, "{name} is not at 16 kHz");
                channels = u16_at(body + 2) as usize;
            }
            b"data" => {
                assert!(channels > 0, "{name} has no format before its data");
                let data = &bytes[body..bytes.len().min(body + len)];
                return (data.chunks_exact(2 * channels))
                    .map(|frame| {
                        let sample =
                            |c| f32::from(i16::from_le_bytes([frame[2 * c], frame[2 * c + 1]]));
                        let sum: f32 = (0..channels).map(sample).sum();
                        sum / (channels as f32 * 32768.0)
                    })
                    .collect();
            }
            _ => {}
        }
        // Chunks are padded to an even length.
        at = body + len + (len & 1);
    }
    panic!("{name} has no data");
}

/// A mel spectrogram that is no audio: values between -0.5 and 0.5.
pub fn mel(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * 17 + 5) % 1000) as f32 / 1000.0 - 0.5)
        .collect()
}

/// How far `got` is from `want`: the largest difference relative to the
/// largest value wanted, and the norm of the differences relative to the
/// norm of what is wanted. The first is of the worst value, the second of
/// them all.
pub fn errors(got: &[f32], want: &[f32]) -> (f64, f64) {
    let (mut largest, mut scale, mut squares, mut norm) = (0f64, 0f64, 0f64, 0f64);
    for (&got, &want) in got.iter().zip(want) {
        let (got, want) = (f64::from(got), f64::from(want));
        largest = largest.max((got - want).abs());
        scale = scale.max(want.abs());
        squares += (got - want) * (got - want);
        norm += want * want;
    }
    (largest / scale, (squares / norm).sqrt())
}

pub fn argmax(values: &[f32]) -> u32 {
    let best = (values.iter().enumerate()).max_by(|a, b| a.1.total_cmp(b.1));
    best.unwrap().0 as u32
}

/// The median of times, in milliseconds.
pub fn median(times: &mut [f64]) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

/// Weights for a graph with no file of them: values of a size that keeps
/// what flows through a deep model in range, the same on every call.
/// Times do not depend on them; results mean nothing.
pub fn random_weights(graph: &Graph) -> Weights {
    let mut seed = 1u32;
    let mut weights = Weights::new();
    for node in graph.nodes() {
        let Op::Parameter { ref name } = node.op else {
            continue;
        };
        let len = node.ty.num_elements();
        // A matrix or a kernel has about as many inputs as outputs: the
        // root of its size. Biases are small.
        let scale = match name.ends_with("bias") {
            true => 0.1,
            false => (6.0 / (len as f32).sqrt()).sqrt(),
        };
        let data = (0..len).map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32 / (1 << 23) as f32 - 1.0) * scale
        });
        weights.push((name.clone(), data.collect()));
    }
    weights
}
