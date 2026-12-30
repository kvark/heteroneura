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
