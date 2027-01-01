//! A prompt read on one device and decoded on another: the keys and
//! values that the prompt left are copied through the host into the
//! caches of the decoder, which then owns them.

mod common;

use std::collections::HashMap;

use common::{machine, tolerance, weights};
use heteroneura::{Device, Graph, Stage, StageOptions};
use meganeura::models::smollm2;

/// A small SmolLM2, in shapes an NPU takes: heads of 64, rows in
/// multiples of 16.
const CONFIG: smollm2::Config = smollm2::Config {
    vocab_size: 128,
    hidden_size: 128,
    num_hidden_layers: 2,
    num_attention_heads: 2,
    num_key_value_heads: 1,
    intermediate_size: 256,
    rms_norm_eps: 1e-5,
    rope_theta: 10000.0,
    tie_word_embeddings: true,
};
const TOKENS: [u32; 20] = [
    3, 77, 12, 100, 5, 64, 9, 31, 22, 15, 65, 0, 44, 8, 19, 90, 1, 2, 120, 7,
];
/// The tokens of the prompt, and the rows of the caches.
const PROMPT: usize = 16;
const CONTEXT: usize = 32;

/// The tokens after a prompt decode the same over caches that another
/// device filled from the prompt at once as over caches that the decoder
/// filled itself a token at a time, between every two devices of the
/// machine and in both directions.
#[test]
fn caches_move_between_devices() {
    let _machine = machine();
    let mut prompt = Graph::new();
    let (logits, keys, values) = smollm2::build_prefill_graph(&mut prompt, &CONFIG, PROMPT);
    prompt.set_outputs([logits].into_iter().chain(keys).chain(values).collect());
    let mut decode = Graph::new();
    let (logits, _, _) = smollm2::build_decode_graph(&mut decode, &CONFIG, CONTEXT);
    decode.set_outputs(vec![logits]);
    let weights: HashMap<_, _> = weights(&prompt).into_iter().collect();
    let make = |graph: &Graph, device: &Device| {
        let mut stage = Stage::new("smol", graph, device, StageOptions::default())
            .unwrap_or_else(|error| panic!("{error}"));
        for (name, data) in &weights {
            stage.set_parameter(name, data).unwrap();
        }
        stage
    };
    let step = |stage: &mut Stage, position: usize| {
        stage
            .set_input_u32("token_ids", &TOKENS[position..position + 1])
            .unwrap();
        stage.set_input_u32("kv_pos", &[position as u32]).unwrap();
        stage.run().unwrap();
        stage.output(0).unwrap()
    };

    let devices = heteroneura::devices();
    let layers = CONFIG.num_hidden_layers;
    for from in devices.iter() {
        let mut reader = make(&prompt, from);
        reader
            .set_input_u32("token_ids", &TOKENS[..PROMPT])
            .unwrap();
        reader.run().unwrap();
        for to in devices.iter().filter(|&to| to != from) {
            let mut decoder = make(&decode, to);
            let mut reference = make(&decode, to);
            for position in 0..PROMPT {
                step(&mut reference, position);
            }
            for (kind, name) in ["k", "v"].iter().enumerate() {
                for layer in 0..layers {
                    let mut rows = reader.output(1 + kind * layers + layer).unwrap();
                    assert_eq!(rows.len(), PROMPT * CONFIG.kv_dim());
                    rows.resize(CONTEXT * CONFIG.kv_dim(), 0.0);
                    let cache = format!("kv_cache.layer.{layer}.{name}");
                    decoder.set_parameter(&cache, &rows).unwrap();
                }
            }
            // Both devices in their first precisions: the caches are as
            // close as the one that rounds more.
            let loose = |device: &Device| tolerance(device, device.precisions()[0]);
            let most = loose(from).max(loose(to));
            for position in PROMPT..TOKENS.len() {
                let want = step(&mut reference, position);
                let got = step(&mut decoder, position);
                let peak = want
                    .iter()
                    .fold(0.0, |peak: f32, value| peak.max(value.abs()));
                let off = (want.iter().zip(&got))
                    .map(|(want, got)| (want - got).abs())
                    .fold(0.0, f32::max);
                assert!(
                    f64::from(off / peak) < most,
                    "{from} to {to}, position {position}: {} of the peak",
                    off / peak
                );
            }
        }
    }
}
