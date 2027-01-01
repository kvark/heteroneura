//! Graphs on each device of the machine, in each precision it computes in,
//! against Meganeura's reference.

mod common;

use common::{compare, error, machine, placements, rounds, stage, tolerance, weights};
use heteroneura::{DeviceKind, Graph};
use meganeura::{
    graph::Op,
    models::{efficientnet, resnet, smollm2, whisper},
    reference::{Feeds, evaluate},
};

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

/// Decoding a small SmolLM2 a token at a time matches the reference on
/// every device, caches included, and again after the caches are reset.
#[test]
fn smollm2_decode_matches_reference() {
    const CONTEXT: usize = 16;
    let _machine = machine();
    let mut g = Graph::new();
    let (logits, _, _) = smollm2::build_decode_graph(&mut g, &CONFIG, CONTEXT);
    g.set_outputs(vec![logits]);

    // Caches, by the writes to them.
    let writes: Vec<(usize, String)> = (g.nodes().iter())
        .filter(|node| matches!(node.op, Op::CacheWrite))
        .map(|node| match g.node(node.inputs[1]).op {
            Op::Parameter { ref name } => (node.id as usize, name.clone()),
            _ => unreachable!(),
        })
        .collect();

    // What the reference decodes, with caches that start empty.
    let tokens = [3u32, 77, 12, 100, 5];
    let mut feeds = Feeds::new();
    for (name, data) in weights(&g) {
        match writes.iter().any(|w| w.1 == name) {
            true => feeds.set(&name, &vec![0.0; data.len()]),
            false => feeds.set(&name, &data),
        };
    }
    let mut want = Vec::new();
    for (pos, &token) in tokens.iter().enumerate() {
        feeds.set_u32("token_ids", &[token]);
        feeds.set_u32("kv_pos", &[pos as u32]);
        let values = evaluate(&g, &feeds).unwrap();
        want.push(values[logits as usize].data.clone());
        for &(write, ref name) in &writes {
            let cache: Vec<f32> = values[write].data.iter().map(|&v| v as f32).collect();
            feeds.set(name, &cache);
        }
    }

    for (device, precision) in placements() {
        let mut stage = stage(&g, &device, precision);
        assert_eq!(stage.caches().len(), writes.len());
        if device.kind() == DeviceKind::Npu {
            assert_eq!(stage.host_operations().len(), 1, "only the lookup: {stage}");
        }
        for (name, data) in weights(&g) {
            if !stage.caches().contains(&name) {
                stage.set_parameter(&name, &data).unwrap();
            }
        }
        for round in 0..2 {
            for (pos, &token) in tokens.iter().enumerate() {
                stage.set_input_u32("token_ids", &[token]).unwrap();
                stage.set_input_u32("kv_pos", &[pos as u32]).unwrap();
                stage.run().unwrap();
                let error = error(&stage.output(0).unwrap(), &want[pos]);
                assert!(
                    error < tolerance(&device, precision),
                    "{stage}: logits at {pos} of round {round} off by {error}"
                );
            }
            stage.reset().unwrap();
        }
    }
}

/// Reading a prompt at once gives the logits and the keys and values of
/// the reference.
#[test]
fn smollm2_prefill_matches_reference() {
    let _machine = machine();
    let prompt = [3u32, 77, 12, 100, 5, 64, 9, 31];
    let mut g = Graph::new();
    let (logits, keys, values) = smollm2::build_prefill_graph(&mut g, &CONFIG, prompt.len());
    let outputs: Vec<_> = [logits].into_iter().chain(keys).chain(values).collect();
    g.set_outputs(outputs.clone());
    let mut feeds = Feeds::new();
    for (name, data) in weights(&g) {
        feeds.set(&name, &data);
    }
    feeds.set_u32("token_ids", &prompt);
    let want = evaluate(&g, &feeds).unwrap();

    for (device, precision) in placements() {
        let mut stage = stage(&g, &device, precision);
        for (name, data) in weights(&g) {
            stage.set_parameter(&name, &data).unwrap();
        }
        stage.set_input_u32("token_ids", &prompt).unwrap();
        stage.run().unwrap();
        for (index, &output) in outputs.iter().enumerate() {
            let error = error(&stage.output(index).unwrap(), &want[output as usize].data);
            assert!(
                error < tolerance(&device, precision),
                "{stage}: output {index} off by {error}"
            );
        }
    }
}

/// Whisper's encoder, small, matches the reference: its convolutions,
/// layer norms, exact GELU and attention to every row.
///
/// Of 64 positions of 192 values: with 8192 values or fewer to a product,
/// the NPU takes the sum of the product and its bias, and does not end the
/// attention that reads it. See "What the libraries owe" in `PLAN.md`.
#[test]
fn whisper_encoder_matches_reference() {
    let _machine = machine();
    let config = whisper::Config {
        d_model: 192,
        n_heads: 3,
        n_layers: 1,
        ffn_dim: 256,
        n_mels: 16,
        max_source_positions: 64,
        ..whisper::Config::whisper_tiny()
    };
    let mut g = Graph::new();
    let encoded = whisper::build_encoder(&mut g, &config, 1, 128);
    g.set_outputs(vec![encoded]);
    for (device, precision) in placements() {
        let error = compare(&g, &device, precision)[0];
        println!("{device} in {precision}: {error:.1e}");
        assert!(
            error < tolerance(&device, precision),
            "{device} in {precision}: off by {error}"
        );
    }
}

/// Whisper's decoder, small, matches the reference a token at a time: the
/// caches of its attention to the tokens before, its attention to keys
/// and values that another stage made of the audio, and the logits over
/// its embedding. So do the keys and values.
#[test]
fn whisper_decode_matches_reference() {
    const POSITIONS: usize = 64;
    let _machine = machine();
    let config = whisper::Config {
        d_model: 192,
        n_heads: 3,
        ffn_dim: 256,
        n_decoder_layers: 2,
        vocab_size: 128,
        max_target_positions: 16,
        ..whisper::Config::whisper_tiny()
    };

    let mut cross = Graph::new();
    let audio = cross.input("audio", &[POSITIONS, config.d_model]);
    let states = whisper::build_cross_states(&mut cross, &config, audio);
    cross.set_outputs(states.iter().flat_map(|&(k, v)| [k, v]).collect());
    for (device, precision) in placements() {
        let errors = compare(&cross, &device, precision);
        let worst = errors.iter().fold(0f64, |max, &e| max.max(e));
        println!("keys and values on {device} in {precision}: {worst:.1e}");
        assert!(
            worst < tolerance(&device, precision),
            "{device} in {precision}: off by {worst}"
        );
    }

    let mut g = Graph::new();
    let states = whisper::cross_inputs(&mut g, &config, POSITIONS);
    let (logits, k_caches, v_caches) = whisper::build_decode_graph(&mut g, &config, &states);
    g.set_outputs(vec![logits]);
    let caches: Vec<String> = (k_caches.iter().chain(&v_caches))
        .map(|&cache| match g.node(cache).op {
            Op::Parameter { ref name } => name.clone(),
            _ => unreachable!(),
        })
        .collect();
    let writes: Vec<(usize, String)> = (g.nodes().iter())
        .filter(|node| matches!(node.op, Op::CacheWrite))
        .map(|node| match g.node(node.inputs[1]).op {
            Op::Parameter { ref name } => (node.id as usize, name.clone()),
            _ => unreachable!(),
        })
        .collect();
    assert_eq!(writes.len(), caches.len());
    // Keys and values of the audio: any values do.
    let inputs: Vec<(String, Vec<f32>)> = (g.nodes().iter())
        .filter_map(|node| match node.op {
            Op::Input { ref name } if name.starts_with("cross.") => Some(name.clone()),
            _ => None,
        })
        .enumerate()
        .map(|(index, name)| {
            let data = (0..POSITIONS * config.d_model)
                .map(|i| ((i + 31 * index) * 7919 % 2001) as f32 / 1000.0 - 1.0)
                .collect();
            (name, data)
        })
        .collect();
    assert_eq!(inputs.len(), 2 * config.n_decoder_layers);

    let tokens = [3u32, 77, 12, 100, 5];
    let mut feeds = Feeds::new();
    for (name, data) in weights(&g) {
        match caches.contains(&name) {
            true => feeds.set(&name, &vec![0.0; data.len()]),
            false => feeds.set(&name, &data),
        };
    }
    for (name, data) in &inputs {
        feeds.set(name, data);
    }
    let mut want = Vec::new();
    for (pos, &token) in tokens.iter().enumerate() {
        feeds.set_u32("token_ids", &[token]);
        feeds.set_u32("kv_pos", &[pos as u32]);
        let values = evaluate(&g, &feeds).unwrap();
        want.push(values[logits as usize].data.clone());
        for &(write, ref name) in &writes {
            let cache: Vec<f32> = values[write].data.iter().map(|&v| v as f32).collect();
            feeds.set(name, &cache);
        }
    }

    for (device, precision) in placements() {
        let mut stage = stage(&g, &device, precision);
        assert_eq!(stage.caches().len(), caches.len());
        for (name, data) in weights(&g) {
            if !stage.caches().contains(&name) {
                stage.set_parameter(&name, &data).unwrap();
            }
        }
        for (name, data) in &inputs {
            stage.set_input(name, data).unwrap();
        }
        let mut worst = 0f64;
        for (pos, &token) in tokens.iter().enumerate() {
            stage.set_input_u32("token_ids", &[token]).unwrap();
            stage.set_input_u32("kv_pos", &[pos as u32]).unwrap();
            stage.run().unwrap();
            let error = error(&stage.output(0).unwrap(), &want[pos]);
            assert!(
                error < tolerance(&device, precision),
                "{stage}: logits at {pos} off by {error}"
            );
            worst = worst.max(error);
        }
        println!("tokens on {device} in {precision}: {worst:.1e}");
    }
}

/// ResNet and EfficientNet match the reference: their convolutions,
/// depthwise ones included, and pooling.
///
/// EfficientNet has no norm, and with weights that no training made it
/// multiplies what rounding changes: by 1.2e-3 on a GPU in `f32`, and to
/// more than its values on the NPU or in `int8`. There it only has to run.
#[test]
fn convolutions_match_reference() {
    let _machine = machine();
    type Build = fn(&mut Graph, u32) -> u32;
    let builds: [(&str, Build, bool); 2] = [
        ("ResNet", resnet::build_graph, true),
        ("EfficientNet", efficientnet::build_graph, false),
    ];
    for (model, build, stable) in builds {
        let mut g = Graph::new();
        let features = build(&mut g, 1);
        g.set_outputs(vec![features]);
        for (device, precision) in placements() {
            let error = compare(&g, &device, precision)[0];
            println!("{model} on {device} in {precision}: {error:.1e}");
            let tolerance = match (stable, rounds(&device, precision)) {
                (true, _) => tolerance(&device, precision),
                (false, false) => 10.0 * tolerance(&device, precision),
                (false, true) => f64::INFINITY,
            };
            assert!(
                error < tolerance,
                "{model} on {device} in {precision}: off by {error}"
            );
        }
    }
}

/// A parameter that is an output reads back as it was stored, whatever
/// else reads it: a product would have it stored transposed.
#[test]
fn parameters_that_are_outputs_read_as_stored() {
    let _machine = machine();
    let mut g = Graph::new();
    let x = g.input("x", &[1, 2]);
    let w = g.parameter("w", &[2, 3]);
    let y = g.matmul(x, w);
    g.set_outputs(vec![y, w]);
    let weights = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    for (device, precision) in placements() {
        let mut stage = stage(&g, &device, precision);
        stage.set_parameter("w", &weights).unwrap();
        stage.set_input("x", &[1.0, 1.0]).unwrap();
        stage.run().unwrap();
        let place = format!("{device} in {precision}");
        assert_eq!(stage.output(0).unwrap(), [5.0, 7.0, 9.0], "{place}");
        assert_eq!(stage.output(1).unwrap(), weights, "{place}");
    }
}
