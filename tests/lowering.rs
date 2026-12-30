//! Graphs lower to the operations of `npu` with no device in sight.

use heteroneura::Graph;
use meganeura::models::{efficientnet, resnet, sd_unet, smollm2, smolvla, smolvlm2, whisper};

/// The inference graph of every model of Meganeura lowers.
#[test]
fn models_lower() {
    type Build = fn(&mut Graph);
    let builds: [(&str, Build); 8] = [
        ("SmolLM2", |g| {
            let config = smollm2::Config::smollm2_135m();
            smollm2::build_prefill_graph(g, &config, 8);
        }),
        ("SmolLM2 decoding", |g| {
            let config = smollm2::Config::smollm2_135m();
            smollm2::build_decode_graph(g, &config, 64);
        }),
        ("SmolVLM2", |g| {
            smolvlm2::build_graph(g, &smolvlm2::Config::smolvlm2_500m(), 8);
        }),
        ("Whisper", |g| {
            whisper::build_encoder(g, &whisper::Config::whisper_tiny(), 1, 200);
        }),
        ("ResNet", |g| {
            resnet::build_graph(g, 1);
        }),
        ("EfficientNet", |g| {
            efficientnet::build_graph(g, 1);
        }),
        ("SD UNet", |g| {
            sd_unet::build_unet(g, &sd_unet::Config::tiny());
        }),
        ("SmolVLA", |g| {
            smolvla::build_action_expert(g, &smolvla::Config::small_test(), 8, 16);
        }),
    ];
    for (model, build) in builds {
        let mut g = Graph::new();
        build(&mut g);
        if let Err(operations) = heteroneura::lowers(&g) {
            panic!("{model}: no operation for {}", operations.join(", "));
        }
    }
}

/// An operation `npu` has none for is named, with its shape.
#[test]
fn missing_operations_are_named() {
    let mut g = Graph::new();
    let x = g.input("x", &[4, 8]);
    let top = g.top_k(x, 2);
    g.set_outputs(vec![top]);
    let operations = heteroneura::lowers(&g).unwrap_err();
    assert_eq!(operations.len(), 1, "{operations:?}");
    assert!(operations[0].starts_with("TopK"), "{operations:?}");
}
