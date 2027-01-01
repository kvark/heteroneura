//! A graph on several devices at once: who takes which input, and that
//! every input gets the result of the model.

mod common;

use std::time::Duration;

use common::{error, machine, tolerance, weights};
use heteroneura::{Deal, Device, Error, Graph, Replicas, StageOptions};
use meganeura::reference::{Feeds, evaluate};

const ROWS: usize = 16;
const WIDTH: usize = 128;

/// `y = relu(x * w) * v`.
fn graph() -> Graph {
    let mut g = Graph::new();
    let x = g.input("x", &[ROWS, WIDTH]);
    let w = g.parameter("w", &[WIDTH, WIDTH]);
    let v = g.parameter("v", &[WIDTH, WIDTH]);
    let h = g.matmul(x, w);
    let h = g.relu(h);
    let y = g.matmul(h, v);
    g.set_outputs(vec![y]);
    g
}

fn input(seed: usize) -> Vec<f32> {
    (0..ROWS * WIDTH)
        .map(|i| ((i + 31 * seed) * 7919 % 2001) as f32 / 1000.0 - 1.0)
        .collect()
}

fn reference(x: &[f32]) -> Vec<f64> {
    let g = graph();
    let mut feeds = Feeds::new();
    for (name, data) in weights(&g) {
        feeds.set(&name, &data);
    }
    feeds.set("x", x);
    let values = evaluate(&g, &feeds).unwrap();
    values[g.outputs()[0] as usize].data.clone()
}

/// The graph on each of `devices`, with its weights.
fn replicas(devices: &[Device]) -> Replicas {
    let on: Vec<_> = (devices.iter())
        .map(|device| (device.clone(), StageOptions::default()))
        .collect();
    let g = graph();
    let mut replicas = Replicas::new("model", &g, &on).unwrap_or_else(|error| panic!("{error}"));
    for (name, data) in weights(&g) {
        replicas.set_parameter(&name, &data).unwrap();
    }
    replicas
}

/// Every output is the model's for its input, as far as the replica that
/// ran it computes.
fn check(replicas: &Replicas, items: &[Vec<f32>], dealt: &heteroneura::Dealt) {
    assert_eq!(dealt.outputs.len(), items.len());
    for (index, item) in items.iter().enumerate() {
        let stage = &replicas.stages()[dealt.replicas[index]];
        let off = error(&dealt.outputs[index], &reference(item));
        let most = tolerance(stage.device(), stage.precision());
        assert!(off < most, "input {index} on {stage}: off by {off}");
    }
}

/// Shares give every input to the same replica in every run, each replica
/// its share of every stretch of inputs, and two runs the same values.
#[test]
fn shares_deal_the_same_every_run() {
    let _machine = machine();
    let devices: Vec<Device> = heteroneura::devices().iter().cloned().collect();
    let mut replicas = replicas(&devices);
    let items: Vec<Vec<f32>> = (0..24).map(input).collect();
    let items_ref: Vec<&[f32]> = items.iter().map(Vec::as_slice).collect();
    // The first replica takes 3 of every stretch, the others 1 each.
    let mut shares = vec![1; devices.len()];
    shares[0] = 3;
    let total: usize = shares.iter().sum();
    let deal = Deal::Shares(shares.clone());

    let first = replicas.run("x", &items_ref, &deal).unwrap();
    check(&replicas, &items, &first);
    for stretch in first.replicas.chunks_exact(total) {
        for (replica, &share) in shares.iter().enumerate() {
            assert_eq!(stretch.iter().filter(|&&r| r == replica).count(), share);
        }
    }
    let second = replicas.run("x", &items_ref, &deal).unwrap();
    assert_eq!(first.replicas, second.replicas);
    assert_eq!(first.outputs, second.outputs);
}

/// Shares spread a replica's inputs evenly, and a share of none is no
/// input at all.
#[test]
fn shares_are_spread() {
    let _machine = machine();
    let cpu = heteroneura::devices().cpu();
    let mut replicas = replicas(&[cpu.clone(), cpu.clone(), cpu]);
    let items: Vec<Vec<f32>> = (0..7).map(input).collect();
    let items_ref: Vec<&[f32]> = items.iter().map(Vec::as_slice).collect();
    let dealt = (replicas.run("x", &items_ref, &Deal::Shares(vec![2, 1, 0]))).unwrap();
    assert_eq!(dealt.replicas, [0, 1, 0, 0, 1, 0, 0]);
    check(&replicas, &items, &dealt);
    let dealt = (replicas.run("x", &items_ref, &Deal::Shares(vec![0, 0, 5]))).unwrap();
    assert_eq!(dealt.replicas, [2; 7]);
    let none = replicas.run("x", &[], &Deal::FirstFree).unwrap();
    assert!(none.outputs.is_empty() && none.replicas.is_empty());
}

/// Replicas that take inputs as they get free run every input once, each
/// with the result of the model.
#[test]
fn the_first_free_takes_the_next() {
    let _machine = machine();
    let devices: Vec<Device> = heteroneura::devices().iter().cloned().collect();
    let mut replicas = replicas(&devices);
    let items: Vec<Vec<f32>> = (0..40).map(input).collect();
    let items_ref: Vec<&[f32]> = items.iter().map(Vec::as_slice).collect();
    let dealt = replicas.run("x", &items_ref, &Deal::FirstFree).unwrap();
    check(&replicas, &items, &dealt);
    assert!(dealt.replicas.iter().all(|&r| r < devices.len()));
}

/// The counts of runs at once are shares: every replica has some, and a
/// run dealt by them gives every input its result.
#[test]
fn rates_are_shares() {
    let _machine = machine();
    let devices: Vec<Device> = heteroneura::devices().iter().cloned().collect();
    let mut replicas = replicas(&devices);
    let rates = (replicas.rates("x", &input(0), Duration::from_millis(200))).unwrap();
    println!("{replicas}{rates:?}");
    assert_eq!(rates.len(), devices.len());
    assert!(rates.iter().all(|&rate| rate > 0));
    let items: Vec<Vec<f32>> = (0..16).map(input).collect();
    let items_ref: Vec<&[f32]> = items.iter().map(Vec::as_slice).collect();
    let dealt = replicas.run("x", &items_ref, &Deal::Shares(rates)).unwrap();
    check(&replicas, &items, &dealt);
}

/// Shares that are not of the replicas, and inputs that are not of the
/// graph, are errors, and so is a device that does not take the graph.
#[test]
fn replicas_that_do_not_hold_are_errors() {
    let _machine = machine();
    let devices = heteroneura::devices();
    let cpu = devices.cpu();
    let mut replicas = replicas(&[cpu.clone(), cpu.clone()]);
    let item = input(0);
    for shares in [vec![1], vec![1, 1, 1], vec![0, 0]] {
        match replicas.run("x", &[&item], &Deal::Shares(shares)) {
            Err(Error::Plan { reason }) => assert!(reason.contains("2 replicas"), "{reason}"),
            other => panic!("{:?}", other.map(|dealt| dealt.replicas)),
        }
    }
    for deal in [Deal::Shares(vec![1, 1]), Deal::FirstFree] {
        match replicas.run("z", &[&item, &item], &deal) {
            Err(Error::Binding { stage, .. }) => assert!(stage.starts_with("model.")),
            other => panic!("{:?}", other.map(|dealt| dealt.replicas)),
        }
        match replicas.run("x", &[&item, &item[1..]], &deal) {
            Err(Error::Binding { .. }) => {}
            other => panic!("{:?}", other.map(|dealt| dealt.replicas)),
        }
    }

    let f16 = StageOptions {
        precision: Some(heteroneura::Precision::F16),
        strict: false,
    };
    let on = [(cpu.clone(), StageOptions::default()), (cpu, f16)];
    match Replicas::new("model", &graph(), &on) {
        Err(Error::Precision { stage, .. }) => assert_eq!(stage, "model.1"),
        Err(other) => panic!("{other}"),
        Ok(_) => panic!("the CPU computed in f16"),
    }

    // No device, and a graph whose runs depend on those before.
    match Replicas::new("model", &graph(), &[]) {
        Err(Error::Plan { reason }) => assert!(reason.contains("no device"), "{reason}"),
        Err(other) => panic!("{other}"),
        Ok(_) => panic!("replicas on no device"),
    }
    let mut cached = Graph::new();
    let x = cached.input("x", &[1, WIDTH]);
    let position = cached.input_u32("position", &[1]);
    let cache = cached.parameter("cache", &[4, WIDTH]);
    let written = cached.cache_write(x, cache, position);
    cached.set_outputs(vec![written]);
    match Replicas::new(
        "model",
        &cached,
        &[(devices.cpu(), StageOptions::default())],
    ) {
        Err(Error::Plan { reason }) => assert!(reason.contains("'cache'"), "{reason}"),
        Err(other) => panic!("{other}"),
        Ok(_) => panic!("replicas of a graph with a cache"),
    }
}
