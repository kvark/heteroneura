//! Stages at once: each job alone on its device, then several together,
//! each on a thread of its own for as long as the others run. What a
//! device loses when the others work is what they share: the memory bus,
//! the cores that feed a GPU, the power of the package.
//!
//! Usage: at_once [--seconds S] <SmolLM2-135M dir> <whisper-tiny dir> [job ...]
//!
//! A job is `token@DEVICE:PRECISION`, SmolLM2-135M decoding a token, or
//! `encoder@DEVICE:PRECISION`, the encoder of Whisper-tiny over 30 seconds
//! of audio. Without jobs: a token on the GPU in `f16`, on the NPU and on
//! the CPU in `int8`, and the encoder on the GPU in `f32`. Every group of
//! two or more of the jobs runs together, then the jobs of tokens in step,
//! as stages of one plan.
//!
//! Between any two of these the jobs of the NPU run once more, untimed,
//! and none lasts 4 seconds: the driver suspends an NPU that idles for 5,
//! and a session of `npu` does not run again after that.

mod support;

use std::{
    path::PathBuf,
    sync::Barrier,
    time::{Duration, Instant},
};

use heteroneura::{DeviceKind, Error, Pipeline, Plan, Precision, StageId, StageOptions};

/// Rows of the caches of the decoder.
const CONTEXT: usize = 1024;
/// Positions that decoding goes around, so that a token costs the same
/// from the first second to the last.
const POSITIONS: u32 = 64;
const FRAMES: u32 = 3000;

#[derive(Clone, Copy, PartialEq)]
enum Work {
    Token,
    Encoder,
}

/// A stage of its own plan, and the runs it has done.
struct Job {
    label: String,
    work: Work,
    npu: bool,
    pipeline: Pipeline,
    stage: StageId,
    runs: u32,
}

impl Job {
    /// One run: a token at the next position, or the audio again.
    fn run(&mut self) -> Result<(), Error> {
        if self.work == Work::Token {
            let stage = self.pipeline.stage_mut(self.stage);
            stage.set_input_u32("token_ids", &[504 + self.runs % 100])?;
            stage.set_input_u32("kv_pos", &[self.runs % POSITIONS])?;
        }
        self.runs += 1;
        self.pipeline.run()
    }

    /// Runs for `time` from when `start` lets go: the milliseconds of a
    /// run.
    fn run_for(&mut self, time: Duration, start: &Barrier) -> f64 {
        start.wait();
        let begin = Instant::now();
        let mut runs = 0;
        while begin.elapsed() < time {
            self.run().unwrap_or_else(|error| panic!("{error}"));
            runs += 1;
        }
        begin.elapsed().as_secs_f64() * 1e3 / f64::from(runs)
    }
}

/// Runs the jobs of the NPU once, so that it is not suspended under them.
fn keep_awake(jobs: &mut [Job]) -> Result<(), Error> {
    (jobs.iter_mut().filter(|job| job.npu)).try_for_each(Job::run)
}

fn main() -> Result<(), Error> {
    env_logger::init();
    let mut args = std::env::args().skip(1).peekable();
    let mut seconds = 3.5;
    if args.next_if(|a| a == "--seconds").is_some() {
        seconds = args.next().and_then(|n| n.parse().ok()).expect("seconds");
    }
    assert!(
        seconds < 4.0,
        "the NPU is suspended after 5 seconds without work"
    );
    let time = Duration::from_secs_f64(seconds);
    let smollm2 = PathBuf::from(args.next().expect("SmolLM2-135M directory"));
    let whisper = PathBuf::from(args.next().expect("whisper-tiny directory"));
    let mut names: Vec<String> = args.collect();
    if names.is_empty() {
        let default = [
            "token@gpu0:f16",
            "token@npu:int8",
            "token@cpu:int8",
            "encoder@gpu0:f32",
        ];
        names = default.map(String::from).to_vec();
    }

    let devices = heteroneura::devices();
    print!("{devices}");
    let decoder = support::smollm2_decode(CONTEXT);
    let decoder_weights = support::smollm2_weights(&decoder, &smollm2);
    let encoder = support::whisper_encoder(FRAMES);
    let encoder_weights = support::whisper_weights(&encoder, &whisper);
    let mel = support::mel(80 * FRAMES as usize);

    // What a job is, read from its name: an error if the machine lacks the
    // device, and nothing else is taken for it.
    let parse = |name: &str| -> Result<(Work, heteroneura::Device, Precision), Error> {
        let (work, place) = name.split_once('@').expect("WORK@DEVICE:PRECISION");
        let (device, precision) = place.split_once(':').expect("WORK@DEVICE:PRECISION");
        let work = match work {
            "token" => Work::Token,
            "encoder" => Work::Encoder,
            _ => panic!("no work '{work}': token or encoder"),
        };
        let precision: Precision = precision.parse().unwrap_or_else(|error| panic!("{error}"));
        Ok((work, devices.get(device)?, precision))
    };

    let mut jobs = Vec::new();
    for name in &names {
        let (work, device, precision) = parse(name)?;
        let options = StageOptions {
            precision: Some(precision),
            ..Default::default()
        };
        let (graph, weights) = match work {
            Work::Token => (support::smollm2_decode(CONTEXT), &decoder_weights),
            Work::Encoder => (support::whisper_encoder(FRAMES), &encoder_weights),
        };
        let mut plan = Plan::new();
        let stage = plan.stage_with(name, graph, &device, options);
        let mut pipeline = plan.build()?;
        support::store(pipeline.stage_mut(stage), weights)?;
        if work == Work::Encoder {
            pipeline.stage_mut(stage).set_input("mel", &mel)?;
        }
        let mut job = Job {
            label: name.clone(),
            work,
            npu: device.kind() == DeviceKind::Npu,
            pipeline,
            stage,
            runs: 0,
        };
        // What the device compiles late is not timed.
        job.run()?;
        jobs.push(job);
    }

    // Each alone.
    println!("\n{:<20} {:>9}", "alone", "ms a run");
    let mut alone = Vec::new();
    for index in 0..jobs.len() {
        keep_awake(&mut jobs)?;
        let job = &mut jobs[index];
        let ms = job.run_for(time, &Barrier::new(1));
        println!("{:<20} {ms:>9.2}", job.label);
        alone.push(ms);
    }

    // Every group of two or more, together.
    let count = jobs.len();
    let mut groups: Vec<u32> = (1..1u32 << count).filter(|g| g.count_ones() >= 2).collect();
    groups.sort_by_key(|g| g.count_ones());
    for group in groups {
        let members: Vec<usize> = (0..count).filter(|&job| group >> job & 1 == 1).collect();
        keep_awake(&mut jobs)?;
        let start = Barrier::new(members.len());
        let times: Vec<(usize, f64)> = std::thread::scope(|scope| {
            let threads: Vec<_> = (jobs.iter_mut().enumerate())
                .filter(|&(index, _)| members.contains(&index))
                .map(|(index, job)| {
                    let start = &start;
                    scope.spawn(move || (index, job.run_for(time, start)))
                })
                .collect();
            threads.into_iter().map(|t| t.join().unwrap()).collect()
        });
        println!("\n{:<20} {:>9} {:>9}", "together", "ms a run", "of alone");
        let (mut rate, mut best) = (0.0, 0f64);
        for &(index, ms) in &times {
            println!(
                "{:<20} {ms:>9.2} {:>8.2}x",
                jobs[index].label,
                ms / alone[index]
            );
            if jobs[index].work == Work::Token {
                rate += 1e3 / ms;
                best = best.max(1e3 / alone[index]);
            }
        }
        let tokens = times
            .iter()
            .filter(|&&(index, _)| jobs[index].work == Work::Token);
        if tokens.count() >= 2 {
            println!(
                "{rate:.0} tokens/s together, {:.2}x the best of them alone ({best:.0})",
                rate / best
            );
        }
    }

    // The jobs of tokens in step: stages of one plan, a token on each for
    // every run of the plan.
    let tokens: Vec<&String> = names.iter().filter(|n| n.starts_with("token@")).collect();
    if tokens.len() >= 2 {
        drop(jobs);
        let mut plan = Plan::new();
        let mut stages = Vec::new();
        for name in &tokens {
            let (_, device, precision) = parse(name)?;
            let options = StageOptions {
                precision: Some(precision),
                ..Default::default()
            };
            stages.push(plan.stage_with(name, support::smollm2_decode(CONTEXT), &device, options));
        }
        let mut pipeline = plan.build()?;
        for &stage in &stages {
            support::store(pipeline.stage_mut(stage), &decoder_weights)?;
        }
        println!("\nin step, as one plan:\n{pipeline}");
        let begin = Instant::now();
        let mut runs = 0u32;
        while begin.elapsed() < time {
            for &stage in &stages {
                let stage = pipeline.stage_mut(stage);
                stage.set_input_u32("token_ids", &[504 + runs % 100])?;
                stage.set_input_u32("kv_pos", &[runs % POSITIONS])?;
            }
            pipeline.run()?;
            runs += 1;
        }
        let ms = begin.elapsed().as_secs_f64() * 1e3 / f64::from(runs);
        println!(
            "{ms:.2} ms a run of the plan, {:.0} tokens/s over {} stages",
            1e3 / ms * tokens.len() as f64,
            tokens.len()
        );
    }
    Ok(())
}
