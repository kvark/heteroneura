# heteroneura

Inference across the devices of one machine: its GPUs, each through a
[Meganeura](https://github.com/kvark/meganeura) session, its NPU through
[npu](https://github.com/kvark/npu), and its CPU.

A model is a Meganeura `Graph`, cut into stages where it has seams. Every
stage names the device it runs on and the precision it computes in, and
stays there:

```rust
use heteroneura::Plan;

let devices = heteroneura::devices();
print!("{devices}");                      // gpu0, npu, cpu, and what is missing

let mut plan = Plan::new();
let encoder = plan.stage("encoder", encoder_graph, &devices.gpu(0)?);
let decoder = plan.stage("decoder", decoder_graph, &devices.npu()?);
plan.connect(encoder.output(0), decoder.input("audio"));
print!("{plan}");                         // every stage and its device

let mut pipeline = plan.build()?;         // an error names the stage
pipeline.stage_mut(encoder).set_input("mel", &mel)?;
pipeline.run()?;                          // the encoder, then the decoder
pipeline.run_again(&[decoder])?;          // the decoder again, a token on
let logits = pipeline.stage_mut(decoder).output(0)?;
```

- **Nothing is chosen for you.** A device that is missing, a precision or
  an operation it does not have, a run it fails: each is an error with the
  stage and the reason. No stage moves to another device.
- **Precision belongs to the plan.** The NPU computes in `bf16` or `int8`,
  a GPU in `f32` or `f16`, the CPU in `f32`, `bf16` or `int8`. Results
  depend on it, and two runs of one plan give the same result.
- **Stages overlap.** Those that read nothing of each other run at once,
  each on its own device, and threads may run parts of a pipeline at
  their own rates: an encoder on the next piece of audio while a decoder
  is on the tokens of this one.
- **Replicas.** One graph on several devices, with inputs dealt between
  them by measured shares: an input has the same device in every run.
- **Measured, not estimated.** `Plan::measure` times a plan under every
  placement its stages are offered, and the placement it finds is a text
  file: that file is what runs afterwards, on the machine it names.

[PLAN.md](PLAN.md) has the design, the milestones, what was measured, and
what Meganeura and npu still owe.

## Building

Meganeura and npu are fetched by revision, as `Cargo.toml` pins them:
Meganeura's main branch, and the head of npu's PR #66 until what
heteroneura needs of npu is merged.

```sh
cargo test                                    # every device of this machine
cargo run --release --example devices
cargo run --release --example smollm2 -- --device npu --precision int8 \
    ~/models/SmolLM2-135M "The capital of France is"
cargo run --release --example placements -- ~/models/SmolLM2-135M ~/models/whisper-tiny
cargo run --release --example at_once -- ~/models/SmolLM2-135M ~/models/whisper-tiny
cargo run --release --example link -- ~/models/whisper-tiny
cargo run --release --example measure -- --save plan.txt ~/models/SmolLM2-135M ~/models/whisper-tiny
cargo run --release --example measure -- --load plan.txt ~/models/SmolLM2-135M ~/models/whisper-tiny
cargo run --release --example measure -- --prefix 512 --error 0.01 ~/models/SmolLM2-135M ~/models/whisper-tiny
cargo run --release --example handoff -- ~/models/SmolLM2-135M gpu0:f16 npu:int8 cpu:int8
cargo run --release --example replicas -- ~/models/whisper-tiny gpu0:f16 npu:bf16
cargo run --release --example replicas -- resnet50 gpu0:f16 gpu1:f32
cargo run --release --example whisper -- ~/models/whisper-tiny speech.wav decoder@cpu:int8
cargo run --release --example whisper -- --measure ~/models/whisper-tiny speech.wav
cargo run --release --example whisper -- --stream 8 ~/models/whisper-tiny speech.wav decoder@cpu:int8
```

The model directories hold `model.safetensors` (and `tokenizer.json` for
`smollm2` and `whisper`, which reads `config.json` too) of
`HuggingFaceTB/SmolLM2-135M` and `openai/whisper-tiny`. `whisper`
transcribes a WAV file of 16-bit PCM at 16 kHz, with its encoder and its
decoder on the devices written after them.
