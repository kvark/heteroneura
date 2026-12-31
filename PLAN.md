# Plan

Written 2026-12-29. Milestone 1 is done and measured, milestone 2 but for
its two pairs of models, and milestones 4 and 5, all on 2026-12-30; the
first of the pairs, Whisper, on 2026-12-31. Every number says where it
comes from and whether it was measured.

## What this is

heteroneura runs inference across the devices of one machine: several GPUs
(a [Meganeura](https://github.com/kvark/meganeura) session on each), an NPU
(through [npu](https://github.com/kvark/npu)) and the CPU.

The two libraries below it each do one thing. Meganeura compiles a graph
for one GPU context. npu runs a graph on one NPU, and as of its PRs #65 and
#66 it no longer chooses between devices: it has no cost model, and a
session asked of an NPU is an error when there is none. Everything that
knows about two devices lives here.

## Rules

1. **A plan is explicit.** Every stage names its device. The plan can be
   printed and saved, and a run follows it exactly.
2. **No silent switch.** A device that is missing, or that refuses a stage,
   is an error naming the stage and the reason. Nothing moves to another
   device at run time.
3. **Measured, never estimated.** Where heteroneura chooses a device, it
   has timed the stage on each candidate on this machine. npu's estimates
   were removed for being fragile; they do not come back here.
4. **Precision belongs to the plan.** The NPU computes in `bf16` or `int8`,
   a GPU in `f16` or `f32`, so results depend on placement. Two runs of one
   plan give the same result.
5. **Mechanisms below, policy here.** A change to Meganeura or npu for this
   project adds a mechanism (a query, a handle, a split call), never a
   choice between devices.

## Where it pays

| Grain | Verdict | Why |
|---|---|---|
| Whole models or stages on a device each, running at once | First | No cuts inside a model; the devices overlap in time |
| Batches or replicas split across devices | Second, and only between devices of like speed | Measured in milestone 4: beside a device many times faster, a replica costs more than it adds |
| Layers split across GPUs | For capacity only | Fits a model larger than one GPU's memory; not faster |
| A device per operation inside one graph | Not planned | This is the cost model npu removed |

Two limits to keep in mind:

- **One memory bus.** On an APU the CPU, the integrated GPU and the NPU
  read weights over the same memory, so work bound by bandwidth, such as
  decoding one token of a language model, does not add up in full across
  them. Measured in milestone 2: the NPU and the CPU decoding at once give
  1.61 times the tokens of the better of them alone, the GPU and the NPU
  1.34 times, and all three no more than two do.
- **Crossing costs.** Each NPU segment costs about 0.16 ms on XDNA
  (measured, npu `PLAN.md` section 1), and a GPU submission has its own.
  Stages have to be large against that.
- **A chain is not at once.** An encoder and its decoder follow each
  other: on two devices they overlap only over a stream, the encoder on
  the next piece while the decoder is on this one. Measured with Whisper
  in milestone 2: for one transcript the fastest device for every stage
  wins, and over a stream the pair is 3% to 5% ahead of it.

### Why the CPU is a device

It has no dispatch and no transfer, so it wins small steps bound by
latency. From npu's `PLAN.md` section 7 (measured, Ryzen 7 7840HS, `int8`
unless noted):

| Step | NPU | CPU |
|---|---|---|
| SmolLM2-135M, one token | 6.8 ms | 6.4 ms |
| SmolLM2-135M, prompt of 5 tokens | 32 ms | 19 ms |
| SmolLM2-135M, prompt of 561 tokens | 250 ms | 546 ms |
| Whisper base encoder, 1500 frames, `bf16` | 260 ms | 462 ms |
| Whisper base decoder, one token | 9.9 ms | 5.3 ms |

What npu gave up by removing its cost model is the first thing to win back
here (measured with the inferena runner on the same machine, medians of 5,
before and after npu #65):

| Run | With estimates | NPU takes all it can |
|---|---|---|
| SmolLM2-135M, one token | 11.0 ms | 14.9 ms |
| SmolVLA, latency run | 9.2 ms | 18.4 ms |
| ResNet-50, 4 images | 157.4 ms | 167.5 ms |

## Architecture

```
            model code, loaders          (Meganeura's `Graph`)
                     |
   +-----------------v------------------+
   | heteroneura                        |
   |   plan:     stages -> devices      |
   |   lowering: Graph -> npu's graph   |
   |   executor: submit, wait, order    |
   |   memory:   shared, or copied      |
   +-----+-------------+-----------+----+
         |             |           |
   Meganeura       npu session   npu CPU session
   session per     (the NPU)     (`Session::new_cpu`)
   GPU context
```

- **One front-end IR: Meganeura's `Graph`.** It has the models, the
  loaders and the rewrites. heteroneura adds no IR of its own.
- **The lowering to npu is here** (`src/lower.rs`), moved from the `npu`
  branch of Meganeura and ported to its unified `Op::MatMul`, so that
  Meganeura stays a GPU library the way npu stays an NPU library. It reads
  public `Graph` types and one call that was private,
  `Graph::decompose_where`: see what the libraries owe.
- **A stage** is a subgraph with named inputs, outputs and states, compiled
  for one device. Stages are cut where a model already has seams: encoder
  and decoder, vision and action, prompt and decode.
- **A device** is a small internal trait (`Engine` in `src/engine.rs`)
  with a Meganeura `Session` on the `Arc<blade_graphics::Context>` of its
  GPU, and an npu session of the NPU or of the CPU. It compiles a stage,
  submits a run, waits for it, and from milestone 3 imports or exports the
  memory of its values. A GPU has one context, made by its first stage and
  shared by the others.
- **The executor** (`src/plan.rs`) runs a plan as a graph of stages: each
  stage of a run has a thread, which waits for the stages it reads from,
  takes its device, runs, and copies out what other stages read. Stages
  that read nothing of each other overlap. A device runs one stage at a
  time, in the order they ask, and a run can be of some stages only
  (`run_only`): a decoder runs for each token over what an encoder wrote
  once. Threads may run parts of a pipeline at once, each at its own
  rate; a stage that another thread feeds goes on over what it read
  before with `run_again`, and takes what is new in its next `run_only`.
- **Memory between stages** is shared where both devices reach it, and
  copied through the host where they do not. Shared today: npu's
  `Session::export` gives its pool as a DMA-BUF, which RADV imported on a
  Radeon 780M with results 4e-6 from the CPU's (measured, npu `PLAN.md`
  section 6).
- **State stays with its stage.** A cache written on one device is read on
  that device. Moving it is milestone 6.

### What the API looks like

A stage alone, as milestone 1 settled it:

```rust
let devices = heteroneura::devices();         // GPUs, the NPU, the CPU
print!("{devices}");                          // gpu0, gpu1, npu, cpu
let npu = devices.npu()?;                     // an error where there is none
let options = StageOptions { precision: Some(Precision::Int8), strict: false };
let mut encoder = Stage::new("encoder", &encoder_graph, &npu, options)?;
println!("{encoder}");                        // its device, its precision,
                                              // what the NPU leaves to the CPU
encoder.set_parameter(name, &values)?;        // rounded to the precision
encoder.set_input("mel", &mel)?;
encoder.submit()?;                            // returns early on a GPU
encoder.wait()?;
let encoded = encoder.output(0)?;
```

And a plan of stages, from milestone 2:

```rust
let mut plan = Plan::new();
let encoder = plan.stage("encoder", encoder_graph, &devices.gpu(0)?);
let decoder = plan.stage_with("decoder", decoder_graph, &npu, options);
plan.connect(encoder.output(0), decoder.input("audio"));
print!("{plan}");                             // every stage, its device and
                                              // precision, every connection
let mut pipeline = plan.build()?;             // an error names the stage
pipeline.stage_mut(encoder).set_input("mel", &mel)?;
pipeline.run()?;                              // both, the decoder second
pipeline.run_again(&[decoder])?;              // the next token, over the
                                              // audio it has
let logits = pipeline.stage_mut(decoder).output(0)?;

// Over a stream, in another thread: the next piece of audio, which the
// decoder takes when it is run with `run_only`.
pipeline.lock(encoder).set_input("mel", &next)?;
pipeline.run_only(&[encoder])?;
```

And the placement of a plan, measured once and saved, from milestone 5:

```rust
plan.candidate(decoder, &devices.cpu(), options);   // where else it may run
let measured = plan.measure(20, prepare, |pipeline| pipeline.run())?;
std::fs::write("plan.txt", measured.to_string())?;  // the fastest placement,
                                                    // and every time measured

let placement: Placement = std::fs::read_to_string("plan.txt")?.parse()?;
plan.place(&placement, &devices)?;                  // an error on a machine
let mut pipeline = plan.build()?;                   // with other devices
```

And one graph on several devices, with inputs dealt between them, from
milestone 4:

```rust
let on = [(devices.gpu(0)?, f16), (devices.gpu(1)?, f16)];
let mut replicas = Replicas::new("encoder", &graph, &on)?;
replicas.set_parameter("w", &w)?;                   // in every replica
let shares = replicas.rates("mel", &mel, seconds)?; // runs of each, at once
let dealt = replicas.run("mel", &stretches, &Deal::Shares(shares))?;
dealt.outputs[7];                                   // of input 7, which ran
dealt.replicas[7];                                  // on this replica
```

A device computes in the precisions it lists, the first by default: a GPU
in `f32` or `f16`, the NPU in `bf16` or `int8`, the CPU in `f32`, `bf16` or
`int8`. Any other is an error, as is an operation the device has none of,
a strict stage of the NPU that would leave an operation to the CPU, and a
name or a size that the graph does not have.

## What the libraries owe

Mechanisms only, each a small PR to its library.

| Library | Mechanism | State |
|---|---|---|
| npu | Which operations the NPU would take, before a session exists | Missing: `cpu_operations()` needs a built session |
| npu | Submit and wait as separate calls | Missing: `run` blocks |
| npu | Import memory for states and inputs, next to `export` | Missing |
| npu | Its PRs #57, #65 and #66 merged | Open; heteroneura builds on the branch of #66 |
| npu | A session that runs again after the NPU was suspended | Missing, a bug: npu's issue #68, see below |
| Meganeura | `Graph::decompose_where` public, for the lowering | Its PR #484, open; heteroneura builds on its branch `decompose-where` |
| Meganeura | A session on a chosen GPU, by context | There: `SessionConfig::gpu` |
| Meganeura | Submit and wait as separate calls | There: `step` and `wait` |
| Meganeura | A wait that returns the failure of the device | Missing: `wait` logs it, `wait_checked` is private |
| Meganeura | An error from building a session, not a panic | Missing: heteroneura catches the panic to name the stage |
| Meganeura | Its GPUs listed without a second pin of Blade | Missing: heteroneura pins the revision of Blade that Meganeura does, to call `Context::enumerate` |
| Meganeura | Whisper's decoder as a graph, beside its encoder | Written, with the mel front end, on the branch `whisper-decoder` of the checkout beside this one, over that of #484: not yet a PR |
| npu | Kernels for what a decoder does to one row | Missing: of Whisper's decoder the NPU leaves to the CPU every sum with a bias, every GELU, both attentions and the logits, and a token takes 3 times what the CPU alone needs |
| Meganeura | What joins SmolVLA's vision to its action expert, as graphs | Missing: the expert reads keys and values that no graph writes, and the pixel shuffle after the vision encoder is the host's |
| Meganeura | External buffers bound to a slot | There: `bind_external_buffer`, a whole import a slot |
| Meganeura | External buffers bound at offsets of one import | Missing (npu `PLAN.md` section 6, item 1) |
| Meganeura | Choosing a GPU by API | There: `init_gpu_context_with(GpuOptions { device_id, .. })`, over `blade_graphics::Context::enumerate` |

Two bugs found on the way, npu's to fix (measured 2026-12-30, XDNA of a
7840HS, Linux 7.0, `amdxdna` 0.7.0). Both end in "the NPU did not end its
work in 10s", which heteroneura passes on as the error of the stage's run:

- **A session does not outlive a suspend of the NPU** (npu's issue #68, on
  its main too). The driver suspends the NPU after 5 seconds without work
  (`power/autosuspend_delay_ms`). A session that has run and then idles
  for longer never runs again, however often it is asked. The suspend
  takes what npu's setup wrote to the array, and npu still believes the
  array holds it: with the setup sent before every run, as an experiment,
  the session runs again, 130 ms late. A session that never ran before the
  suspend runs after it. Until this is fixed a stage of the NPU has to be
  run every few seconds or built again: the `at_once` example does the
  first between its parts, and `Plan::measure` builds every placement
  anew.
- **Attention after a small sum** (npu's issue #69, on the branch of its
  PR #65 only). A graph in which the NPU takes the sum of a product and a
  bias broadcast by the CPU, of 8192 values or fewer, and full attention
  reads that sum, does not end. Without the bias it runs, and so does the
  graph with more values, where the sum stays on the CPU, as it does at
  every size on npu's main. Whisper's encoder hits it below 64 positions
  of 192 values; Whisper-tiny at its real size does not.

Until npu can say what its NPU takes before a session exists, heteroneura
builds the session and reads `cpu_operations()`. A stage of the NPU that
leaves operations to the CPU shows them in the printed plan; a strict plan
makes them an error.

## Milestones

Each ends with a measurement against every device alone, on the Ryzen 7
7840HS first (XDNA, Radeon 780M, 8 cores).

1. **A graph on a named device.** Done 2026-12-30. `devices()`, `Stage`,
   the engines of the three kinds of device, and the lowering moved from
   Meganeura's `npu` branch. A missing device, precision or operation is an
   error. Measured below.
2. **Stages at once.** `Plan`, the executor and the copies through the
   host are done and measured below, 2026-12-30, with the test of the
   memory bus. The first of its two pairs of models is done 2026-12-31,
   and measured below: Whisper transcribes speech with its encoder, the
   keys and values of its audio, and its decoder as three stages on any
   devices, the same text on each, over a decoder written for it in
   Meganeura. The plan had the encoder on the NPU: there it is the
   slowest placement but the CPU's. The second pair, SmolVLA's vision on
   the GPU with its action expert on the NPU, waits for graphs that
   Meganeura does not have (see what the libraries owe).
3. **Shared memory.** The NPU's pool imported by the GPU, with the copy
   where an import fails. Needs Meganeura's buffers at offsets. Done when
   milestone 2's plans run with no copy on this machine, and the same plans
   still run where sharing is refused.
4. **Replicas.** Done 2026-12-30, after milestone 5. `Replicas` is one
   graph compiled for several devices, and inputs dealt between them by
   shares that are measured, so that an input has the same replica in
   every run, or to the first that is free, where the caller asks for
   that. Measured below on ResNet-50 and on Whisper's encoder. Two GPUs
   are a GPU and llvmpipe here: a machine with two real ones has yet to
   run it.
5. **Measured placement.** Done 2026-12-30, before milestones 3 and 4:
   see below. `Plan::measure` times the work of the plan
   under every placement that the candidates of its stages allow, and
   each stage alone on each candidate, and what it returns prints as the
   placement it found with the times. A saved placement is what runs
   afterwards (`Plan::place`): measuring is a step the user asks for.
6. **State across devices.** A prompt on the NPU and decoding on the CPU,
   over one cache. Needs npu's import of memory, and one layout of the
   cache on both sides. Then layers split across GPUs, for models larger
   than one.

inferena gets heteroneura as an engine, so that every plan is a row
beside each device alone, once Meganeura's PR #484 and npu's #65 and #66
are merged: inferena pins both libraries by revision, and heteroneura
needs revisions that have them.

### Milestone 1, measured

Ryzen 7 7840HS, 2026-12-30, `cargo run --release --example placements`,
medians of 20 runs, checkpoints of Hugging Face. The errors are against
the CPU in `f32`, which is within 2e-5 of Meganeura's reference in `f64`
on all three: of the worst value relative to the largest, then of all
values together (the norm of the differences over the norm).

| Run | Device | Precision | ms | Worst | Overall | On the CPU |
|---|---|---|---|---|---|---|
| SmolLM2-135M, one token | gpu0 (780M) | f32 | 14.7 | 1.2e-5 | 1.4e-5 | |
| | gpu0 | f16 | 9.1 | 1.1e-5 | 1.3e-5 | |
| | npu | bf16 | 11.5 | 9.7e-2 | 9.4e-2 | 1 of its operations |
| | npu | int8 | 7.2 | 4.9e-1 | 2.1e-1 | 1 |
| | cpu | f32 | 21.6 | | | |
| | cpu | bf16 | 11.0 | 0 | 0 | |
| | cpu | int8 | 6.3 | 4.9e-1 | 2.2e-1 | |
| SmolLM2-135M, prompt of 64 tokens | gpu0 | f32 | 22.7 | 1.3e-3 | 2.9e-4 | |
| | gpu0 | f16 | 16.6 | 1.7e-3 | 3.0e-4 | |
| | npu | bf16 | 38.9 | 9.6e-2 | 1.2e-2 | 91 |
| | npu | int8 | 43.1 | 2.6e-1 | 1.5e-2 | 91 |
| | cpu | f32 | 357.5 | | | |
| | cpu | bf16 | 217.9 | 0 | 0 | |
| | cpu | int8 | 111.8 | 2.5e-1 | 1.4e-2 | |
| Whisper-tiny encoder, 3000 frames | gpu0 | f32 | 62.6 | 1.0e-1 | 5.7e-3 | |
| | gpu0 | f16 | 60.4 | 1.0e-1 | 5.7e-3 | |
| | npu | bf16 | 404.0 | 3.6e-1 | 1.9e-2 | 73 |
| | npu | int8 | 405.3 | 7.6e-1 | 6.3e-2 | 73 |
| | cpu | f32 | 510.4 | | | |
| | cpu | bf16 | 519.1 | 2.1e-1 | 1.4e-2 | |
| | cpu | int8 | 516.9 | 8.2e-1 | 6.2e-2 | |

Each library alone:

- **Meganeura.** A session of its own making gives the values of `gpu0`
  in `f32` bit for bit on all three runs, in the same time (14.9, 22.8 and
  62.6 ms).
- **npu.** Its own SmolLM2 example and `examples/smollm2.rs` here write the
  same 48 tokens after "The capital of France is" in each precision, at
  the same rate: on the NPU 88.5 against 88.3 tokens/s in `bf16` and 144.3
  against 141.7 in `int8`, on the CPU 89.3 against 88.6 and 150.2 against
  152.0. npu has no Whisper-tiny of its own to hold the encoder against:
  the tests hold a small one against Meganeura's reference on every
  device.

What the numbers say for the milestones ahead:

- The text of `int8` differs from that of the other precisions, on the
  NPU and on the CPU alike, and the two agree with each other: rule 4 in
  practice. A plan that moves a stage between `bf16` and `int8` changes
  its result; one that moves it between the NPU and the CPU in one
  precision changes it far less.
- One token is the CPU's (6.3 ms) or the NPU's (7.2 ms) in `int8`, a
  prompt is the GPU's (22.7 ms against 38.9 on the NPU), and so is
  Whisper's encoder (62.6 ms against 404 on the NPU). The 780M is the
  device to beat on anything wide.
- The GPU is 5.7e-3 from the reference over Whisper's 1500 positions in
  `f32`, where the CPU is 1.6e-5, and 3.5e-4 at 100 positions. That is
  Meganeura's own result, and worth a look there.
- `f16` is not offered on the CPU: npu reads such matrices a value at a
  time, 102 ms a token against 21.6 in `f32`.
- llvmpipe is listed as a GPU (`gpu1`, "software"), after the real ones:
  95 ms a token. It is there to be named, never chosen.

### Milestone 2, measured

Same machine and day, `cargo run --release --example at_once`: each job
runs alone for 3.5 seconds, then every group of jobs together, each on a
thread of its own. A token is SmolLM2-135M decoding one, the encoder is
Whisper-tiny's over 3000 frames.

Tokens on two or three devices at once, in milliseconds a token, and the
tokens per second of the group against the best of its devices alone:

| Group | GPU, f16 | NPU, int8 | CPU, int8 | Tokens/s | Of the best alone |
|---|---|---|---|---|---|
| Each alone | 8.61 | 6.91 | 6.69 | 116, 145, 149 | |
| NPU and CPU | | 7.19 | 9.82 | 241 | 1.61 |
| GPU and NPU | 12.60 | 8.67 | | 195 | 1.34 |
| GPU and CPU | 11.30 | | 11.60 | 175 | 1.17 |
| All three | 14.68 | 9.61 | 30.03 | 205 | 1.37 |
| All three, in step as one plan | 16.38 a run | | | 183 | 1.23 |

The encoder on the GPU while another device decodes:

| With | Encoder ms | Of alone (64.1) | Token ms | Of alone |
|---|---|---|---|---|
| Tokens on the NPU | 90.5 | 1.41 | 8.43 | 1.22 |
| Tokens on the CPU | 75.6 | 1.18 | 13.01 | 1.94 |
| Tokens on the NPU and the CPU | 98.9 | 1.54 | 9.09 and 30.76 | 1.32 and 4.60 |
| Tokens on the GPU too, in turns | 72.7 | 1.13 | 72.9 | 8.46 |

A connection through the host, `--example link`: the encoder's output,
1500 positions of 384 values in 2.3 MB, read by a stage that projects it.
The plan of both against the two stages alone, medians of 20:

| From gpu0 to | Encoder ms | Projection ms | Plan ms | Copies ms |
|---|---|---|---|---|
| gpu0 | 62.6 | 1.00 | 65.3 | 1.8 |
| npu | 62.8 | 1.04 | 66.2 | 2.4 |
| cpu | 62.7 | 1.18 | 67.4 | 3.5 |

What the numbers say:

- **Devices at once pay.** A second device adds 17% to 61% to the best
  one, so the first grain of "Where it pays" holds on an APU. The NPU with
  the CPU is the best pair: the NPU keeps its speed (1.04 times its time
  alone) and the CPU gives up a third of its own.
- **The third device adds nothing.** With the GPU and the NPU both
  working, a token on the CPU takes 4.5 times what it takes alone: its
  cores are the ones that feed the GPU and wait on the NPU. A plan for this machine
  gives the CPU a stage of its own or the service of the others, not both.
- **In step costs.** Three stages as one plan write 183 tokens a second,
  against 205 when each goes at its own pace: a run of the plan starts
  three threads and waits for its slowest stage. Stages that need not keep
  step are better run as plans of their own, each on a thread, as
  `at_once` does.
- **Listening while speaking.** The encoder on the GPU beside tokens on
  the NPU slows by 41% and the tokens by 22%: 30 seconds of audio are
  heard in 90 ms while 118 tokens a second are written.
- **Two stages on one device take turns.** The executor gives a device to
  one stage at a time, in the order they ask: with a mutex instead, the
  stage that had just run ran again, and a token on the GPU beside the
  encoder took 2 seconds.
- **The copies are small here.** 2.3 MB cross from the GPU to the NPU in
  2.4 ms, against 62.8 ms for the encoder that wrote them: milestone 3
  can save 4% of this plan. It is worth more where a link is crossed for
  every token than where it is crossed once for every 30 seconds of audio.

### Milestone 2's first pair, measured

Same machine, 2026-12-31, `cargo run --release --example whisper`:
Whisper-tiny transcribes 11 seconds of speech (`jfk.wav` of whisper.cpp,
in 30 seconds of mel spectrogram, 0.18 s to compute on one thread) in
27 runs of its decoder, the first with the audio. Three stages: the
encoder; `cross`, the keys and values that the decoder's four layers
attend to, 18.4 MB made once of the 2.3 MB that the encoder wrote; and
the decoder, a token a run. The text is the same on every device and in
every precision tried, `int8` included, and Whisper-base adds its two
commas to it.

A transcript under every placement, `--measure`, medians of 5, 36
placements in 128 s. Each stage alone, in ms:

| Stage | gpu0 `f16` | npu `bf16` | cpu `f32` | cpu `int8` | npu `int8` |
|---|---|---|---|---|---|
| Encoder | 61.1 | 388 | 502 | | |
| Keys and values | 10.9 | 18.6 | 25.8 | | |
| Decoder, a token | 2.59 | | 6.55 | 3.36 | 10.4 |

| Encoder | Keys and values | Decoder | A transcript, ms |
|---|---|---|---|
| gpu0 | gpu0 | gpu0 `f16` | 154 |
| gpu0 | npu | gpu0 `f16` | 166 |
| gpu0 | cpu | gpu0 `f16` | 173 |
| gpu0 | gpu0 | cpu `int8` | 209 |
| gpu0 | gpu0 | cpu `f32` | 291 |
| gpu0 | gpu0 | npu `int8` | 400 |
| npu | gpu0 | cpu `int8` | 498 |
| npu | gpu0 | gpu0 `f16` | 534 |
| cpu | gpu0 | cpu `int8` | 613 |

A stream, `--stream 8`: pieces of audio one after another, the encoder
and the keys and values of the next piece in a thread of their own while
the decoder is on the tokens of this one. Medians of 5, twice, in ms a
piece:

| Model | All on gpu0 `f16`, a transcript | The same, as a stream | Decoder on cpu `int8`, a transcript | The same, as a stream |
|---|---|---|---|---|
| Whisper-tiny | 154 | 160 | 209 | 150 |
| Whisper-base | 338 | 330 | 406 | 315 |

What the numbers say:

- **The pair that the plan named is the wrong one here.** The encoder is
  six times slower on the NPU than on the 780M, and no decoder makes up
  for it. Rule 3 is what found that: the placement is the one measured.
- **For one transcript, one device.** Nothing overlaps in a chain, so
  every stage goes to the device that runs it soonest, and that is the
  GPU for all three. With the decoder on the CPU the audio takes 40 ms
  more, and the copies are 7 ms of either: it is the encoder's own run
  that is slower after the cores were busy with tokens, 99 ms against
  81 (one trace), and 61 when it runs alone, one run after another.
- **Over a stream the pair is ahead, by little.** The decoder on the CPU
  beside the audio on the GPU gives 1.03 times the pieces of the GPU
  alone with Whisper-tiny, and 1.05 times with Whisper-base, against the
  better of the GPU's two ways. Each slows the other, as the memory bus
  test said: the encoder from 61 ms to about 90, a token from 3.4 ms to
  about 4.6 (one trace).
- **The NPU does not take this decoder.** Of a token it leaves to the CPU
  28 sums with a bias of one row, 4 GELUs, both attentions of every
  layer (one query over 1500 rows is no multiple of 4), the writes to
  the caches, and the logits, whose 51865 rows are no multiple of 16. A
  token takes 10.4 ms there, against 3.4 on the CPU alone.
- **Runs at different rates need a word for it.** A decoder that another
  thread feeds must not take the next audio in the middle of a text:
  `run_again` goes on over what a stage read, and `run_only` takes what
  is new. The thread of the audio waits to hear that a piece was taken
  before it writes the one after the next.

### Milestone 5, measured

Same machine and day, `cargo run --release --example measure`: three
stages that each decode a token of SmolLM2-135M, as three conversations
in step, each offered the GPU in `f16`, the NPU in `int8` and the CPU in
`int8`. 27 placements, 20 runs of each, measured in 57 seconds. The time
of a run of all three, over the three orders of each kind of placement:

| Stages on | A run, ms | From the times alone, ms |
|---|---|---|
| CPU, CPU, NPU | 15.55 to 15.79 | 13.1 |
| NPU, NPU, CPU | 16.00 to 16.27 | 14.6 |
| GPU, NPU, CPU | 16.15 to 16.44 | 8.6 |
| NPU, NPU, GPU | 17.48 to 17.82 | 14.6 |
| CPU, CPU, GPU | 18.20 to 18.58 | 13.1 |
| GPU, GPU, and the NPU or the CPU | 19.60 to 20.26 | 17.2 |
| CPU, CPU, CPU | 20.25 | 19.7 |
| NPU, NPU, NPU | 23.58 | 21.9 |
| GPU, GPU, GPU | 26.45 | 25.8 |

A stage alone takes 8.6 ms on the GPU, 7.3 on the NPU and 6.6 on the CPU.
The last column is what those give for a placement, with the stages of a
device in turns and the devices at once.

- **The times of stages alone rank the placements wrongly.** They put a
  stage on each device first, at 8.6 ms: it is third, at 16.2. Two stages
  on the CPU and one on the NPU are the fastest, and the GPU is in none
  of the first two. Devices at once are what a plan is for, and devices
  at once are not devices alone: `measure` times placements, and gives
  the times alone beside them only to be read.
- **Every placement is built and fed.** The count is the product of the
  counts of candidates, 2 seconds each here. A plan of many stages has to
  be offered fewer candidates: a search that prunes is not written.
- **The file is the plan.** `measure --save` wrote it, and `measure
  --load` ran it at 15.1 ms with no measuring. Each line has what its
  device is, and a file for another NPU is an error on this machine, not
  a run on whatever is called `npu` here.

With the encoder of Whisper-tiny beside two such stages, it is on the GPU
in all of the 9 fastest placements, at 65 ms a run with the tokens on the
CPU or the NPU, 71.5 with one of them on the GPU too, and 78.5 with both.

Milestone 3 waits. Shared memory saves 4% of the one plan measured with a
link, and needs buffers at offsets of an import from Meganeura.

### Milestone 4, measured

Same machine and day, `cargo run --release --example replicas`. Inputs a
second, each replica alone and then all at once, dealt by the shares that
3 seconds of all of them running gave, and to the first that is free:

| Model | Replicas | Each alone | By shares | First free | Of the best alone |
|---|---|---|---|---|---|
| Whisper-tiny's encoder, 30 s of audio | GPU `f16`, NPU `bf16` | 15.8, 2.5 | 16.4 | 16.3 | 1.04 |
| | GPU `f16`, NPU `bf16`, CPU `f32` | 15.8, 2.5, 2.0 | 14.6 | 15.3 | 0.92 to 0.97 |
| | NPU `bf16`, CPU `f32` | 2.5, 2.0 | 2.80 | 2.79 | 1.14 |
| ResNet-50, an image | GPU `f16`, llvmpipe `f32` | 68.5, 2.9 | 64.3 | 63.6 | 0.94 |
| | GPU `f16`, NPU `bf16`, CPU `int8` | 68.7, 0.9, 0.9 | 46.6 | 46.1 | 0.68 |

- **Replicas do not pay on this machine.** The GPU runs the encoder 6
  times as fast as the NPU and ResNet-50 75 times as fast: what a slow
  replica adds is less than what it takes from the GPU, in the cores that
  feed it and the memory they share. Only the NPU beside the GPU adds
  anything, 4%. Devices of like speed do add up: the NPU and the CPU on
  the encoder here, 14%, and on a token in milestone 2, 61%. The case
  replicas are for, two GPUs of a kind, is not on this machine.
- **Shares cost nothing against the first free.** The two differ by less
  than the runs do, and by shares an input goes to the same replica in
  every run, with the same values out, which the example checks. So
  shares are what the rules ask for, and the first free is there for a
  caller who says so. Shares are counts of runs with every replica at
  work, not times alone: milestone 5 says why.
- **A slow replica ends late.** The run is over when its slowest replica
  is, and a replica that takes a second for an input holds the end by up
  to that. Few inputs and a slow replica are worse than no replica.
- **Convolutions are slow in `npu`.** ResNet-50 takes 1.1 seconds an image
  on the NPU and on the CPU alike, and a third of that on llvmpipe, which
  is the same cores through Meganeura. The NPU leaves all 53 convolutions
  of this graph to the CPU, so its replica is a second one of the CPU.

`Replicas` stands beside `Plan` and is not a stage of one: a plan whose
stage has replicas needs a queue between stages, which nothing here asks
for yet.

## Open questions

- **Where does the CPU engine live?** `npu::Session::new_cpu` is tuned and
  is what milestone 1 uses. If the CPU becomes a device in its own right,
  npu's `cpu.rs` could become a crate of its own that npu keeps for the
  operations its NPU refuses.
- **An ordered choice written by the user** ("the NPU, else GPU 0"): is it
  explicit enough for rule 2, or does the application write that `match`
  itself, as npu's assistant now does?
- **Does `Graph` leave Meganeura?** A crate of the graph alone would spare
  NPU-only users the GPU stack. Not needed for any milestone here.
- **Weights held twice.** Each device stores weights its own way, so a
  model with stages on two devices that share weights holds both copies.
  Whether that matters is a question of the models in milestones 2 and 6.
- **One stage at a time on a device** is what the executor does. It is
  right for the NPU and for the CPU, whose cores a second stage would
  share. A GPU takes submissions from several sessions in turn by itself:
  whether two stages on one GPU are better left to it is not measured.
- **Threads of a run.** A run of several stages starts a thread for each
  and ends them with the run. What that costs is not measured apart from
  the copies in the table above; threads that live as long as the pipeline
  would save it where a plan runs for every token.
- **The cores a stage of the CPU takes.** npu's CPU session uses every
  core, and so slows the GPU that it runs beside by a half (the stream
  above). Fewer threads for a stage that overlaps another device may
  give more in all: not measured, and npu has no such option yet.
- **Training** is out of scope: Meganeura trains on one GPU, and nothing
  here changes that.
