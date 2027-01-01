//! Stages on devices, the values that pass between them, and the runs that
//! follow.

use std::{
    collections::HashMap,
    fmt,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Condvar, Mutex, MutexGuard,
        atomic::{AtomicU64, Ordering},
    },
};

use meganeura::graph::{DType, Graph, Op};

use crate::{Device, Error, Stage, StageOptions, engine::panic_message};

/// A stage of a [`Plan`], and of the [`Pipeline`] built from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StageId(usize);

impl StageId {
    pub(crate) fn new(index: usize) -> Self {
        Self(index)
    }

    pub(crate) fn index(self) -> usize {
        self.0
    }

    /// Output `index` of the stage's graph, to connect from.
    pub fn output(self, index: usize) -> Output {
        Output { stage: self, index }
    }

    /// The input of the stage's graph of a name, to connect to.
    pub fn input(self, name: &str) -> Input {
        Input {
            stage: self,
            name: name.to_string(),
        }
    }
}

/// An output of a stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Output {
    stage: StageId,
    index: usize,
}

/// An input of a stage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Input {
    stage: StageId,
    name: String,
}

pub(crate) struct Planned {
    pub(crate) name: String,
    pub(crate) graph: Graph,
    /// Where the stage runs.
    pub(crate) device: Device,
    pub(crate) options: StageOptions,
    /// Where else it may run, for [`Plan::measure`] to try.
    pub(crate) others: Vec<(Device, StageOptions)>,
}

impl Planned {
    /// The device and options of a candidate: 0 is where the stage runs,
    /// the others follow.
    pub(crate) fn candidate(&self, index: usize) -> (&Device, StageOptions) {
        match index.checked_sub(1) {
            None => (&self.device, self.options),
            Some(other) => (&self.others[other].0, self.others[other].1),
        }
    }
}

/// Which stage runs on which device, and which output feeds which input.
/// Every stage names its device, and [`Plan::build`] puts it there or
/// fails: printed, a plan says all there is to know of where things run.
#[derive(Default)]
pub struct Plan {
    pub(crate) stages: Vec<Planned>,
    links: Vec<(Output, Input)>,
}

impl Plan {
    pub fn new() -> Self {
        Self::default()
    }

    /// A stage of `graph` on `device`, in the first of the device's
    /// precisions.
    pub fn stage(&mut self, name: &str, graph: Graph, device: &Device) -> StageId {
        self.stage_with(name, graph, device, StageOptions::default())
    }

    /// A stage of `graph` on `device`, compiled as `options` say.
    pub fn stage_with(
        &mut self,
        name: &str,
        graph: Graph,
        device: &Device,
        options: StageOptions,
    ) -> StageId {
        self.stages.push(Planned {
            name: name.to_string(),
            graph,
            device: device.clone(),
            options,
            others: Vec::new(),
        });
        StageId(self.stages.len() - 1)
    }

    /// Feeds an output of one stage to an input of another: after each run
    /// of the first, the next run of the second reads its values. What is
    /// wrong with a connection is an error of [`Plan::build`].
    pub fn connect(&mut self, from: Output, to: Input) {
        self.links.push((from, to));
    }

    /// The elements of each end of a link, or what is wrong with it.
    fn check(&self, from: Output, to: &Input) -> Result<(), String> {
        let stage = |id: StageId| {
            (self.stages.get(id.0)).ok_or_else(|| format!("no stage {} in the plan", id.0))
        };
        let (source, target) = (stage(from.stage)?, stage(to.stage)?);
        let Some(&output) = source.graph.outputs().get(from.index) else {
            return Err(format!(
                "'{}' has no output {} of {}",
                source.name,
                from.index,
                source.graph.outputs().len()
            ));
        };
        let output = &source.graph.node(output).ty;
        let input = (target.graph.nodes().iter())
            .find(|node| matches!(node.op, Op::Input { ref name } if *name == to.name));
        let Some(input) = input else {
            return Err(format!("'{}' has no input '{}'", target.name, to.name));
        };
        let link = format!(
            "{}.{} -> {}.{}",
            source.name, from.index, target.name, to.name
        );
        // Values pass between stages as floats: an integer read as one
        // would be another number.
        if output.dtype != DType::F32 {
            return Err(format!("{link}: the output is of integers"));
        }
        if input.ty.dtype != DType::F32 {
            return Err(format!("{link}: the input is of integers"));
        }
        if output.num_elements() != input.ty.num_elements() {
            return Err(format!(
                "{link}: {:?} does not fill {:?}",
                output.shape, input.ty.shape
            ));
        }
        Ok(())
    }

    /// Compiles every stage for its device, in the order they were added.
    /// The first that its device does not take is the error, as is a
    /// connection between what is not there, of different sizes, of
    /// integers, a second one to an input, or a circle of them.
    pub fn build(self) -> Result<Pipeline, Error> {
        let order = self.order()?;
        (self.pipeline(&vec![0; self.stages.len()], &order)).map_err(|(_, error)| error)
    }

    /// The order of a run, each stage after those it reads from, or what
    /// is wrong with the plan.
    pub(crate) fn order(&self) -> Result<Vec<usize>, Error> {
        let plan = |reason: String| Error::Plan { reason };
        let count = self.stages.len();
        for (index, stage) in self.stages.iter().enumerate() {
            if self.stages[..index].iter().any(|s| s.name == stage.name) {
                return Err(plan(format!("two stages are named '{}'", stage.name)));
            }
        }
        for (index, &(from, ref to)) in self.links.iter().enumerate() {
            self.check(from, to).map_err(plan)?;
            if self.links[..index].iter().any(|link| link.1 == *to) {
                return Err(plan(format!(
                    "two outputs are connected to '{}' of '{}'",
                    to.name, self.stages[to.stage.0].name
                )));
            }
        }

        let mut order = Vec::with_capacity(count);
        let mut placed = vec![false; count];
        while order.len() < count {
            let ready = (0..count).find(|&stage| {
                let fed = |link: &&(Output, Input)| link.1.stage.0 == stage;
                !placed[stage] && (self.links.iter().filter(fed)).all(|link| placed[link.0.stage.0])
            });
            let Some(stage) = ready else {
                let circle: Vec<&str> = (0..count)
                    .filter(|&stage| !placed[stage])
                    .map(|stage| self.stages[stage].name.as_str())
                    .collect();
                return Err(plan(format!(
                    "the connections of {} form a circle",
                    circle.join(", ")
                )));
            };
            placed[stage] = true;
            order.push(stage);
        }
        Ok(order)
    }

    /// The pipeline of every stage on the candidate that `choice` gives
    /// it, or the first stage that its device does not take, with why.
    pub(crate) fn pipeline(
        &self,
        choice: &[usize],
        order: &[usize],
    ) -> Result<Pipeline, (usize, Error)> {
        let mut stages = Vec::with_capacity(self.stages.len());
        for (index, (planned, &chosen)) in self.stages.iter().zip(choice).enumerate() {
            let (device, options) = planned.candidate(chosen);
            let stage = Stage::new(&planned.name, &planned.graph, device, options)
                .map_err(|error| (index, error))?;
            stages.push(Mutex::new(stage));
        }
        // An output that several inputs read is written once.
        let mut sources = Vec::<Source>::new();
        let links = (self.links.iter())
            .map(|&(from, ref to)| {
                let source = (sources.iter().position(|source| source.from == from))
                    .unwrap_or_else(|| {
                        sources.push(Source {
                            from,
                            written: Mutex::new(Written::default()),
                        });
                        sources.len() - 1
                    });
                Link {
                    from,
                    source,
                    to: to.clone(),
                    taken: AtomicU64::new(0),
                }
            })
            .collect();
        Ok(Pipeline {
            stages,
            names: self.stages.iter().map(|s| s.name.clone()).collect(),
            sources,
            links,
            order: order.to_vec(),
        })
    }
}

/// A line for each stage with its device and its precision, then one for
/// each connection. What an NPU leaves to the CPU is known once the plan
/// is built: the [`Pipeline`] prints it.
impl fmt::Display for Plan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.placement())?;
        for &(from, ref to) in &self.links {
            let name = |id: StageId| self.stages.get(id.0).map_or("?", |stage| &stage.name);
            writeln!(
                f,
                "{}.{} -> {}.{}",
                name(from.stage),
                from.index,
                name(to.stage),
                to.name
            )?;
        }
        Ok(())
    }
}

/// What a stage wrote to an output last, on its way through the host.
#[derive(Default)]
struct Written {
    data: Vec<f32>,
    /// How many times the output was written: 0 before the first.
    version: u64,
    /// Whether the stage failed a run since: the values are then of a run
    /// before the one that was asked for.
    failed: bool,
}

/// An output of a stage that inputs are connected to.
struct Source {
    from: Output,
    written: Mutex<Written>,
}

struct Link {
    from: Output,
    /// The one of the pipeline's sources that is `from`.
    source: usize,
    to: Input,
    /// The version of what was written that the input holds: 0 for none.
    /// Read and written under the lock of the input's stage.
    taken: AtomicU64,
}

/// How a stage of a run ended.
#[derive(Clone, Copy, PartialEq)]
enum Done {
    Not,
    Well,
    /// Failed, or did not run because a stage it reads from failed.
    Badly,
}

/// A plan with every stage compiled on its device. A run follows the plan:
/// no stage moves, and a stage that fails is an error of the run.
pub struct Pipeline {
    stages: Vec<Mutex<Stage>>,
    /// The names of the stages, to tell of one that another thread has.
    names: Vec<String>,
    sources: Vec<Source>,
    links: Vec<Link>,
    /// The stages, each after those it reads from.
    order: Vec<usize>,
}

impl Pipeline {
    /// A stage, to read what it is and where.
    pub fn stage(&mut self, id: StageId) -> &Stage {
        self.stage_mut(id)
    }

    /// A stage, to store its parameters, to set the inputs that nothing is
    /// connected to, and to read its outputs.
    pub fn stage_mut(&mut self, id: StageId) -> &mut Stage {
        (self.stages[id.0].get_mut()).unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// A stage, as [`Self::stage_mut`] gives it, while other threads run
    /// stages of the pipeline. A run of this stage waits for the lock to
    /// be dropped: do not hold it over a run that includes the stage.
    pub fn lock(&self, id: StageId) -> MutexGuard<'_, Stage> {
        lock(&self.stages[id.0])
    }

    /// The stage of a name.
    pub fn find(&mut self, name: &str) -> Option<StageId> {
        (0..self.stages.len())
            .map(StageId)
            .find(|&id| self.stage(id).name() == name)
    }

    /// Runs every stage once: each starts when the stages it reads from
    /// are done, so stages that read nothing of each other overlap, each
    /// on its own device. A device runs one stage at a time.
    pub fn run(&self) -> Result<(), Error> {
        let all: Vec<StageId> = (0..self.stages.len()).map(StageId).collect();
        self.run_only(&all)
    }

    /// Runs the stages of `ids` once, as [`Self::run`] does. A stage reads
    /// what the stages it is connected to wrote last, whether they are in
    /// this run or were in one before: a decoder runs for each token over
    /// what an encoder wrote once. It is an error, [`Error::Unfed`], for
    /// one of them to have written nothing yet, or to have failed since
    /// it wrote.
    ///
    /// Threads may run parts of a pipeline at once, each at its own rate:
    /// a decoder for every token of one piece of audio, in one thread,
    /// while the encoder reads the next piece in another. Stages wait for
    /// their devices in turn, and a stage in two runs at once is in one
    /// after the other. Such a decoder takes its audio in its first run,
    /// and goes on with [`Self::run_again`]. What a stage wrote is
    /// replaced by its next run, read or not: the thread of the encoder
    /// waits to hear that the decoder took a piece before it encodes the
    /// one after the next.
    pub fn run_only(&self, ids: &[StageId]) -> Result<(), Error> {
        self.run_stages(ids, false)
    }

    /// Runs the stages of `ids` once more over what they read before, as
    /// [`Self::run_only`] does but for this: what stages outside this run
    /// wrote since is left for a later `run_only`. A stage that another
    /// thread feeds goes on with what it has, which is an error,
    /// [`Error::Unfed`], if it has read nothing yet.
    pub fn run_again(&self, ids: &[StageId]) -> Result<(), Error> {
        self.run_stages(ids, true)
    }

    fn run_stages(&self, ids: &[StageId], again: bool) -> Result<(), Error> {
        let mut running = vec![false; self.stages.len()];
        for id in ids {
            running[id.0] = true;
        }
        let order: Vec<usize> = (self.order.iter().copied())
            .filter(|&stage| running[stage])
            .collect();
        let run = Run {
            pipeline: self,
            running,
            again,
            done: Mutex::new(vec![Done::Not; self.stages.len()]),
            changed: Condvar::new(),
        };
        let results: Vec<Result<(), Error>> = match order[..] {
            // Nothing to overlap with.
            [stage] => vec![run.stage(stage)],
            _ => std::thread::scope(|scope| {
                let threads: Vec<_> = (order.iter())
                    .map(|&stage| {
                        let run = &run;
                        scope.spawn(move || run.stage(stage))
                    })
                    .collect();
                // A stage that panics is an error of its own thread: what
                // is left to panic here is this file.
                (threads.into_iter())
                    .map(|thread| {
                        thread
                            .join()
                            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                    })
                    .collect()
            }),
        };
        // The first failure, of the stages in the order they could start:
        // one that was not fed is no failure of its own.
        results.into_iter().collect()
    }
}

/// What a mutex holds, whether or not a thread panicked with it: a stage
/// that panics is an error of its run, and the rest goes on.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// A run of some stages of a pipeline.
struct Run<'a> {
    pipeline: &'a Pipeline,
    running: Vec<bool>,
    /// Whether the stages leave what stages outside the run wrote.
    again: bool,
    done: Mutex<Vec<Done>>,
    changed: Condvar,
}

impl Run<'_> {
    /// Runs a stage once those it reads from in this run are done, and
    /// tells the others.
    fn stage(&self, index: usize) -> Result<(), Error> {
        let pipeline = self.pipeline;
        let sources: Vec<usize> = (pipeline.links.iter())
            .filter(|link| link.to.stage.0 == index && self.running[link.from.stage.0])
            .map(|link| link.from.stage.0)
            .collect();
        let mut done = lock(&self.done);
        while sources.iter().any(|&source| done[source] == Done::Not) {
            done = (self.changed.wait(done)).unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        let fed = sources.iter().all(|&source| done[source] == Done::Well);
        drop(done);

        // A stage that is not fed does not run, and is no error of its own.
        // One that panics is one that failed: the stages that wait for it
        // are told either way.
        let result = match fed {
            true => {
                catch_unwind(AssertUnwindSafe(|| self.execute(index))).unwrap_or_else(|panic| {
                    let stage = pipeline.lock(StageId(index));
                    Err(Error::Run {
                        stage: pipeline.names[index].clone(),
                        device: stage.device().name().to_string(),
                        reason: format!("it panicked: {}", panic_message(panic)),
                    })
                })
            }
            false => Ok(()),
        };
        if result.is_err() {
            // What the stage wrote before is not of this run.
            for source in pipeline.sources.iter().filter(|s| s.from.stage.0 == index) {
                lock(&source.written).failed = true;
            }
        }
        let how = match (fed, &result) {
            (true, &Ok(())) => Done::Well,
            _ => Done::Badly,
        };
        lock(&self.done)[index] = how;
        self.changed.notify_all();
        result
    }

    /// Why a stage has nothing to read from a link.
    fn unfed(&self, link: &Link, why: &str) -> Error {
        let names = &self.pipeline.names;
        let (from, to) = (&names[link.from.stage.0], &names[link.to.stage.0]);
        Error::Unfed {
            link: format!("{from}.{} -> {to}.{}", link.from.index, link.to.name),
            reason: format!("'{from}' {why}"),
        }
    }

    /// Reads what is connected to a stage, runs it on its device, and
    /// writes what it is connected to.
    fn execute(&self, index: usize) -> Result<(), Error> {
        let pipeline = self.pipeline;
        let mut stage = pipeline.lock(StageId(index));
        for link in pipeline.links.iter().filter(|l| l.to.stage.0 == index) {
            let taken = link.taken.load(Ordering::Relaxed);
            if self.again && !self.running[link.from.stage.0] {
                if taken == 0 {
                    return Err(self.unfed(link, "was not read from before this run"));
                }
                continue;
            }
            let written = lock(&pipeline.sources[link.source].written);
            if written.failed {
                return Err(self.unfed(link, "failed since it wrote"));
            }
            if written.version == 0 {
                return Err(self.unfed(link, "has not run yet"));
            }
            // The input holds the values until others are written.
            if written.version != taken {
                stage.set_input(&link.to.name, &written.data)?;
                link.taken.store(written.version, Ordering::Relaxed);
            }
        }
        {
            let device = stage.device().clone();
            let _busy = device.occupy();
            stage.run()?;
        }
        for source in pipeline.sources.iter().filter(|s| s.from.stage.0 == index) {
            let mut written = lock(&source.written);
            let len = stage.outputs()[source.from.index].iter().product();
            written.data.resize(len, 0.0);
            stage.read_output(source.from.index, &mut written.data)?;
            written.version += 1;
            written.failed = false;
        }
        Ok(())
    }
}

/// A line for each stage with its device and its precision, as in the
/// plan, with what an NPU leaves to the CPU under it, then a line for each
/// connection.
impl fmt::Display for Pipeline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let stages: Vec<_> = (self.stages.iter())
            .map(|stage| {
                stage
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
            })
            .collect();
        for stage in &stages {
            writeln!(f, "{stage}")?;
        }
        let names: HashMap<usize, &str> = (stages.iter().enumerate())
            .map(|(index, stage)| (index, stage.name()))
            .collect();
        for link in &self.links {
            writeln!(
                f,
                "{}.{} -> {}.{}",
                names[&link.from.stage.0], link.from.index, names[&link.to.stage.0], link.to.name
            )?;
        }
        Ok(())
    }
}
