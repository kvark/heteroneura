//! One graph on several devices, and inputs dealt between them.

use std::{
    fmt,
    sync::{
        Barrier,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use meganeura::graph::Graph;

use crate::{Device, Error, Stage, StageOptions};

/// Which replica takes which input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Deal {
    /// By shares: of every so many inputs in a row as the shares sum to,
    /// replica `i` takes `shares[i]`, spread evenly. An input goes to the
    /// same replica in every run, so two runs give the same results. The
    /// counts that [`Replicas::rates`] measures are shares.
    Shares(Vec<usize>),
    /// Each replica takes the next input when it is done with its last:
    /// none waits while there are inputs. Which replica runs an input
    /// depends on the times of the run, and so does its result, as far as
    /// the replicas differ in device and precision.
    FirstFree,
}

impl Deal {
    /// The replica of each of `count` inputs, for shares: at every input
    /// each replica is as close to its share of those dealt as whole
    /// inputs allow.
    fn dealt(shares: &[usize], count: usize) -> Vec<usize> {
        let total: usize = shares.iter().sum();
        let mut owed = vec![0isize; shares.len()];
        (0..count)
            .map(|_| {
                for (owed, &share) in owed.iter_mut().zip(shares) {
                    *owed += share as isize;
                }
                // The first of those owed the most.
                let most = *owed.iter().max().unwrap();
                let next = owed.iter().position(|&o| o == most).unwrap();
                owed[next] -= total as isize;
                next
            })
            .collect()
    }
}

/// What [`Replicas::run`] returns.
#[derive(Clone, Debug)]
pub struct Dealt {
    /// The first output of the graph for each input, in the order of the
    /// inputs.
    pub outputs: Vec<Vec<f32>>,
    /// The replica that ran each input.
    pub replicas: Vec<usize>,
}

/// One graph compiled for several devices, each a replica that takes a
/// part of the inputs. The devices and their precisions are named, as
/// those of any stage, and a replica that fails is an error of the run:
/// its inputs do not go to another.
///
/// The inputs are items that do not depend on each other: a graph that
/// keeps a cache from one run to the next is refused, since what it
/// returns for an input would depend on which replica had the ones before.
pub struct Replicas {
    stages: Vec<Stage>,
}

impl Replicas {
    /// Compiles `graph` for each device of `on`, in order: the first that
    /// does not take it is the error, as are no device at all and a graph
    /// that writes caches.
    pub fn new(name: &str, graph: &Graph, on: &[(Device, StageOptions)]) -> Result<Self, Error> {
        if on.is_empty() {
            return Err(Error::Plan {
                reason: format!("'{name}' has no device to be a replica on"),
            });
        }
        let stages: Result<Vec<Stage>, Error> = (on.iter().enumerate())
            .map(|(index, &(ref device, options))| {
                Stage::new(&format!("{name}.{index}"), graph, device, options)
            })
            .collect();
        let stages = stages?;
        if let Some(cache) = stages[0].caches().first() {
            return Err(Error::Plan {
                reason: format!(
                    "'{name}' keeps the cache '{cache}' between runs, and replicas are \
                     for inputs that do not depend on each other"
                ),
            });
        }
        Ok(Self { stages })
    }

    /// The replicas, in the order of their devices.
    pub fn stages(&self) -> &[Stage] {
        &self.stages
    }

    /// A replica, to set what the others are not to have.
    pub fn stage_mut(&mut self, index: usize) -> &mut Stage {
        &mut self.stages[index]
    }

    /// Stores a parameter in every replica, each in its own precision.
    pub fn set_parameter(&mut self, name: &str, data: &[f32]) -> Result<(), Error> {
        (self.stages.iter_mut()).try_for_each(|stage| stage.set_parameter(name, data))
    }

    /// Sets an input that is the same for every input of a run.
    pub fn set_input(&mut self, name: &str, data: &[f32]) -> Result<(), Error> {
        (self.stages.iter_mut()).try_for_each(|stage| stage.set_input(name, data))
    }

    /// Puts every replica through `item` again and again for `time`, all
    /// at once, as [`Self::run`] does with the inputs it deals: the input
    /// written, the run, the first output read. The count of items of each
    /// replica is returned. These are the shares that keep every replica
    /// as busy as the others, measured and not estimated; a replica too
    /// slow to be worth its share of the machine may be given a share of
    /// zero.
    pub fn rates(
        &mut self,
        input: &str,
        item: &[f32],
        time: Duration,
    ) -> Result<Vec<usize>, Error> {
        // What a device compiles late is not counted.
        for stage in &mut self.stages {
            run(stage, input, item)?;
        }
        let start = Barrier::new(self.stages.len());
        let failed = AtomicBool::new(false);
        let counts: Vec<Result<usize, Error>> = std::thread::scope(|scope| {
            let threads: Vec<_> = (self.stages.iter_mut())
                .map(|stage| {
                    let (start, failed) = (&start, &failed);
                    scope.spawn(move || {
                        start.wait();
                        let begin = Instant::now();
                        let mut count = 0;
                        while begin.elapsed() < time && !failed.load(Ordering::Relaxed) {
                            run(stage, input, item)
                                .inspect_err(|_| failed.store(true, Ordering::Relaxed))?;
                            count += 1;
                        }
                        Ok(count)
                    })
                })
                .collect();
            threads.into_iter().map(join).collect()
        });
        counts.into_iter().collect()
    }

    /// Runs the graph once for each of `items`, each the values of the
    /// input `input`, on the replicas that `deal` gives them, all at once.
    /// The first failure of a replica is the error, and the inputs that
    /// were its own are not run elsewhere.
    pub fn run(&mut self, input: &str, items: &[&[f32]], deal: &Deal) -> Result<Dealt, Error> {
        let dealt = match *deal {
            Deal::FirstFree => None,
            Deal::Shares(ref shares) => {
                if shares.len() != self.stages.len() || shares.iter().all(|&share| share == 0) {
                    return Err(Error::Plan {
                        reason: format!(
                            "the shares {shares:?} are not those of {} replicas",
                            self.stages.len()
                        ),
                    });
                }
                Some(Deal::dealt(shares, items.len()))
            }
        };
        let next = AtomicUsize::new(0);
        let failed = AtomicBool::new(false);
        type Ran = Result<Vec<(usize, Vec<f32>)>, Error>;
        let ran: Vec<Ran> = std::thread::scope(|scope| {
            let threads: Vec<_> = (self.stages.iter_mut().enumerate())
                .map(|(replica, stage)| {
                    let (next, failed, dealt) = (&next, &failed, &dealt);
                    scope.spawn(move || {
                        let mut own = (dealt.iter().flatten().enumerate())
                            .filter(|&(_, &to)| to == replica)
                            .map(|(item, _)| item);
                        let mut done = Vec::new();
                        while !failed.load(Ordering::Relaxed) {
                            let item = match *dealt {
                                Some(_) => own.next(),
                                None => Some(next.fetch_add(1, Ordering::Relaxed)),
                            };
                            let Some(item) = item.filter(|&item| item < items.len()) else {
                                break;
                            };
                            let output = run(stage, input, items[item])
                                .inspect_err(|_| failed.store(true, Ordering::Relaxed))?;
                            done.push((item, output));
                        }
                        Ok(done)
                    })
                })
                .collect();
            threads.into_iter().map(join).collect()
        });

        let mut outputs = vec![Vec::new(); items.len()];
        let mut replicas = vec![0; items.len()];
        for (replica, ran) in ran.into_iter().enumerate() {
            for (item, output) in ran? {
                (outputs[item], replicas[item]) = (output, replica);
            }
        }
        Ok(Dealt { outputs, replicas })
    }
}

/// An item through a stage: its input written, a run in the stage's turn
/// on its device, and the first output read.
fn run(stage: &mut Stage, input: &str, item: &[f32]) -> Result<Vec<f32>, Error> {
    stage.set_input(input, item)?;
    {
        let device = stage.device().clone();
        let _turn = device.occupy();
        stage.run()?;
    }
    stage.output(0)
}

fn join<T>(thread: std::thread::ScopedJoinHandle<'_, T>) -> T {
    (thread.join()).unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

/// A line for each replica, as for the stages of a plan.
impl fmt::Display for Replicas {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.stages
            .iter()
            .try_for_each(|stage| writeln!(f, "{stage}"))
    }
}
