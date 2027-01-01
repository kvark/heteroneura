//! Where the stages of a plan run, as text that is saved and read back,
//! and the measuring that finds it.

use std::{
    collections::HashMap,
    fmt,
    str::FromStr,
    time::{Duration, Instant},
};

use crate::{Device, DeviceKind, Devices, Error, Pipeline, Plan, Precision, StageId, StageOptions};

/// Where one stage runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placed {
    pub stage: String,
    /// The name of the device: `gpu0`, `npu`, `cpu`.
    pub device: String,
    /// What the device is, on the machine the placement was written on.
    pub description: String,
    pub precision: Precision,
    pub strict: bool,
}

impl Placed {
    pub(crate) fn new(stage: &str, device: &Device, options: StageOptions) -> Self {
        Self {
            stage: stage.to_string(),
            device: device.name().to_string(),
            description: device.description().to_string(),
            precision: options.precision.unwrap_or(device.precisions()[0]),
            strict: options.strict,
        }
    }

    /// The stage with its device and precision only, for tables.
    fn short(&self) -> String {
        format!("{} {} {}", self.stage, self.device, self.precision)
    }
}

/// `STAGE on DEVICE (DESCRIPTION) in PRECISION`, with `, strict` after it
/// for a strict stage: the line of a stage wherever a plan is printed.
impl fmt::Display for Placed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} on {} ({}) in {}",
            self.stage, self.device, self.description, self.precision
        )?;
        if self.strict {
            f.write_str(", strict")?;
        }
        Ok(())
    }
}

impl FromStr for Placed {
    type Err = String;

    fn from_str(line: &str) -> Result<Self, String> {
        let wrong = || format!("'{line}' is not 'STAGE on DEVICE (DESCRIPTION) in PRECISION'");
        let (rest, precision) = line.rsplit_once(" in ").ok_or_else(wrong)?;
        let (precision, strict) = match precision.strip_suffix(", strict") {
            Some(precision) => (precision, true),
            None => (precision, false),
        };
        // The stage's own name may have " on " in it: the device is what
        // has no space and a description in parentheses after it.
        let (stage, device, description) = (rest.match_indices(" on "))
            .find_map(|(at, on)| {
                let (device, description) = rest[at + on.len()..].split_once(' ')?;
                let description = description.strip_prefix('(')?.strip_suffix(')')?;
                Some((&rest[..at], device, description))
            })
            .ok_or_else(wrong)?;
        Ok(Self {
            stage: stage.to_string(),
            device: device.to_string(),
            description: description.to_string(),
            precision: precision.parse()?,
            strict,
        })
    }
}

/// Where every stage of a plan runs: what [`Plan::measure`] finds, what a
/// file keeps, and what [`Plan::place`] puts back. Printed, it is a line
/// for each stage; read, lines that start with `#` and empty ones are
/// passed over, so that what [`Measured`] prints is read as its first
/// placement.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Placement {
    pub stages: Vec<Placed>,
}

impl fmt::Display for Placement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.stages
            .iter()
            .try_for_each(|stage| writeln!(f, "{stage}"))
    }
}

impl FromStr for Placement {
    type Err = Error;

    fn from_str(text: &str) -> Result<Self, Error> {
        let lines =
            (text.lines().map(str::trim)).filter(|line| !line.is_empty() && !line.starts_with('#'));
        let stages: Result<Vec<Placed>, String> = lines.map(str::parse).collect();
        let stages = stages.map_err(|reason| Error::Plan { reason })?;
        Ok(Self { stages })
    }
}

/// One placement that [`Plan::measure`] tried.
#[derive(Clone, Debug)]
pub struct Trial {
    pub placement: Placement,
    /// The median time of the work, or why there is none: a device that
    /// did not take its stage or failed a run, or results that the caller
    /// did not take.
    pub time: Result<Duration, String>,
    /// The least and the most of the times that `time` is the median of.
    pub range: Option<(Duration, Duration)>,
    /// How many times the work was timed: more for the placements that
    /// were timed again beside each other.
    pub runs: usize,
    /// What the caller's check said of the results, if it said anything.
    pub note: String,
}

/// The placements that are timed again at the end, and how many times:
/// the fastest few, one after another in an order that turns around, so
/// that what the machine was doing for a while is not the difference
/// between them.
const FINALISTS: usize = 3;
const ROUNDS: usize = 2;

/// What [`Plan::measure`] found. Printed, it is the fastest placement,
/// then as comments every placement tried with its time, and every stage
/// alone on every device it was offered: a file of it is read back by
/// [`Placement`]'s `parse`.
#[derive(Clone, Debug)]
pub struct Measured {
    runs: usize,
    trials: Vec<Trial>,
    alone: Vec<(Placed, Result<Duration, String>)>,
}

impl Measured {
    /// The placement whose work took the least time.
    pub fn best(&self) -> &Placement {
        &self.trials[0].placement
    }

    /// The time of the work under [`Self::best`].
    pub fn time(&self) -> Duration {
        *(self.trials[0].time.as_ref()).expect("the first trial is one that ran")
    }

    /// Every placement tried: those that ran from the fastest on, then
    /// those that did not.
    pub fn trials(&self) -> &[Trial] {
        &self.trials
    }

    /// The time of one run of each stage alone, on each device it was
    /// offered, with the other stages of its plan idle.
    pub fn alone(&self) -> &[(Placed, Result<Duration, String>)] {
        &self.alone
    }
}

fn ms(time: Duration) -> String {
    format!("{:.2} ms", time.as_secs_f64() * 1e3)
}

/// A reason with every line of it a comment, as the first is: a device
/// that refuses a strict stage lists what it leaves to the CPU in lines.
fn commented(why: &str) -> String {
    why.replace('\n', "\n#   ")
}

impl fmt::Display for Measured {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.best())?;
        writeln!(
            f,
            "# {} for the work, the least of {} placements, each the median of {} runs;",
            ms(self.time()),
            self.trials.len(),
            self.runs
        )?;
        writeln!(
            f,
            "# the fastest {FINALISTS} were timed {ROUNDS} times more, in turns. Least to most in brackets."
        )?;
        let width = (self.trials.iter())
            .filter_map(|trial| trial.time.as_ref().ok())
            .chain(self.alone.iter().filter_map(|(_, time)| time.as_ref().ok()))
            .map(|&time| ms(time).len())
            .fold("failed".len(), usize::max);
        writeln!(f, "#\n# Every placement:")?;
        for trial in &self.trials {
            let stages: Vec<String> = trial.placement.stages.iter().map(Placed::short).collect();
            match trial.time {
                Ok(time) => {
                    write!(f, "# {:>width$}", ms(time))?;
                    if let Some((least, most)) = trial.range {
                        let (least, most) = (least.as_secs_f64() * 1e3, most.as_secs_f64() * 1e3);
                        write!(f, " [{least:.2} to {most:.2}, of {}]", trial.runs)?;
                    }
                    write!(f, "  {}", stages.join(", "))?;
                    match trial.note.is_empty() {
                        true => writeln!(f)?,
                        false => writeln!(f, ": {}", commented(&trial.note))?,
                    }
                }
                Err(ref why) => {
                    let why = commented(why);
                    writeln!(f, "# {:>width$}  {}: {why}", "failed", stages.join(", "))?
                }
            }
        }
        writeln!(f, "#\n# Every stage alone:")?;
        for (placed, time) in &self.alone {
            match *time {
                Ok(time) => writeln!(f, "# {:>width$}  {}", ms(time), placed.short())?,
                Err(ref why) => {
                    let why = commented(why);
                    writeln!(f, "# {:>width$}  {}: {why}", "failed", placed.short())?
                }
            }
        }
        Ok(())
    }
}

fn median(times: &mut [Duration]) -> Duration {
    times.sort();
    times[times.len() / 2]
}

/// The times of `runs` calls.
fn times(runs: usize, mut call: impl FnMut() -> Result<(), Error>) -> Result<Vec<Duration>, Error> {
    let mut times = Vec::with_capacity(runs);
    for _ in 0..runs {
        let start = Instant::now();
        call()?;
        times.push(start.elapsed());
    }
    Ok(times)
}

/// The median time of `runs` calls.
fn time(runs: usize, call: impl FnMut() -> Result<(), Error>) -> Result<Duration, Error> {
    Ok(median(&mut times(runs, call)?))
}

impl Trial {
    fn failed(placement: Placement, why: String) -> Self {
        Self {
            placement,
            time: Err(why),
            range: None,
            runs: 0,
            note: String::new(),
        }
    }

    /// The median and the range of times, which are not none.
    fn timed(&mut self, mut times: Vec<Duration>) {
        self.time = Ok(median(&mut times));
        self.range = Some((times[0], times[times.len() - 1]));
        self.runs = times.len();
    }
}

impl Plan {
    /// Another device that `stage` may run on, for [`Plan::measure`] to
    /// try beside the one the stage was added with. [`Plan::build`] does
    /// not look at it.
    pub fn candidate(&mut self, stage: StageId, device: &Device, options: StageOptions) {
        (self.stages[stage.index()].others).push((device.clone(), options));
    }

    /// Where the plan puts every stage.
    pub fn placement(&self) -> Placement {
        self.chosen(&vec![0; self.stages.len()])
    }

    fn chosen(&self, choice: &[usize]) -> Placement {
        let stages = (self.stages.iter().zip(choice))
            .map(|(stage, &chosen)| {
                let (device, options) = stage.candidate(chosen);
                Placed::new(&stage.name, device, options)
            })
            .collect();
        Placement { stages }
    }

    /// Puts every stage where `placement` says, on the devices of this
    /// machine. It is an error for the placement to lack a stage of the
    /// plan or to name one that the plan lacks, and for a device to be
    /// missing or to be another than the one the placement was written
    /// for: `gpu0` of one machine is not `gpu0` of the next.
    pub fn place(&mut self, placement: &Placement, devices: &Devices) -> Result<(), Error> {
        let plan = |reason: String| Error::Plan { reason };
        if let Some(extra) = (placement.stages.iter())
            .find(|placed| self.stages.iter().all(|stage| stage.name != placed.stage))
        {
            return Err(plan(format!(
                "the placement has a stage '{}', and the plan has none",
                extra.stage
            )));
        }
        let mut placed_all = Vec::with_capacity(self.stages.len());
        for stage in &self.stages {
            let mut found = placement.stages.iter().filter(|p| p.stage == stage.name);
            let (Some(placed), None) = (found.next(), found.next()) else {
                return Err(plan(format!(
                    "the placement does not have the stage '{}' once",
                    stage.name
                )));
            };
            let device = devices.get(&placed.device)?;
            if device.description() != placed.description {
                return Err(Error::NoDevice {
                    device: placed.device.clone(),
                    reason: format!(
                        "it is '{}' here, and the placement of '{}' was written for '{}'",
                        device.description(),
                        placed.stage,
                        placed.description
                    ),
                });
            }
            let options = StageOptions {
                precision: Some(placed.precision),
                strict: placed.strict,
            };
            placed_all.push((device, options));
        }
        for (stage, (device, options)) in self.stages.iter_mut().zip(placed_all) {
            (stage.device, stage.options) = (device, options);
            stage.others.clear();
        }
        Ok(())
    }

    /// Times the work under every placement that the candidates of the
    /// stages allow, and each stage alone on each of its candidates.
    /// Nothing is estimated, and stages are timed together because that
    /// is how they run: devices of one machine share its memory and its
    /// cores, so the fastest device for a stage alone is not always its
    /// place in the fastest plan.
    ///
    /// For each placement the pipeline is built anew, `prepare` stores
    /// its parameters and inputs, and `work` is called once unmeasured
    /// and then `runs` times: [`Pipeline::run`] is the work of a plan that
    /// runs every stage once. Every placement is to be given the same
    /// work: `prepare` is where what the work counts starts over, and
    /// where caches are filled as the work expects them. A device that
    /// does not take its stage, or fails the work, makes a trial without
    /// a time; an error of `prepare` ends the measuring. It is an error
    /// for no placement to run.
    ///
    /// The fastest few placements are then timed again, in turns, and
    /// their times are of those runs: see [`Trial::range`] for how far the
    /// runs of one placement are apart, which is how far two placements
    /// have to be for one to be the faster.
    ///
    /// Any results are taken: a stage in `int8` is timed beside one in
    /// `f32` that is closer to the model. [`Plan::measure_qualified`]
    /// leaves out the placements whose results are not good enough.
    ///
    /// This is a step to ask for, and what it returns is to be saved:
    /// [`Plan::place`] puts a plan where a saved placement says, with no
    /// measuring. The count of placements is the product of the counts of
    /// candidates, each one built and fed in turn.
    pub fn measure(
        &self,
        runs: usize,
        prepare: impl FnMut(&mut Pipeline) -> Result<(), Error>,
        work: impl FnMut(&mut Pipeline) -> Result<(), Error>,
    ) -> Result<Measured, Error> {
        self.measure_qualified(runs, prepare, work, |_| Ok(String::new()))
    }

    /// [`Plan::measure`] of the placements whose results `qualify` takes.
    /// It is called for each placement after the first call of `work`,
    /// outside of what is timed, to read what the stages gave. Its error
    /// is why the placement is not one to choose, which makes a trial
    /// without a time; what it returns otherwise is kept as
    /// [`Trial::note`], to say how good the results are beside the time.
    pub fn measure_qualified(
        &self,
        runs: usize,
        mut prepare: impl FnMut(&mut Pipeline) -> Result<(), Error>,
        mut work: impl FnMut(&mut Pipeline) -> Result<(), Error>,
        mut qualify: impl FnMut(&mut Pipeline) -> Result<String, String>,
    ) -> Result<Measured, Error> {
        let runs = runs.max(1);
        let order = self.order()?;
        let counts: Vec<usize> = self.stages.iter().map(|s| 1 + s.others.len()).collect();
        let mut trials = Vec::<(Vec<usize>, Trial)>::new();
        // Each stage on each of its candidates: the time alone, once it
        // has run, or what its device lacks for it.
        let mut refused: HashMap<(usize, usize), String> = HashMap::new();
        let mut alone: HashMap<(usize, usize), Result<Duration, String>> = HashMap::new();

        let mut choice = vec![0; counts.len()];
        loop {
            let mut trial = Trial::failed(self.chosen(&choice), String::new());
            let known = (choice.iter().enumerate()).find_map(|(s, &c)| refused.get(&(s, c)));
            match known {
                Some(why) => trial.time = Err(why.clone()),
                None => match self.pipeline(&choice, &order) {
                    Err((stage, error)) => {
                        let why = error.to_string();
                        // What a device lacks for a stage, it lacks beside
                        // any other stage. One it refuses for another
                        // reason may be for want of the room the stages
                        // before it took: that is tried again.
                        if matches!(
                            error,
                            Error::Precision { .. }
                                | Error::Unsupported { .. }
                                | Error::HostOperations { .. }
                        ) {
                            refused.insert((stage, choice[stage]), why.clone());
                        }
                        trial.time = Err(why);
                    }
                    Ok(mut pipeline) => {
                        prepare(&mut pipeline)?;
                        let timed = (work(&mut pipeline).map_err(|error| error.to_string()))
                            .and_then(|()| qualify(&mut pipeline))
                            .and_then(|note| {
                                trial.note = note;
                                times(runs, || work(&mut pipeline))
                                    .map_err(|error| error.to_string())
                            });
                        match timed {
                            Ok(times) => trial.timed(times),
                            Err(why) => trial.time = Err(why),
                        }
                        if trial.time.is_ok() {
                            // Stages of the NPU first: one that idles for
                            // seconds while the others are timed may not
                            // run again (npu's issue #68).
                            let mut stages: Vec<usize> = (0..counts.len()).collect();
                            stages.sort_by_key(|&s| {
                                self.stages[s].candidate(choice[s]).0.kind() != DeviceKind::Npu
                            });
                            for stage in stages {
                                alone.entry((stage, choice[stage])).or_insert_with(|| {
                                    let only = [StageId::new(stage)];
                                    time(runs, || pipeline.run_only(&only))
                                        .map_err(|error| error.to_string())
                                });
                            }
                        }
                    }
                },
            };
            log::info!(
                "measured {}: {}",
                (trial.placement.stages.iter().map(Placed::short))
                    .collect::<Vec<_>>()
                    .join(", "),
                match trial.time {
                    Ok(time) => ms(time),
                    Err(ref why) => why.clone(),
                }
            );
            trials.push((choice.clone(), trial));

            // The next choice, the last stage's candidates turning fastest.
            let Some(turn) = (0..counts.len()).rev().find(|&s| choice[s] + 1 < counts[s]) else {
                break;
            };
            choice[turn] += 1;
            choice[turn + 1..].fill(0);
        }

        // Those that ran, the fastest first, each kind in the order tried.
        let by_time = |trial: &(Vec<usize>, Trial)| match trial.1.time {
            Ok(time) => (false, time),
            Err(_) => (true, Duration::ZERO),
        };
        trials.sort_by_key(by_time);
        if let Err(ref why) = trials[0].1.time {
            return Err(Error::Plan {
                reason: format!(
                    "no placement of {} ran, the first because: {why}",
                    trials.len()
                ),
            });
        }

        // The fastest few again, beside each other: a placement that was
        // timed while the machine was busier than for the others is not
        // slower for it.
        let finalists = (trials.iter().take(FINALISTS))
            .filter(|trial| trial.1.time.is_ok())
            .count();
        if finalists > 1 {
            let mut again = vec![Ok(Vec::new()); finalists];
            for round in 0..ROUNDS {
                let mut turns: Vec<usize> = (0..finalists).collect();
                if round % 2 == 1 {
                    turns.reverse();
                }
                for finalist in turns {
                    let Ok(ref mut all) = again[finalist] else {
                        continue;
                    };
                    let timed = match self.pipeline(&trials[finalist].0, &order) {
                        Err((_, error)) => Err(error),
                        Ok(mut pipeline) => {
                            prepare(&mut pipeline)?;
                            work(&mut pipeline).and_then(|()| times(runs, || work(&mut pipeline)))
                        }
                    };
                    match timed {
                        Ok(times) => all.extend(times),
                        Err(error) => again[finalist] = Err(error.to_string()),
                    }
                }
            }
            for (trial, again) in trials.iter_mut().zip(again) {
                match again {
                    Ok(times) => trial.1.timed(times),
                    Err(why) => trial.1.time = Err(format!("it ran once, and then: {why}")),
                }
            }
            trials.sort_by_key(by_time);
            if let Err(ref why) = trials[0].1.time {
                return Err(Error::Plan {
                    reason: format!("no placement ran twice, the first because: {why}"),
                });
            }
        }
        let trials: Vec<Trial> = trials.into_iter().map(|(_, trial)| trial).collect();
        let mut alone: Vec<_> = alone.into_iter().collect();
        alone.sort_by_key(|&((stage, candidate), _)| (stage, candidate));
        let alone = (alone.into_iter())
            .map(|((stage, candidate), time)| {
                let planned = &self.stages[stage];
                let (device, options) = planned.candidate(candidate);
                (Placed::new(&planned.name, device, options), time)
            })
            .collect();
        Ok(Measured {
            runs,
            trials,
            alone,
        })
    }
}
