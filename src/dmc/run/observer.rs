//! Frames as they settle: into the correlator, the latest snapshots and the
//! move tallies.

use super::recorder::Recorder;
use super::{Precision, Setup};
use crate::archive::CgBody;
use crate::dmc::correlator::Correlator;
use crate::dmc::propagator::DynamicFrame;
use crate::dmc::report::{self, DynamicReport, Facts};
use crate::dmc::DynamicsError;
use crate::nbody::Frame;
use crate::structure::mass_center;
use crate::Vector3;
use std::cell::RefCell;

pub(super) struct Observer {
    correlator: Correlator,
    latest: Vec<Option<Frame>>,
    /// Move tallies at production's first frame and at the latest.
    first: Option<Tally>,
    last: Tally,
    frames: u64,
    radius_of_gyration: f64,
    recorder: Option<Recorder>,
    /// The last report: its bootstrap is costly, and only a new frame
    /// changes it, while a UI asks every frame.
    report: RefCell<Option<DynamicReport>>,
}

impl Observer {
    pub fn new(setup: &Setup, precision: Precision) -> Result<Self, DynamicsError> {
        let copies = setup.spec.copies;
        Ok(Self {
            correlator: Correlator::new(setup.n_bodies, copies, setup.schedule.frame_interval())?,
            latest: vec![None; copies],
            first: None,
            last: Tally::default(),
            frames: 0,
            radius_of_gyration: radius_of_gyration(&setup.body),
            recorder: Recorder::new(setup, precision)?,
            report: RefCell::default(),
        })
    }

    /// One readback: a frame of every copy at the same sweep.
    pub fn observe(&mut self, frames: Vec<DynamicFrame>) -> Result<(), DynamicsError> {
        let mut tally = Tally::default();
        for frame in &frames {
            // The kernel never leaves an overlap it starts free of (I7).
            if frame.old_overlaps > 0 {
                return Err(DynamicsError::Gpu(format!(
                    "{} moves started from overlapping bodies",
                    frame.old_overlaps
                )));
            }
            self.correlator.observe(frame)?;
            tally.add(frame);
        }
        if let Some(recorder) = &mut self.recorder {
            recorder.record(&frames)?;
        }
        self.report.take();
        self.first.get_or_insert(tally);
        self.last = tally;
        self.frames += 1;
        for frame in frames {
            let copy = frame.frame.copy;
            self.latest[copy] = Some(frame.frame);
        }
        Ok(())
    }

    pub fn frames(&self) -> u64 {
        self.frames
    }

    pub fn latest(&self, copy: usize) -> Option<&Frame> {
        self.latest.get(copy)?.as_ref()
    }

    pub fn trajectory(&self) -> Option<&[u8]> {
        self.recorder.as_ref().map(Recorder::bytes)
    }

    /// Production's moves: the tallies since its first frame.
    fn production(&self) -> Option<Tally> {
        let first = self.first?;
        (self.last.attempted > first.attempted).then(|| self.last - first)
    }

    fn acceptance(&self) -> Option<f64> {
        self.production()
            .map(|t| t.accepted as f64 / t.attempted as f64)
    }

    /// Accepted squared steps per attempt over the proposed 3σ², for
    /// translation and rotation: what multiplies δt if the walk's own
    /// variance sets the clock. Equals the acceptance only when acceptance
    /// doesn't depend on step size.
    pub fn step_clock(&self) -> Option<[f64; 2]> {
        self.production()
            .map(|t| t.steps.map(|s| s / (3.0 * t.attempted as f64)))
    }

    pub fn report(&self, setup: &Setup) -> DynamicReport {
        self.report
            .borrow_mut()
            .get_or_insert_with(|| self.build_report(setup))
            .clone()
    }

    fn build_report(&self, setup: &Setup) -> DynamicReport {
        let facts = Facts {
            reference: &setup.reference,
            frame_interval: setup.schedule.frame_interval(),
            equilibrated: setup.equilibrated,
            trajectory_truncated: self.recorder.as_ref().is_some_and(Recorder::truncated),
            acceptance: self.acceptance(),
            frames: self.frames,
            radius_of_gyration: self.radius_of_gyration,
            // mol/L × g/mol = g/L = mg/mL.
            concentration: setup.molarity() * setup.body.mass(),
        };
        report::build(&self.correlator.curves(), &facts)
    }
}

/// Move counts and accepted squared steps (σ² units), summed over copies.
#[derive(Clone, Copy, Debug, Default)]
struct Tally {
    accepted: u64,
    attempted: u64,
    steps: [f64; 2],
}

impl std::ops::Sub for Tally {
    type Output = Self;

    fn sub(self, earlier: Self) -> Self {
        Self {
            accepted: self.accepted - earlier.accepted,
            attempted: self.attempted - earlier.attempted,
            steps: [0, 1].map(|k| self.steps[k] - earlier.steps[k]),
        }
    }
}

impl Tally {
    fn add(&mut self, frame: &DynamicFrame) {
        self.accepted += frame.accepted;
        self.attempted += frame.attempted;
        for (sum, step) in self.steps.iter_mut().zip(frame.accepted_steps) {
            *sum += step;
        }
    }
}

/// Mass-weighted, about the mass centre, Å.
fn radius_of_gyration(body: &CgBody) -> f64 {
    let positions = || body.positions.iter().map(|&r| Vector3::from(r));
    let centre = mass_center(positions(), body.masses.iter().copied());
    let second: f64 = positions()
        .zip(&body.masses)
        .map(|(r, m)| m * (r - centre).norm_squared())
        .sum();
    (second / body.mass()).sqrt()
}
