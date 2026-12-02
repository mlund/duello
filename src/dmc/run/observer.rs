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
    /// Accepted and attempted moves, summed over copies, at production's
    /// first frame and at the latest.
    first: Option<[u64; 2]>,
    last: [u64; 2],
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
            last: [0; 2],
            frames: 0,
            radius_of_gyration: radius_of_gyration(&setup.body),
            recorder: Recorder::new(setup, precision)?,
            report: RefCell::default(),
        })
    }

    /// One readback: a frame of every copy at the same sweep.
    pub fn observe(&mut self, frames: Vec<DynamicFrame>) -> Result<(), DynamicsError> {
        let mut tally = [0u64; 2];
        for frame in &frames {
            // The kernel never leaves an overlap it starts free of (I7).
            if frame.old_overlaps > 0 {
                return Err(DynamicsError::Gpu(format!(
                    "{} moves started from overlapping bodies",
                    frame.old_overlaps
                )));
            }
            self.correlator.observe(frame)?;
            tally[0] += frame.accepted;
            tally[1] += frame.attempted;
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

    fn acceptance(&self) -> Option<f64> {
        let first = self.first?;
        let attempted = self.last[1] - first[1];
        (attempted > 0).then(|| (self.last[0] - first[0]) as f64 / attempted as f64)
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
