//! The dynamic trajectory (format 2): unwrapped positions, capped in size.

use super::{Precision, Setup};
use crate::dmc::propagator::DynamicFrame;
use crate::dmc::DynamicsError;
use crate::nbody::trajectory::{DynamicHeader, TrajectoryHeader, TrajectoryWriter};
use crate::nbody::{Frame, Pose};

pub(super) struct Recorder {
    writer: TrajectoryWriter<Vec<u8>>,
    cap: u64,
    truncated: bool,
}

impl Recorder {
    /// `None` unless the spec asks for a trajectory.
    pub fn new(setup: &Setup, precision: Precision) -> Result<Option<Self>, DynamicsError> {
        if !setup.spec.record_trajectory {
            return Ok(None);
        }
        let writer = TrajectoryWriter::new(&header(setup, precision), Vec::new())
            .map_err(|e| DynamicsError::BadStart(format!("trajectory header: {e}")))?;
        Ok(Some(Self {
            writer,
            cap: setup.spec.max_trajectory_bytes,
            truncated: false,
        }))
    }

    /// One readback, whole or not at all, so every recorded sweep has all
    /// copies; nothing more once the cap is reached.
    pub fn record(&mut self, frames: &[DynamicFrame]) -> Result<(), DynamicsError> {
        let bytes = (self.writer.record_bytes() * frames.len()) as u64;
        let room = self.cap.saturating_sub(self.writer.sink().len() as u64);
        if self.truncated || bytes > room {
            self.truncated = true;
            return Ok(());
        }
        for frame in frames {
            self.writer
                .append(&unwrapped(frame))
                .map_err(|e| DynamicsError::Gpu(format!("recording a frame: {e}")))?;
        }
        Ok(())
    }

    pub fn bytes(&self) -> &[u8] {
        self.writer.sink()
    }

    pub fn truncated(&self) -> bool {
        self.truncated
    }
}

/// Displacements need positions continuous across the box (I9).
fn unwrapped(frame: &DynamicFrame) -> Frame {
    let f = &frame.frame;
    Frame {
        copy: f.copy,
        sweep: f.sweep,
        box_length: f.box_length,
        poses: (0..f.poses.len())
            .map(|i| Pose {
                position: frame.unwrapped(i),
                orientation: f.poses[i].orientation,
            })
            .collect(),
    }
}

fn header(setup: &Setup, precision: Precision) -> TrajectoryHeader {
    let schedule = &setup.schedule;
    let reference = &setup.reference;
    TrajectoryHeader {
        n_bodies: setup.n_bodies,
        protein_molarity: setup.molarity(),
        sweeps_per_frame: schedule.stride(),
        // Sweeps before the first frame; the equilibration before them
        // was the equilibrium run's.
        equilibration_sweeps: schedule.burn_in(),
        equilibrated: setup.equilibrated,
        reference: setup.body.clone(),
        settings: setup.settings.clone(),
        translation: None,
        rotation: None,
        dynamics: Some(DynamicHeader {
            time_step: schedule.sweep_time(),
            d_t: reference.d_t,
            d_r: reference.d_r,
            viscosity: reference.viscosity,
            model: reference.model.clone(),
            precision: precision.name().into(),
        }),
    }
}
