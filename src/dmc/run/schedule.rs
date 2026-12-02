//! Physical times turned into whole sweeps, once (I9).

use crate::dmc::spec::DynamicSpec;
use crate::dmc::{positive, within, DynamicsError};

/// Far below 2⁶⁴ sweeps, and where f64 still counts sweeps exactly.
const MAX_SWEEPS: f64 = (1u64 << 52) as f64;

/// Frame k is at sweep `burn_in + k·stride`, k = 0..=intervals; frame 0
/// is production's first origin.
#[derive(Clone, Copy, Debug)]
pub(super) struct Schedule {
    burn_in: u64,
    stride: u64,
    intervals: u64,
    sweep_time: f64,
}

impl Schedule {
    /// `sweep_time` is Δt per sweep, ns. The frame stride is the nearest
    /// whole number of sweeps to `spec.frame_interval`, at least one;
    /// production is the nearest whole number of strides, at least one.
    pub(super) fn new(spec: &DynamicSpec, sweep_time: f64) -> Result<Self, DynamicsError> {
        let sweep_time = positive("time step", sweep_time)?;
        let burn_in = within("burn-in (ns)", spec.burn_in, 0.0, f64::MAX)?;
        let interval = positive("frame interval", spec.frame_interval)?;
        let production = positive("production time", spec.production)?;
        let stride = (interval / sweep_time).round().max(1.0);
        let intervals = (production / (stride * sweep_time)).round().max(1.0);
        // A burn-in asked for is at least one sweep (I8).
        let sweeps = (burn_in / sweep_time).round();
        let burn_in = if burn_in > 0.0 {
            sweeps.max(1.0)
        } else {
            sweeps
        };
        let sweeps = burn_in + stride * intervals;
        within("run length (sweeps)", sweeps, 1.0, MAX_SWEEPS)?;
        Ok(Self {
            burn_in: burn_in as u64,
            stride: stride as u64,
            intervals: intervals as u64,
            sweep_time,
        })
    }

    pub(super) const fn burn_in(&self) -> u64 {
        self.burn_in
    }

    pub(super) const fn frame(&self, k: u64) -> u64 {
        self.burn_in + k * self.stride
    }

    /// Frames per copy, the first origin included.
    pub(super) const fn frames(&self) -> u64 {
        self.intervals + 1
    }

    pub(super) const fn end(&self) -> u64 {
        self.frame(self.intervals)
    }

    pub(super) const fn stride(&self) -> u64 {
        self.stride
    }

    pub(super) const fn sweep_time(&self) -> f64 {
        self.sweep_time
    }

    /// The realised frame interval, ns: what every lag time uses.
    pub(super) fn frame_interval(&self) -> f64 {
        self.stride as f64 * self.sweep_time
    }
}
