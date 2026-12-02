//! Multiple-tau store of raw poses. Level k holds every M^k-th frame, so lags
//! at level k are j·M^k frames (j < M) and every stored origin is used.
//! Poses are never averaged across frames: averaging positions before
//! squaring biases the MSD, and averaging quaternions depends on their sign.

use super::moments::Moments;
use crate::{UnitQuaternion, Vector3};
use std::collections::VecDeque;

/// Decimation factor between levels.
pub(super) const M: usize = 8;

/// One body as sampled: unwrapped centre and orientation.
#[derive(Clone, Copy, Debug)]
pub(super) struct Sample {
    pub position: Vector3,
    pub orientation: UnitQuaternion,
}

#[derive(Default)]
struct Level {
    /// The last M − 1 samples, oldest first.
    recent: VecDeque<Vec<Sample>>,
    received: u64,
}

impl Level {
    fn keep(&mut self, samples: Vec<Sample>) {
        if self.recent.len() == M - 1 {
            self.recent.pop_front();
        }
        self.recent.push_back(samples);
    }
}

/// One copy's levels and its moments at every lag so far.
#[derive(Default)]
pub(super) struct Store {
    levels: Vec<Level>,
    moments: Vec<Moments>,
}

/// Frames separating the two ends of lag `index`.
pub(super) fn lag_frames(index: usize) -> u64 {
    let (level, j) = (index / (M - 1), index % (M - 1) + 1);
    j as u64 * (M as u64).pow(level as u32)
}

impl Store {
    pub fn moments(&self) -> &[Moments] {
        &self.moments
    }

    /// Frames pushed so far.
    pub fn frames(&self) -> u64 {
        self.levels.first().map_or(0, |l| l.received)
    }

    /// Correlates `samples` with every stored origin, level by level, while
    /// the level forwards it.
    pub fn push(&mut self, samples: Vec<Sample>) {
        let mut k = 0;
        loop {
            if self.levels.len() == k {
                self.levels.push(Level::default());
            }
            self.correlate(k, &samples);
            let level = &mut self.levels[k];
            level.received += 1;
            // Forwarding every M-th (not the first) keeps a new level from
            // cascading the same sample into levels without end.
            if !level.received.is_multiple_of(M as u64) {
                level.keep(samples);
                return;
            }
            level.keep(samples.clone());
            k += 1;
        }
    }

    fn correlate(&mut self, k: usize, samples: &[Sample]) {
        let first = k * (M - 1);
        let stored = self.levels[k].recent.len();
        if self.moments.len() < first + stored {
            self.moments.resize_with(first + stored, Moments::default);
        }
        for (j, origin) in self.levels[k].recent.iter().rev().enumerate() {
            self.moments[first + j].add(origin, samples);
        }
    }
}
