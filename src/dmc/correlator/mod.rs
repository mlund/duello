//! Mean-square displacement and rotational correlations of a dynamic run,
//! from frames at a fixed realised interval (I9).

mod bootstrap;
mod fit;
mod moments;
mod rotation;
mod store;
mod translation;

use super::propagator::DynamicFrame;
use super::{positive, within, DynamicsError};
use bootstrap::Resamples;
use moments::{pooled, Moments};
use nalgebra::Matrix3;
pub(super) use rotation::Rotation;
use store::{lag_frames, Sample, Store};
pub(super) use translation::Translation;
pub use translation::WindowCheck;

/// Accumulates every copy's frames; [`Correlator::curves`] averages them.
pub(super) struct Correlator {
    n_bodies: usize,
    frame_interval: f64,
    stores: Vec<Store>,
    /// Each copy's last sweep, and the sweeps between frames once known.
    last_sweep: Vec<Option<u64>>,
    stride: Option<u64>,
}

/// Averages over bodies, origins and copies at one lag.
#[derive(Clone, Debug)]
pub(super) struct LagPoint {
    /// Proposal-clock time, ns.
    pub tau: f64,
    /// ⟨|Δr|²⟩, Å².
    pub msd: f64,
    /// Local ⅙ dMSD/dτ (Å²/ns) and d ln MSD / d ln τ, which pick the
    /// Einstein window; see `fit`.
    pub d_eff: Option<f64>,
    pub msd_slope: Option<f64>,
    /// ⟨P₁⟩ and ⟨P₂⟩ of body-fixed directions, averaged over directions.
    pub c1: f64,
    pub c2: f64,
    /// Quaternion covariance Q̃ of body-frame increments.
    pub q_cov: Matrix3<f64>,
    /// D_x ≤ D_y ≤ D_z at this lag (Eq. 11), rad²/ns.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "per-lag diagnostic; reports carry the fitted D's")
    )]
    pub rotation_d: Option<[f64; 3]>,
}

/// A value with its 95% interval over copies; no interval from one copy.
#[derive(Clone, Debug)]
pub(super) struct Estimate {
    pub value: f64,
    pub ci95: Option<[f64; 2]>,
}

#[derive(Clone, Debug)]
pub(super) struct Curves {
    pub lags: Vec<LagPoint>,
    /// `None` until some window of lags is diffusive. Fits use lags past the
    /// first decade that the shortest copy spans [`MIN_SPANS`] times, so a
    /// copy that lags behind holds every fit back.
    pub translation: Option<Translation>,
    /// `None` until some such lag has Tr Q̃ ≤ ½.
    pub rotation: Option<Rotation>,
}

impl Correlator {
    /// # Errors
    /// When there are no bodies, copies aren't 1–65 535, or the interval
    /// isn't positive.
    pub fn new(n_bodies: usize, copies: usize, frame_interval: f64) -> Result<Self, DynamicsError> {
        positive("bodies", n_bodies as f64)?;
        // One GPU workgroup per copy, and a dispatch dimension holds 65 535.
        within("copies", copies as f64, 1.0, 65_535.0)?;
        Ok(Self {
            n_bodies,
            frame_interval: positive("frame interval", frame_interval)?,
            stores: (0..copies).map(|_| Store::default()).collect(),
            last_sweep: vec![None; copies],
            stride: None,
        })
    }

    /// Takes the next frame of `frame.frame.copy`; each copy's frames must
    /// arrive in order at the fixed interval.
    ///
    /// # Errors
    /// When the frame's copy or body count doesn't match this run, or its
    /// sweep isn't one stride after the copy's last; nothing changes then.
    pub fn observe(&mut self, frame: &DynamicFrame) -> Result<(), DynamicsError> {
        let samples = self.unwrap(frame)?;
        let copy = frame.frame.copy;
        if copy >= self.stores.len() {
            return Err(mismatch(format!("copy {copy} of {}", self.stores.len())));
        }
        self.stride = self.checked_stride(copy, frame.frame.sweep)?;
        self.last_sweep[copy] = Some(frame.frame.sweep);
        self.stores[copy].push(samples);
        Ok(())
    }

    /// Every lag's time assumes frames one fixed stride apart (I9).
    fn checked_stride(&self, copy: usize, sweep: u64) -> Result<Option<u64>, DynamicsError> {
        let Some(last) = self.last_sweep[copy] else {
            return Ok(self.stride);
        };
        let step = sweep.checked_sub(last).filter(|&s| s > 0);
        match (step, self.stride) {
            (Some(step), None) => Ok(Some(step)),
            (Some(step), Some(stride)) if step == stride => Ok(Some(stride)),
            _ => Err(mismatch(format!(
                "copy {copy} jumped from sweep {last} to {sweep}, not by {:?}",
                self.stride
            ))),
        }
    }

    /// MSD needs unwrapped centres (I9): wrapped ones jump at the box edge.
    fn unwrap(&self, frame: &DynamicFrame) -> Result<Vec<Sample>, DynamicsError> {
        let poses = &frame.frame.poses;
        if poses.len() != self.n_bodies || frame.images.len() != self.n_bodies {
            return Err(mismatch(format!(
                "{} poses and {} images for {} bodies",
                poses.len(),
                frame.images.len(),
                self.n_bodies
            )));
        }
        Ok((0..self.n_bodies)
            .map(|i| Sample {
                position: frame.unwrapped(i),
                orientation: poses[i].orientation,
            })
            .collect())
    }

    pub fn curves(&self) -> Curves {
        let stores: Vec<&Store> = self.stores.iter().collect();
        let pooled = pooled(&stores);
        let tau: Vec<f64> = (0..pooled.len())
            .map(|i| lag_frames(i) as f64 * self.frame_interval)
            .collect();
        let run = self.stores.iter().map(Store::frames).min().unwrap_or(0);
        let covered = (0..tau.len())
            .take_while(|&i| MIN_SPANS * lag_frames(i) <= run)
            .count();
        let resamples = Resamples::new(&self.stores);
        let local = local(&tau[..covered], &pooled, &resamples);
        let sampled = Sampled {
            pooled: &pooled,
            tau: &tau[..covered],
            resamples: &resamples,
            first: 10.0 * self.frame_interval,
        };
        // Beyond the fitted lags, no local values: they'd lean on lags the
        // fit leaves out.
        let at = |v: &[Option<f64>], i: usize| v.get(i).copied().flatten();
        Curves {
            translation: translation::translation(&sampled, &local),
            rotation: rotation::rotation(&sampled),
            lags: (0..pooled.len())
                .map(|i| {
                    let d_eff = at(&local.rates, i).map(|r| r / 6.0);
                    lag_point(&pooled[i], tau[i], d_eff, at(&local.slopes, i))
                })
                .collect(),
        }
    }
}

/// Fits use only lags each copy's run spans this many times over. Longer
/// lags have a few origins each, all overlapping, yet would sit far out on
/// the τ axis of an unweighted fit. Maginn et al. (2019, §5.2.3, p. 8)
/// exclude "very long time […] due to the increased noise" without a rule;
/// this one is ours.
const MIN_SPANS: u64 = 10;

/// What every fit reads: pooled moments, the times of the lags fits may
/// use (see [`MIN_SPANS`]) and the shared bootstrap draws.
struct Sampled<'a> {
    pooled: &'a [Moments],
    tau: &'a [f64],
    resamples: &'a Resamples,
    /// The first decade of lags is left out of every fit.
    first: f64,
}

/// MSD slopes and rates over the fitted lags `tau`, the slopes' errors and
/// the rates of every draw (rates are compared in pairs), from one pass.
fn local(tau: &[f64], pooled: &[Moments], resamples: &Resamples) -> fit::Local {
    let near = fit::neighbourhoods(tau);
    let curves = |m: &[Moments]| {
        let msd: Vec<f64> = m[..tau.len()].iter().map(Moments::msd).collect();
        fit::slopes_and_rates(tau, &near, &msd)
    };
    let [slopes, rates] = curves(pooled);
    let (slope_draws, rate_draws): (Vec<_>, Vec<_>) = resamples
        .map(curves)
        .into_iter()
        .map(|[s, r]| (s, r))
        .unzip();
    let slope_errors = (0..tau.len())
        .map(|k| bootstrap::spread(slope_draws.iter().map(|s| s[k])))
        .collect();
    fit::Local {
        slopes,
        slope_errors,
        rates,
        rate_draws,
    }
}

impl Sampled<'_> {
    /// Indices of the lags fits may use.
    fn fitted(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.tau.len()).filter(|&i| self.tau[i] >= self.first)
    }
}

fn lag_point(m: &Moments, tau: f64, d_eff: Option<f64>, msd_slope: Option<f64>) -> LagPoint {
    let [c1, c2] = m.legendre();
    let q_cov = m.q_cov();
    LagPoint {
        tau,
        msd: m.msd(),
        d_eff,
        msd_slope,
        c1,
        c2,
        rotation_d: rotation::diffusion(&q_cov, tau),
        q_cov,
    }
}

fn mismatch(what: String) -> DynamicsError {
    DynamicsError::FrameMismatch(what)
}

#[cfg(test)]
mod tests;
