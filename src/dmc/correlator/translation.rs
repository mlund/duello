//! Einstein fit of the MSD in the diffusive window.
//!
//! Maginn et al., LiveCoMS 1, 6324 (2019): §5.1.1, p. 7, the MSD needs
//! "unwrapped coordinates" (done in `Correlator::observe`); §4.2.1, p. 5,
//! D = ⅓(Dxx + Dyy + Dzz), and "one can test the equivalence of the three
//! terms as a check on a simulation"; §5.2.3, p. 8, report "how the region
//! was selected and how much variability in D can be attributed to the
//! choice of this region".

use super::moments::Moments;
use super::{fit, Estimate, Sampled};
use std::ops::RangeInclusive;

/// Einstein fit in the diffusive window. The system's mass centre is not
/// removed: every body has its own noise, so its drift (≈ D/N) is physical.
#[derive(Clone, Debug)]
pub(in crate::dmc) struct Translation {
    /// D_t, Å²/ns.
    pub d: Estimate,
    /// D_αα per lab axis, Å²/ns; equal for a homogeneous fluid.
    pub axes: [Estimate; 3],
    /// First and last lag fitted, ns.
    pub window: [f64; 2],
    /// D_t with the window starting half a decade earlier and later.
    pub start_shifted: [Option<f64>; 2],
}

/// D from ⟨Δr²⟩ = 2·dims·D·τ over `range`.
fn einstein(
    tau: &[f64],
    range: RangeInclusive<usize>,
    dims: f64,
    y: impl Fn(usize) -> f64,
) -> Option<f64> {
    fit::slope(range.map(|i| (tau[i], y(i)))).map(|s| s / (2.0 * dims))
}

/// D_t, then D_xx, D_yy, D_zz.
fn diffusion(m: &[Moments], tau: &[f64], range: &RangeInclusive<usize>) -> Option<[f64; 4]> {
    let axis = |a: usize| einstein(tau, range.clone(), 1.0, |i| m[i].msd_axes()[a]);
    Some([
        einstein(tau, range.clone(), 3.0, |i| m[i].msd())?,
        axis(0)?,
        axis(1)?,
        axis(2)?,
    ])
}

pub(super) fn translation(s: &Sampled) -> Option<Translation> {
    let first = s.fitted().next()?;
    let msd: Vec<f64> = s.pooled.iter().map(Moments::msd).collect();
    let window = fit::diffusive_window(s.tau, &msd, first)?;
    let [d, x, y, z] = s
        .resamples
        .estimate(s.pooled, |m| diffusion(m, s.tau, &window))?;
    Some(Translation {
        d,
        axes: [x, y, z],
        window: [s.tau[*window.start()], s.tau[*window.end()]],
        start_shifted: [-0.5, 0.5].map(|decades| shifted(s, &msd, &window, decades)),
    })
}

/// D_t with the window's start moved by `decades`, its end kept; never into
/// the excluded first decade.
fn shifted(s: &Sampled, msd: &[f64], window: &RangeInclusive<usize>, decades: f64) -> Option<f64> {
    let start = (s.tau[*window.start()] * 10f64.powf(decades)).max(s.first);
    let first = s.tau.partition_point(|&t| t < start);
    (first < *window.end()).then(|| einstein(s.tau, first..=*window.end(), 3.0, |i| msd[i]))?
}
