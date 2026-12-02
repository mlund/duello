//! Einstein fit of the MSD in the diffusive window.
//!
//! Maginn et al., LiveCoMS 1, 6324 (2019): §5.1.1, p. 7, the MSD needs
//! "unwrapped coordinates" (done in `Correlator::observe`); §4.2.1, p. 5,
//! D = ⅓(Dxx + Dyy + Dzz), and "one can test the equivalence of the three
//! terms as a check on a simulation"; §5.2.3, p. 8, report "how the region
//! was selected and how much variability in D can be attributed to the
//! choice of this region": here, D again from twice the start.

use super::fit::{Local, Window, MIN_WINDOW, PLATEAU_TOLERANCE};
use super::moments::Moments;
use super::{fit, Estimate, Sampled};
use serde::{Deserialize, Serialize};
use std::ops::RangeInclusive;

/// How far the Einstein window can be trusted as long-time diffusion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WindowCheck {
    /// On a plateau, and D from twice the start is shown within 5%:
    /// |shift| + 2 SE ≤ 5%, the shift bootstrapped in pairs.
    Confirmed,
    /// On a plateau, but D from twice the start isn't shown within 5%
    /// (moved, too noisy, too few lags, or one copy with no error): run
    /// longer, or with more copies.
    Unconfirmed,
    /// No plateau spans two doublings of the fitted lags; D is from the
    /// last lags: run longer.
    NoPlateau,
}

/// As serialized, so CSV and JSON spell it alike.
impl std::fmt::Display for WindowCheck {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Confirmed => "confirmed",
            Self::Unconfirmed => "unconfirmed",
            Self::NoPlateau => "no-plateau",
        })
    }
}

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
    pub check: WindowCheck,
    /// D_t from the first lag at twice the window's start; `None` when
    /// fewer than [`MIN_WINDOW`] lags remain.
    pub start_doubled: Option<Estimate>,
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

pub(super) fn translation(s: &Sampled, local: &Local) -> Option<Translation> {
    let first = s.fitted().next()?;
    let Window { range, plateau } = fit::plateau_window(s.tau, local, first)?;
    let [d, x, y, z] = s
        .resamples
        .estimate(s.pooled, |m| diffusion(m, s.tau, &range))?;
    let doubled = doubled(s, &range);
    let check = match &doubled {
        _ if !plateau && local.has_errors() => WindowCheck::NoPlateau,
        _ if !plateau => WindowCheck::Unconfirmed,
        Some((_, Some(shift))) if confirmed(shift) => WindowCheck::Confirmed,
        _ => WindowCheck::Unconfirmed,
    };
    let start_doubled = doubled.map(|(again, _)| again);
    Some(Translation {
        d,
        axes: [x, y, z],
        window: [s.tau[*range.start()], s.tau[*range.end()]],
        check,
        start_doubled,
    })
}

/// D_t from the first lag at twice the window's start to its end, and its
/// relative shift (D_doubled − D) / D_doubled. The shift is bootstrapped in
/// pairs: the two windows overlap, so their errors don't add independently.
/// `None` for the shift when some fit has no positive D.
fn doubled(s: &Sampled, window: &RangeInclusive<usize>) -> Option<(Estimate, Option<Estimate>)> {
    let start = s.tau.partition_point(|&t| t < 2.0 * s.tau[*window.start()]);
    let range = start..=*window.end();
    (range.clone().count() >= MIN_WINDOW).then_some(())?;
    let d = |m: &[Moments], r: RangeInclusive<usize>| einstein(s.tau, r, 3.0, |i| m[i].msd());
    let [again] = s.resamples.estimate(s.pooled, |m| Some([d(m, range.clone())?]))?;
    let shift = s.resamples.estimate(s.pooled, |m| {
        let again = d(m, range.clone()).filter(|&a| a > 0.0)?;
        Some([(again - d(m, window.clone())?) / again])
    });
    Some((again, shift.map(|[shift]| shift)))
}

/// The relative shift's whole 95% interval lies within ±5%, so more noise
/// makes confirmation harder, and no interval (one copy) never confirms.
pub(super) fn confirmed(shift: &Estimate) -> bool {
    shift
        .ci95
        .is_some_and(|[lo, hi]| lo >= -PLATEAU_TOLERANCE && hi <= PLATEAU_TOLERANCE)
}
