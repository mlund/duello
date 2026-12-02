//! Window choice and straight-line fits for the Einstein relation.
//!
//! Maginn et al., LiveCoMS 1, 6324 (2019), §5.2.2, p. 8: "We recommend
//! computing the slope from a log-log plot of MSD with respect to time, which
//! should be approximately 1 in the diffusive regime". §5.2.3, p. 8: "only the
//! 'middle' of the MSD be used in the fit […] Short time must be excluded as
//! it follows a ballistic trajectory, while very long time is excluded due to
//! the increased noise. Currently, we are unaware of an objective approach for
//! defining the 'middle' region." Our rule is therefore our own and stated:
//! the window starts at the earliest lag, past the first decade, from which
//! every later fitted lag has a local log-log slope of 1 ± 0.1 and a local
//! D_eff = ⅙ dMSD/dτ within 5% of the start's (each bound widened to two
//! bootstrap standard errors, as the last lags have few origins), over at
//! least two
//! doublings of τ. The slope alone isn't enough: crowding bends the MSD so
//! gently that it stays within 1 ± 0.1 while D_eff still falls by a
//! quarter. Two doublings, because a trend under 5% per window hides in a
//! short one, and doubling the start must leave a doubling to fit.

use super::bootstrap::spread;
use std::ops::RangeInclusive;

/// Half-width, in ln τ, of the neighbourhood a local slope is fitted over:
/// a quarter decade, so coarse lags with few origins don't set it alone.
const SLOPE_SPAN: f64 = std::f64::consts::LN_10 / 4.0;
const SLOPE_TOLERANCE: f64 = 0.1;
/// Relative spread of D_eff that counts as a plateau; the agreed step and
/// window tolerance.
pub(super) const PLATEAU_TOLERANCE: f64 = 0.05;
/// A plateau spans this factor in τ at least.
const PLATEAU_SPAN: f64 = 4.0;
/// Fewest lags a window may hold.
pub(super) const MIN_WINDOW: usize = 3;

/// Per lag: the log-log slope of the MSD and its rate dMSD/dτ, each with
/// its bootstrap standard error.
pub(super) struct Local {
    pub slopes: Vec<Option<f64>>,
    pub slope_errors: Vec<Option<f64>>,
    pub rates: Vec<Option<f64>>,
    /// Each bootstrap draw's rates: two lags' rates share replicas, so
    /// their difference has its own error, not the two combined.
    pub rate_draws: Vec<Vec<Option<f64>>>,
}

impl Local {
    /// Bootstrap errors exist (two copies or more).
    pub fn has_errors(&self) -> bool {
        !self.rate_draws.is_empty()
    }

    /// Standard error of rate `j` − rate `i`, paired within each draw.
    fn difference_error(&self, i: usize, j: usize) -> Option<f64> {
        let difference = |d: &Vec<Option<f64>>| Some(d[j]? - d[i]?);
        spread(self.rate_draws.iter().map(difference))
    }
}

/// The Einstein window and whether it sits on a plateau.
pub(super) struct Window {
    pub range: RangeInclusive<usize>,
    pub plateau: bool,
}

/// Least-squares slope of `y` on `x`, with an intercept.
pub(super) fn slope(points: impl IntoIterator<Item = (f64, f64)>) -> Option<f64> {
    let (mut n, mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (x, y) in points {
        n += 1.0;
        sx += x;
        sy += y;
        sxx += x * x;
        sxy += x * y;
    }
    let spread = sxx - sx * sx / n;
    (n >= 2.0 && spread > 0.0).then(|| (sxy - sx * sy / n) / spread)
}

/// The lags each local slope is fitted over: those within [`SLOPE_SPAN`]
/// and the two neighbours (the last lags of a run are sparse). Sorted lags
/// make each a contiguous range; it depends on τ alone, so bootstrap draws
/// share it.
pub(super) fn neighbourhoods(tau: &[f64]) -> Vec<RangeInclusive<usize>> {
    let ln: Vec<f64> = tau.iter().map(|t| t.ln()).collect();
    (0..tau.len())
        .map(|i| {
            let lo = ln
                .partition_point(|&l| l < ln[i] - SLOPE_SPAN)
                .min(i.saturating_sub(1));
            let hi = ln.partition_point(|&l| l <= ln[i] + SLOPE_SPAN) - 1;
            lo..=hi.max((i + 1).min(tau.len() - 1))
        })
        .collect()
}

/// Per lag, d ln y / d ln τ and dy/dτ over its neighbourhood's y > 0.
pub(super) fn slopes_and_rates(
    tau: &[f64],
    near: &[RangeInclusive<usize>],
    y: &[f64],
) -> [Vec<Option<f64>>; 2] {
    let local = |f: fn(f64) -> f64| -> Vec<Option<f64>> {
        near.iter()
            .map(|r| {
                slope(
                    r.clone()
                        .filter(|&j| y[j] > 0.0)
                        .map(|j| (f(tau[j]), f(y[j]))),
                )
            })
            .collect()
    };
    [local(f64::ln), local(|x| x)]
}

/// From `first` to the last lag: the window from the plateau's onset, or,
/// with no plateau, the last [`MIN_WINDOW`] lags, flagged.
pub(super) fn plateau_window(tau: &[f64], local: &Local, first: usize) -> Option<Window> {
    let last = tau.len().checked_sub(1)?;
    let latest = (last + 1).checked_sub(MIN_WINDOW).filter(|&l| l >= first)?;
    let onset = (first..=latest)
        .take_while(|&i| PLATEAU_SPAN * tau[i] <= tau[last])
        .find(|&i| on_plateau(local, i));
    Some(Window {
        range: onset.unwrap_or(latest)..=last,
        plateau: onset.is_some(),
    })
}

/// From lag `i` on, no slope shown off one by more than [`SLOPE_TOLERANCE`]
/// and no rate shown off lag `i`'s by more than [`PLATEAU_TOLERANCE`]:
/// each bound widens to two standard errors, as this only places the
/// window; whether D holds is the start-doubling check's to confirm.
fn on_plateau(local: &Local, i: usize) -> bool {
    let Some(start) = local.rates[i].filter(|&r| r > 0.0) else {
        return false;
    };
    let near_one = |j: usize| {
        let se = local.slope_errors[j].unwrap_or(0.0);
        local.slopes[j].is_some_and(|s| within(s - 1.0, SLOPE_TOLERANCE, se))
    };
    let flat = |j: usize| {
        let se = local.difference_error(i, j).unwrap_or(0.0);
        local.rates[j].is_some_and(|r| within(r - start, PLATEAU_TOLERANCE * start, se))
    };
    (i..local.rates.len()).all(|j| near_one(j) && flat(j))
}

/// |`delta`| within `bound`, or within two standard errors `se` if wider.
fn within(delta: f64, bound: f64, se: f64) -> bool {
    delta.abs() <= bound.max(2.0 * se)
}
