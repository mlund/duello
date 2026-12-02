//! Window choice and straight-line fits for the Einstein relation.
//!
//! Maginn et al., LiveCoMS 1, 6324 (2019), §5.2.2, p. 8: "We recommend
//! computing the slope from a log-log plot of MSD with respect to time, which
//! should be approximately 1 in the diffusive regime". §5.2.3, p. 8: "only the
//! 'middle' of the MSD be used in the fit […] Short time must be excluded as
//! it follows a ballistic trajectory, while very long time is excluded due to
//! the increased noise. Currently, we are unaware of an objective approach for
//! defining the 'middle' region." Our rule is therefore our own and stated:
//! the longest run of lags whose local log-log slope is 1 ± 0.1, past the
//! first decade of lags.

use std::ops::RangeInclusive;

/// Half-width, in ln τ, of the neighbourhood a local slope is fitted over:
/// a quarter decade, so coarse lags with few origins don't set it alone.
const SLOPE_SPAN: f64 = std::f64::consts::LN_10 / 4.0;
const SLOPE_TOLERANCE: f64 = 0.1;
/// Fewest lags a window may hold.
const MIN_WINDOW: usize = 3;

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

/// d ln y / d ln τ at each lag, from its neighbours within [`SLOPE_SPAN`].
fn local_slopes(tau: &[f64], y: &[f64]) -> Vec<Option<f64>> {
    tau.iter()
        .map(|&t| {
            let near = tau
                .iter()
                .zip(y)
                .filter(move |(&s, &v)| (s / t).ln().abs() <= SLOPE_SPAN && v > 0.0)
                .map(|(s, v)| (s.ln(), v.ln()));
            slope(near)
        })
        .collect()
}

/// Indices of the diffusive window: the longest run of lags from `first` on
/// whose local log-log slope is within 1 ± 0.1; the earliest on ties.
pub(super) fn diffusive_window(
    tau: &[f64],
    msd: &[f64],
    first: usize,
) -> Option<RangeInclusive<usize>> {
    let diffusive: Vec<bool> = local_slopes(tau, msd)
        .iter()
        .enumerate()
        .map(|(i, s)| i >= first && s.is_some_and(|s| (s - 1.0).abs() <= SLOPE_TOLERANCE))
        .collect();
    longest_run(&diffusive).filter(|r| r.clone().count() >= MIN_WINDOW)
}

fn longest_run(flags: &[bool]) -> Option<RangeInclusive<usize>> {
    let mut best: Option<RangeInclusive<usize>> = None;
    let mut start = None;
    for (i, &flag) in flags.iter().chain([&false]).enumerate() {
        match (flag, start) {
            (true, None) => start = Some(i),
            (false, Some(s)) => {
                if best.as_ref().is_none_or(|b| i - s > b.clone().count()) {
                    best = Some(s..=i - 1);
                }
                start = None;
            }
            _ => {}
        }
    }
    best
}
