//! 95% intervals by resampling copies, which are independent replicas.
//!
//! Maginn et al., LiveCoMS 1, 6324 (2019), §4.2.3, p. 6: "We recommend
//! bootstrapping the uncertainties by randomly sampling which replicates are
//! included in the data analysis procedure": "Randomly select (with
//! replacement) a subset of replicate simulations", repeated "several hundred
//! times"; "this approach is typically most reliable when Nreps ≥ 20"; and
//! "We recommend using α = 0.05, corresponding to a 95% confidence interval"
//! with "the two-sided tail approach".

use super::moments::{pooled, Moments};
use super::store::Store;
use super::Estimate;
use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64;

const RESAMPLES: usize = 1000;
/// Fixed so the same run reports the same interval.
const SEED: u64 = 0x5eed;

/// Copies drawn with replacement and pooled once, shared by every estimate.
pub(super) struct Resamples {
    /// Empty with fewer than two copies: nothing to resample.
    draws: Vec<Vec<Moments>>,
}

impl Resamples {
    pub fn new(stores: &[Store]) -> Self {
        if stores.len() < 2 {
            return Self { draws: Vec::new() };
        }
        let mut rng = Pcg64::seed_from_u64(SEED);
        let draws = (0..RESAMPLES)
            .map(|_| {
                let draw: Vec<&Store> = (0..stores.len())
                    .map(|_| &stores[rng.gen_range(0..stores.len())])
                    .collect();
                pooled(&draw)
            })
            .collect();
        Self { draws }
    }

    /// `f` on `pooled`, each component with its two-sided 95% interval; no
    /// interval if `f` rejects any draw, since dropping draws would narrow it.
    pub fn estimate<const N: usize>(
        &self,
        pooled: &[Moments],
        f: impl Fn(&[Moments]) -> Option<[f64; N]>,
    ) -> Option<[Estimate; N]> {
        let value = f(pooled)?;
        let values: Option<Vec<[f64; N]>> = self.draws.iter().map(|m| f(m)).collect();
        Some(std::array::from_fn(|i| Estimate {
            value: value[i],
            ci95: values
                .as_ref()
                .and_then(|v| interval(v.iter().map(|v| v[i]).collect())),
        }))
    }

    /// `f` on every draw; empty without draws.
    pub fn map<T>(&self, f: impl Fn(&[Moments]) -> T) -> Vec<T> {
        self.draws.iter().map(|m| f(m)).collect()
    }
}

/// Standard deviation of per-draw values: a standard error. `None` if any
/// draw has no value (dropping draws would narrow it) or under two draws.
pub(super) fn spread(values: impl IntoIterator<Item = Option<f64>>) -> Option<f64> {
    let values: Vec<f64> = values.into_iter().collect::<Option<_>>()?;
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let square = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>();
    (values.len() > 1).then(|| (square / (n - 1.0)).sqrt())
}

fn interval(mut values: Vec<f64>) -> Option<[f64; 2]> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let at = |p: f64| values[(p * (values.len() - 1) as f64).round() as usize];
    Some([at(0.025), at(0.975)])
}
