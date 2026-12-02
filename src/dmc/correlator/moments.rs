//! Sums at one lag over bodies and time origins, kept per copy so copies can
//! be resampled.

use super::store::{Sample, Store};
use crate::UnitQuaternion;
use nalgebra::Matrix3;

/// Body-frame increment from `a` to `b` (I12): `Pose::apply` maps body to
/// lab, so the turn seen from the body is a⁻¹·b, not a·b⁻¹.
fn increment(a: &Sample, b: &Sample) -> UnitQuaternion {
    a.orientation.inverse() * b.orientation
}

/// ⟨P_l(u·R u)⟩ over body directions u is the character χ_l(α)/(2l+1) of the
/// turn's angle α. It needs only w² = cos²(α/2), so q ≡ −q gives the same.
fn legendre(dq: &UnitQuaternion) -> [f64; 2] {
    let cos = 2.0 * dq.w * dq.w - 1.0;
    [
        (1.0 + 2.0 * cos) / 3.0,
        (2.0 * cos + 4.0 * cos * cos - 1.0) / 5.0,
    ]
}

const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];

fn accumulate<const N: usize>(sum: &mut [f64; N], x: [f64; N]) {
    sum.iter_mut().zip(x).for_each(|(s, x)| *s += x);
}

#[derive(Clone, Debug, Default)]
pub(super) struct Moments {
    /// Body displacements summed.
    count: f64,
    /// Σ Δr_α² per lab axis.
    squared: [f64; 3],
    /// Σ χ_l(α)/(2l+1) for l = 1, 2.
    legendre: [f64; 2],
    /// Σ v_i v_j of the increment's vector part, in [`PAIRS`] order.
    outer: [f64; 6],
}

impl Moments {
    pub fn add(&mut self, origin: &[Sample], later: &[Sample]) {
        for (a, b) in origin.iter().zip(later) {
            let d = b.position - a.position;
            accumulate(&mut self.squared, [d.x * d.x, d.y * d.y, d.z * d.z]);
            let dq = increment(a, b);
            accumulate(&mut self.legendre, legendre(&dq));
            // Products of two components, so q ≡ −q gives the same.
            let v = dq.imag();
            accumulate(&mut self.outer, PAIRS.map(|(i, j)| v[i] * v[j]));
        }
        self.count += origin.len() as f64;
    }

    fn merge(&mut self, other: &Self) {
        self.count += other.count;
        accumulate(&mut self.squared, other.squared);
        accumulate(&mut self.legendre, other.legendre);
        accumulate(&mut self.outer, other.outer);
    }

    /// ⟨|Δr|²⟩.
    pub fn msd(&self) -> f64 {
        self.msd_axes().iter().sum()
    }

    /// ⟨Δr_α²⟩ per axis.
    pub fn msd_axes(&self) -> [f64; 3] {
        self.squared.map(|s| s / self.count)
    }

    /// C₁, C₂ averaged over body directions.
    pub fn legendre(&self) -> [f64; 2] {
        self.legendre.map(|s| s / self.count)
    }

    /// Q̃ = ⟨v vᵀ⟩.
    pub fn q_cov(&self) -> Matrix3<f64> {
        let mut q = Matrix3::zeros();
        for (sum, (i, j)) in self.outer.iter().zip(PAIRS) {
            q[(i, j)] = sum / self.count;
            q[(j, i)] = q[(i, j)];
        }
        q
    }
}

/// Moments summed over `stores`, at the lags every one of them has, so all
/// estimates (and every bootstrap draw) see the same lags.
pub(super) fn pooled(stores: &[&Store]) -> Vec<Moments> {
    let lags = stores.iter().map(|s| s.moments().len()).min().unwrap_or(0);
    let mut total = vec![Moments::default(); lags];
    for store in stores {
        for (sum, m) in total.iter_mut().zip(store.moments()) {
            sum.merge(m);
        }
    }
    total
}
