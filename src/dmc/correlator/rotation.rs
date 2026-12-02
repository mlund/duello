//! Rotational diffusion from body-frame increments.
//!
//! Holtbrügge & Schäfer, bioRxiv 10.1101/2025.05.27.656261v2 (2025). p. 4,
//! Eq. 5: the reorientation "in internal body coordinates" is
//! q(t, τ) = q(t)·q⁻¹(t + τ), and "The complex components q1, q2, and q3 of
//! q(t, τ) form the quaternion covariance matrix" Q̃(τ) = ⟨q_i q_j⟩_t (Eq. 6).
//! Their q(t) comes from aligning each frame onto a reference, i.e. maps lab
//! to body (our reading); duello's orientation maps body to lab, so the same
//! body-frame turn is q(t)⁻¹·q(t + τ) here (I12). The frame-invariance test
//! is what pins this down.
//!
//! p. 5, Eq. 9, after Favro, Phys. Rev. 119, 53 (1960): in principal axes
//! Q11(τ) = ¼[1 + e^(−(Dy+Dz)τ) − e^(−(Dx+Dy)τ) − e^(−(Dx+Dz)τ)], "Q22 and Q33
//! follow analogously by permuting x, y, and z". p. 6, Eq. 11 inverts it:
//! Dx(τ) = 1/(2τ)·ln[(1 − 2Q22 − 2Q33) / ((1 − 2Q11 − 2Q22)(1 − 2Q11 − 2Q33))],
//! with "Dy(τ) and Dz(τ)" by permutation, the Q_ii being eigenvalues of Q̃.

use super::moments::Moments;
use super::{Estimate, Sampled};
use nalgebra::Matrix3;

/// Beyond this Tr Q̃ (of ¾ at saturation) Eq. 11 takes logs of small,
/// noisy numbers; isotropically it is e^(−2Dτ) = ⅓.
const MAX_TRACE: f64 = 0.5;
/// C_l below this is mostly noise for the τ_l fit.
const MIN_CORRELATION: f64 = 0.1;

#[derive(Clone, Debug)]
pub(in crate::dmc) struct Rotation {
    /// D_x ≤ D_y ≤ D_z, rad²/ns: Eq. 11 in one principal frame per sample,
    /// averaged over the fitted lags with Tr Q̃ ≤ ½. A diagnostic: noise
    /// splits equal values apart, so isotropy shows as overlapping intervals.
    pub d: [Estimate; 3],
    /// Isotropic D_r, rad²/ns, from Tr Q̃ = ¾(1 − e^(−2Dτ)) (Eq. 9 summed),
    /// over the same lags; free of the ordering above.
    pub d_iso: Estimate,
    /// Relaxation times of C₁ and C₂, ns, from fitting C_l = e^(−τ/τ_l).
    pub tau1: Option<Estimate>,
    pub tau2: Option<Estimate>,
}

/// Eq. 11 for diagonal entries `q` of Q̃ in principal axes, in their order;
/// `None` where a factor under the log isn't positive.
fn eq11(q: [f64; 3], tau: f64) -> Option<[f64; 3]> {
    let one = |a: f64, b: f64| 1.0 - 2.0 * a - 2.0 * b;
    let d = |i: usize| {
        let (a, b, c) = (q[i], q[(i + 1) % 3], q[(i + 2) % 3]);
        let factors = [one(b, c), one(a, b), one(a, c)];
        // Favro's model keeps each factor in (0, 1]; noise can push two
        // negative and still give a positive ratio.
        factors
            .iter()
            .all(|&f| f > 0.0)
            .then(|| (factors[0] / (factors[1] * factors[2])).ln() / (2.0 * tau))
    };
    Some([d(0)?, d(1)?, d(2)?])
}

/// Eq. 11 on the eigenvalues of `q_cov`, ascending.
pub(super) fn diffusion(q_cov: &Matrix3<f64>, tau: f64) -> Option<[f64; 3]> {
    let e = q_cov.symmetric_eigenvalues();
    let mut d = eq11([e[0], e[1], e[2]], tau)?;
    d.sort_by(f64::total_cmp);
    Some(d)
}

/// D_x, D_y, D_z ascending, then D_iso, over `lags` of `m`. The axes are
/// those of Q̃ summed over the lags: sorting each lag's D before averaging
/// would bias the smallest low and the largest high.
fn principal(m: &[Moments], tau: &[f64], lags: &[usize]) -> Option<[f64; 4]> {
    let axes = lags
        .iter()
        .map(|&i| m[i].q_cov())
        .sum::<Matrix3<f64>>()
        .symmetric_eigen()
        .eigenvectors;
    let mut sum = [0.0; 4];
    for &i in lags {
        let q = axes.transpose() * m[i].q_cov() * axes;
        let [x, y, z] = eq11([q[(0, 0)], q[(1, 1)], q[(2, 2)]], tau[i])?;
        let iso = -(1.0 - 4.0 * q.trace() / 3.0).ln() / (2.0 * tau[i]);
        sum.iter_mut()
            .zip([x, y, z, iso])
            .for_each(|(s, d)| *s += d);
    }
    let n = lags.len() as f64;
    let mut d = sum.map(|s| s / n);
    d[..3].sort_by(f64::total_cmp);
    (n > 0.0 && d[3].is_finite()).then_some(d)
}

pub(super) fn rotation(s: &Sampled) -> Option<Rotation> {
    let eligible: Vec<usize> = s
        .fitted()
        .filter(|&i| s.pooled[i].q_cov().trace() <= MAX_TRACE)
        .collect();
    let [x, y, z, d_iso] = s
        .resamples
        .estimate(s.pooled, |m| principal(m, s.tau, &eligible))?;
    Some(Rotation {
        d: [x, y, z],
        d_iso,
        tau1: relaxation(s, 0),
        tau2: relaxation(s, 1),
    })
}

/// τ_l from −ln C_l = τ/τ_l, least squares through the origin over the
/// fitted lags where the pooled C_l is still above the noise.
fn relaxation(s: &Sampled, l: usize) -> Option<Estimate> {
    let kept: Vec<usize> = s
        .fitted()
        .filter(|&i| s.pooled[i].legendre()[l] >= MIN_CORRELATION)
        .collect();
    let [tau] = s.resamples.estimate(s.pooled, |m| {
        let (tt, tc) = kept.iter().try_fold((0.0, 0.0), |(tt, tc), &i| {
            let (t, c) = (s.tau[i], m[i].legendre()[l]);
            (c > 0.0).then(|| (tt + t * t, tc - t * c.ln()))
        })?;
        (tc > 0.0).then(|| [tt / tc])
    })?;
    Some(tau)
}
