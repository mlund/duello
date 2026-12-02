//! Step sizes and the proposal clock.
//!
//! One clock: each body gets one attempt per sweep, with σ² = 2·D·δt per axis
//! for translation and for the rotation vector, so a sweep is δt of physical
//! time. Fixed for a whole run; there is no tuner.
#![cfg_attr(
    not(test),
    expect(dead_code, reason = "used by the dmc facade from Stage 5")
)]

use super::hydro::Diffusion;
use super::{positive, DynamicsError};

/// Default σ_t, Å: small next to protein contacts, yet few sweeps per ns.
const DEFAULT_TRANSLATION_SIGMA: f64 = 0.5;
/// Default cap on σ_r, rad: proteins stay translation-limited (lysozyme
/// turns ~0.02 rad per step), small, fast-turning bodies get a shorter step.
const DEFAULT_ROTATION_SIGMA: f64 = 0.1;

/// Proposal sizes and the time per sweep, all from one δt.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Dynamics {
    translation_sigma: f64,
    rotation_sigma: f64,
    sweep_time: f64,
}

impl Dynamics {
    /// `time_step` δt in ns.
    pub(super) fn new(diffusion: Diffusion, time_step: f64) -> Result<Self, DynamicsError> {
        Self::from_step(diffusion, positive("time step", time_step)?)
    }

    /// The longest δt with σ_t ≤ 0.5 Å and σ_r ≤ 0.1 rad (the smaller of
    /// the two steps), so the default never fails on rotation.
    pub(super) fn with_default_step(diffusion: Diffusion) -> Result<Self, DynamicsError> {
        let translation = DEFAULT_TRANSLATION_SIGMA.powi(2) / (2.0 * diffusion.translation());
        let rotation = DEFAULT_ROTATION_SIGMA.powi(2) / (2.0 * diffusion.rotation());
        Self::from_step(diffusion, translation.min(rotation))
    }

    /// The only place σ and Δt are derived. A rotation vector beyond π/4
    /// (as σ_t < L/4) would no longer be a small, diffusive turn.
    /// Each value is re-checked: extreme D's can overflow δt to 0 or σ to ∞.
    fn from_step(diffusion: Diffusion, dt: f64) -> Result<Self, DynamicsError> {
        let dt = positive("time step", dt)?;
        let translation_sigma = positive(
            "translation step",
            (2.0 * diffusion.translation() * dt).sqrt(),
        )?;
        let rotation_sigma = positive("rotation step", (2.0 * diffusion.rotation() * dt).sqrt())?;
        if rotation_sigma >= std::f64::consts::FRAC_PI_4 {
            return Err(DynamicsError::RotationTooLarge {
                sigma: rotation_sigma,
            });
        }
        Ok(Self {
            translation_sigma,
            rotation_sigma,
            sweep_time: dt,
        })
    }

    /// Steps must stay well inside the box: the kernel refuses any step with
    /// an axis of L − 2·`contact` or more, since it can't tell which image
    /// such a step passes (dmc.wgsl, `crosses_contact`). At 4σ_t below that,
    /// about 2·10⁻⁴ of moves are refused for length alone.
    pub(super) fn check_box(&self, box_length: f64, contact: f64) -> Result<(), DynamicsError> {
        if 4.0 * self.translation_sigma < box_length - 2.0 * contact {
            Ok(())
        } else {
            Err(DynamicsError::StepTooLarge {
                sigma: self.translation_sigma,
                box_length,
            })
        }
    }

    /// σ_t per axis, Å.
    pub(super) const fn translation_sigma(&self) -> f64 {
        self.translation_sigma
    }

    /// σ_r per axis of the rotation vector, rad.
    pub(super) const fn rotation_sigma(&self) -> f64 {
        self.rotation_sigma
    }

    /// Δt per sweep, ns; the proposal clock.
    pub(super) const fn sweep_time(&self) -> f64 {
        self.sweep_time
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// About lysozyme's: D_t = 10 Å²/ns, D_r = 0.02 /ns.
    fn lysozyme_like() -> Diffusion {
        Diffusion::new(10.0, 0.02).unwrap()
    }

    /// D_t = 10 Å²/ns, D_r = 0.02 /ns, δt = 0.01 ns: σ_t = √(2·10·0.01) = √0.2,
    /// σ_r = √(2·0.02·0.01) = 0.02, and one sweep is δt.
    #[test]
    fn sigmas_and_sweep_time_follow_one_time_step() {
        let d = lysozyme_like();
        let clock = Dynamics::new(d, 0.01).unwrap();
        approx::assert_relative_eq!(
            clock.translation_sigma(),
            0.2f64.sqrt(),
            max_relative = 1e-12
        );
        approx::assert_relative_eq!(clock.rotation_sigma(), 0.02, max_relative = 1e-12);
        approx::assert_relative_eq!(clock.sweep_time(), 0.01, max_relative = 1e-12);
    }

    /// σ_t = 0.5 Å needs δt = 0.25/(2·10) = 0.0125 ns, so σ_r = √(5e-4).
    #[test]
    fn default_step_moves_half_an_angstrom() {
        let clock = Dynamics::with_default_step(lysozyme_like()).unwrap();
        approx::assert_relative_eq!(clock.translation_sigma(), 0.5, max_relative = 1e-12);
        approx::assert_relative_eq!(clock.sweep_time(), 0.0125, max_relative = 1e-12);
        approx::assert_relative_eq!(clock.rotation_sigma(), 5e-4f64.sqrt(), max_relative = 1e-12);
    }

    /// 4σ_t = 2 Å reaches L − 2·contact at L = 2 Å without contact, 12 Å with 5 Å.
    #[test]
    fn step_too_large_for_the_box() {
        let clock = Dynamics::with_default_step(lysozyme_like()).unwrap();
        assert!(matches!(
            clock.check_box(2.0, 0.0),
            Err(DynamicsError::StepTooLarge { .. })
        ));
        assert!(clock.check_box(2.01, 0.0).is_ok());
        assert!(clock.check_box(12.0, 5.0).is_err());
        assert!(clock.check_box(12.01, 5.0).is_ok());
    }

    /// A rotation vector much beyond π/4 is no longer a small diffusive
    /// turn: D_r = 100 /ns at δt = 0.1 ns gives σ_r = √20 ≈ 4.5 rad.
    #[test]
    fn rotation_step_too_large() {
        let d = Diffusion::new(10.0, 100.0).unwrap();
        assert!(matches!(
            Dynamics::new(d, 0.1),
            Err(DynamicsError::RotationTooLarge { .. })
        ));
    }

    /// The default never fails on rotation: δt is the smaller of the steps
    /// giving σ_t = 0.5 Å and σ_r = 0.1 rad. D_t = 0.01, D_r = 100: δt =
    /// min(0.25/0.02, 0.01/200) = 5e-5 ns, so σ_r = 0.1 and σ_t = √(2·0.01·5e-5)
    /// = 1e-3 Å.
    #[test]
    fn default_step_respects_fast_rotation() {
        let clock = Dynamics::with_default_step(Diffusion::new(0.01, 100.0).unwrap()).unwrap();
        approx::assert_relative_eq!(clock.sweep_time(), 5e-5, max_relative = 1e-12);
        approx::assert_relative_eq!(clock.rotation_sigma(), 0.1, max_relative = 1e-12);
        approx::assert_relative_eq!(clock.translation_sigma(), 1e-3, max_relative = 1e-12);
    }

    /// Extreme D's can overflow δt to 0 or σ to ∞; the default step is then
    /// an error, never a non-finite step.
    #[test]
    fn default_step_for_extreme_diffusion() {
        for (d_t, d_r) in [(f64::MAX, 1.0), (1e-310, 1e-310), (1e-310, 1.0)] {
            let d = Diffusion::new(d_t, d_r).unwrap();
            if let Ok(c) = Dynamics::with_default_step(d) {
                let all = [c.translation_sigma(), c.rotation_sigma(), c.sweep_time()];
                assert!(
                    all.iter().all(|x| x.is_finite() && *x > 0.0),
                    "{d_t:e}: {c:?}"
                );
            }
        }
    }

    #[test]
    fn time_step_must_be_positive() {
        let d = lysozyme_like();
        for bad in [0.0, -0.01, f64::NAN] {
            assert!(Dynamics::new(d, bad).is_err());
        }
    }
}
