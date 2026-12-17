// Copyright 2024 Mikael Lund
//
// Licensed under the Apache license, version 2.0 (the "license");
// you may not use this file except in compliance with the license.
// You may obtain a copy of the license at
//
//     http://www.apache.org/licenses/license-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the license is distributed on an "as is" basis,
// without warranties or conditions of any kind, either express or implied.
// See the license for the specific language governing permissions and
// limitations under the license.

//! Ion–induced dipole energy, the part of `IonIonPolar` beyond its `IonIon`.
//!
//! Coulomb stays analytical; only this r⁻⁴e^{−2κr} term joins the short-range
//! spline, since its fast decay can't ring at the SR cutoff.

use faunus::interatomic::twobody::IsotropicTwobodyEnergy;
use faunus::interatomic::Cutoff;
use faunus::topology::{AtomKind, CustomProperty, Value};

/// Ion–induced dipole energy of one pair type, screened like the analytical Yukawa:
/// w(r) = −c·[(1+κr)e^{−κr}/r²]², the squared field of each ion on the other's α.
///
/// Cut at the pair's short-range cutoff and shifted to vanish there, so it neither
/// widens the pair's range nor jumps where it ends.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct InducedDipole {
    /// c = (to_kjmol/2)(q_i²α_j + q_j²α_i), kJ/mol·Å⁴.
    coefficient: f64,
    kappa: f64,
    cutoff: f64,
    /// w(cutoff), subtracted inside the cutoff.
    shift: f64,
}

impl InducedDipole {
    /// `to_kjmol` is the Coulomb prefactor over ε_r (kJ/mol·Å/e²); α in Å³.
    pub(crate) fn new(
        to_kjmol: f64,
        (q_i, q_j): (f64, f64),
        (alpha_i, alpha_j): (f64, f64),
        kappa: f64,
        sr_cutoff: f64,
    ) -> Self {
        let mut term = Self {
            coefficient: 0.5 * to_kjmol * coupling((q_i, q_j), (alpha_i, alpha_j)),
            kappa,
            cutoff: sr_cutoff,
            shift: 0.0,
        };
        if term.is_active() && sr_cutoff > 0.0 {
            term.shift = term.unshifted(sr_cutoff);
        }
        term
    }

    /// |w(r_c)| (kJ/mol): the energy the cut drops and the shift spreads
    /// inside it. ∞ for a pair with no range to cut at; 0 if nothing couples.
    pub(crate) fn cut_part(&self) -> f64 {
        if !self.is_active() {
            return 0.0;
        }
        self.unshifted(self.cutoff).abs()
    }

    /// Shortest cutoff (Å) whose cut-off part is within `tolerance` (kJ/mol);
    /// |w| falls monotonically, so bisection finds it.
    pub(crate) fn shortest_cutoff(&self, tolerance: f64) -> f64 {
        let exceeds = |r: f64| self.unshifted(r).abs() > tolerance;
        let mut high = 1.0;
        while exceeds(high) {
            high *= 2.0;
        }
        let mut low = high / 2.0;
        while high - low > 1e-9 * high {
            let mid = 0.5 * (low + high);
            *(if exceeds(mid) { &mut low } else { &mut high }) = mid;
        }
        high
    }

    // Also guards r = 0, where c·field² would be 0·∞.
    fn is_active(&self) -> bool {
        self.coefficient != 0.0
    }

    /// Screened field magnitude per unit charge, (1+κr)e^{−κr}/r².
    fn field(&self, r: f64) -> f64 {
        (1.0 + self.kappa * r) * (-self.kappa * r).exp() / (r * r)
    }

    fn unshifted(&self, r: f64) -> f64 {
        -self.coefficient * self.field(r).powi(2)
    }

    fn acts_at(&self, distance_squared: f64) -> bool {
        self.is_active() && distance_squared < self.cutoff * self.cutoff
    }
}

impl IsotropicTwobodyEnergy for InducedDipole {
    fn isotropic_twobody_energy(&self, distance_squared: f64) -> f64 {
        if !self.acts_at(distance_squared) {
            return 0.0;
        }
        self.unshifted(distance_squared.sqrt()) - self.shift
    }

    /// −dU/d(r²), analytic: a central difference would straddle the cutoff.
    fn isotropic_twobody_force(&self, distance_squared: f64) -> f64 {
        if !self.acts_at(distance_squared) {
            return 0.0;
        }
        let r = distance_squared.sqrt();
        let kr = self.kappa * r;
        // d/dr of the field: −e^{−κr}(κ²r² + 2κr + 2)/r³
        let dfield = -(-kr).exp() * (kr * kr + 2.0 * kr + 2.0) / r.powi(3);
        // U = −c·f², so −dU/d(r²) = c·f·f′/r
        self.coefficient * self.field(r) * dfield / r
    }
}

impl Cutoff for InducedDipole {
    fn cutoff(&self) -> f64 {
        self.cutoff
    }
    /// Zero, so the pair's overlap distance stays its short-range term's.
    fn lower_cutoff(&self) -> f64 {
        0.0
    }
}

/// q_i²α_j + q_j²α_i: each ion's charge on the other's polarizability.
fn coupling((q_i, q_j): (f64, f64), (alpha_i, alpha_j): (f64, f64)) -> f64 {
    q_i * q_i * alpha_j + q_j * q_j * alpha_i
}

/// Excess polarizability α (Å³) of each kind, from `custom: {alpha}`; 0 when absent.
///
/// # Errors
/// If an α isn't a finite number.
pub(crate) fn polarizabilities(atomkinds: &[AtomKind]) -> anyhow::Result<Vec<f64>> {
    atomkinds
        .iter()
        .map(|kind| {
            let alpha = match kind.get_property("alpha") {
                None => Some(0.0),
                Some(Value::Float(alpha)) => Some(alpha),
                Some(Value::Int(alpha)) => Some(f64::from(alpha)),
                Some(_) => None,
            };
            alpha.filter(|a| a.is_finite()).ok_or_else(|| {
                anyhow::anyhow!(
                    "atom kind {:?}: custom alpha must be a finite number (Å³)",
                    kind.name()
                )
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::{assert_abs_diff_eq, assert_relative_eq};
    use faunus::interatomic::coulomb::pairwise::Plain;
    use faunus::interatomic::coulomb::permittivity::ConstantPermittivity;
    use faunus::interatomic::twobody::{IonIon, IonIonPolar};
    use faunus::interatomic::ELECTRIC_PREFACTOR;

    const EPS_R: f64 = 78.0;
    const CUTOFF: f64 = 20.0;

    fn term(charges: (f64, f64), alphas: (f64, f64), kappa: f64) -> InducedDipole {
        InducedDipole::new(ELECTRIC_PREFACTOR / EPS_R, charges, alphas, kappa, CUTOFF)
    }

    /// `IonIonPolar − IonIon` from faunus, untruncated.
    fn oracle(charges: (f64, f64), alphas: (f64, f64), kappa: f64, r: f64) -> f64 {
        let debye = (kappa > 0.0).then(|| 1.0 / kappa);
        let ionion = IonIon::new(
            charges.0 * charges.1,
            ConstantPermittivity::new(EPS_R),
            Plain::new(f64::INFINITY, debye),
        );
        let polar = IonIonPolar::new(ionion.clone(), charges, alphas);
        polar.isotropic_twobody_energy(r * r) - ionion.isotropic_twobody_energy(r * r)
    }

    // Invariant I2: u = w(r) − w(r_c), with w the faunus polarization term.
    #[test]
    fn matches_ion_ion_polar_minus_ion_ion() {
        let cases = [
            ((1.0, -1.0), (40.0, 0.0)),
            ((1.0, 1.0), (40.0, 25.0)),
            ((-2.0, 0.5), (3.0, 100.0)),
            ((0.0, 1.0), (40.0, 0.0)),
            ((1.0, -1.0), (-10.0, 5.0)),
        ];
        for (charges, alphas) in cases {
            for kappa in [0.0, 1.0 / 8.0] {
                let u = term(charges, alphas, kappa);
                let shift = oracle(charges, alphas, kappa, CUTOFF);
                for r in [3.0, 5.5, 8.0, 12.0, 19.0] {
                    let expected = oracle(charges, alphas, kappa, r) - shift;
                    assert_relative_eq!(
                        u.isotropic_twobody_energy(r * r),
                        expected,
                        max_relative = 1e-10,
                        epsilon = 1e-14
                    );
                }
            }
        }
    }

    #[test]
    fn force_is_minus_the_derivative_in_r_squared() {
        let u = term((1.0, -2.0), (40.0, 25.0), 0.1);
        for r in [3.0f64, 7.0, 15.0] {
            let (rsq, h) = (r * r, 1e-4);
            let numeric = -(u.isotropic_twobody_energy(rsq + h)
                - u.isotropic_twobody_energy(rsq - h))
                / (2.0 * h);
            assert_relative_eq!(u.isotropic_twobody_force(rsq), numeric, max_relative = 1e-6);
        }
    }

    // Invariant I4: no jump where the pair's range ends.
    #[test]
    fn vanishes_continuously_at_the_cutoff() {
        let u = term((1.0, 1.0), (400.0, 400.0), 0.0);
        let at = |r: f64| u.isotropic_twobody_energy(r * r);
        assert!(at(5.0) < 0.0);
        assert_abs_diff_eq!(at(CUTOFF - 1e-9), 0.0, epsilon = 1e-10);
        assert_eq!(at(CUTOFF), 0.0);
        assert_eq!(at(CUTOFF + 1.0), 0.0);
        assert_eq!(u.isotropic_twobody_force(CUTOFF * CUTOFF), 0.0);
    }

    // Invariant I4: the cut-off part is what the shift removes; ∞ with no range.
    #[test]
    fn cut_part_is_the_untruncated_value_at_the_cutoff() {
        let (charges, alphas) = ((1.0, -2.0), (40.0, 25.0));
        let u = term(charges, alphas, 0.1);
        assert_relative_eq!(
            u.cut_part(),
            oracle(charges, alphas, 0.1, CUTOFF).abs(),
            max_relative = 1e-10
        );
        let unbounded = InducedDipole::new(ELECTRIC_PREFACTOR / EPS_R, charges, alphas, 0.1, 0.0);
        assert_eq!(unbounded.cut_part(), f64::INFINITY);
        assert_eq!(term((0.0, 0.0), alphas, 0.1).cut_part(), 0.0);
    }

    /// The shortest cutoff whose cut-off part fits `tolerance`, for the error message.
    #[test]
    fn shortest_cutoff_meets_the_tolerance() {
        let (charges, alphas) = ((1.0, 1.0), (400.0, 0.0));
        for kappa in [0.0, 0.1] {
            let r = term(charges, alphas, kappa).shortest_cutoff(0.01);
            assert_relative_eq!(
                oracle(charges, alphas, kappa, r).abs(),
                0.01,
                max_relative = 1e-6
            );
        }
    }

    // Invariant I3: range is the SR cutoff; no q·α coupling means no term.
    #[test]
    fn range_is_the_short_range_cutoff() {
        let u = term((1.0, 1.0), (40.0, 0.0), 0.0);
        assert_eq!((u.cutoff(), u.lower_cutoff()), (CUTOFF, 0.0));
        let neutral = term((0.0, 0.0), (40.0, 40.0), 0.0);
        assert_eq!(neutral.isotropic_twobody_energy(9.0), 0.0);
        assert_eq!(neutral.isotropic_twobody_energy(0.0), 0.0);
        // α on the charged side only: nothing to polarize opposite.
        assert_eq!(term((1.0, 0.0), (40.0, 0.0), 0.0).cut_part(), 0.0);
        assert!(term((1.0, 0.0), (0.0, 40.0), 0.0).cut_part() > 0.0);
    }
}
