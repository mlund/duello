//! Many-body Metropolis simulation of rigid bodies interacting through a 6D table.

#[cfg(test)]
mod acceptance;
mod bead_kinds;
#[cfg(test)]
pub(crate) mod bench;
mod energy;
mod energy_stats;
mod equilibration;
mod hsy;
mod pair_cache;
mod pending;
mod radiation;
mod rdf;
mod rdf_analysis;
mod record;
mod run;
mod sampler;
mod scattering;
mod step_tuner;
#[cfg(test)]
pub(crate) mod test_tables;
pub mod trajectory;

pub(crate) use energy::{beta_of, min_box_length};
pub use energy::{PairEnergy, PairValue};
pub use energy_stats::{EnergyStats, EnergySummary};
pub use equilibration::{Criteria, Equilibration, Status};
pub use hsy::{HsyFluid, MsaOverrides};
pub use pripps::{NEUTRON_RESIDUE_FORM_FACTORS, RESIDUE_FORM_FACTORS};
pub(crate) use radiation::is_xray;
pub use radiation::{form_factors, Radiation};
pub use rdf::{PairCorrelation, RdfCurve};
pub use rdf_analysis::{Along, Fit, RdfAnalysis, G22};
pub use record::RunRecord;
#[cfg(test)]
pub(crate) use run::tests as run_tests;
pub use run::{MsaReference, NBodyRun, Progress, RunSpec, RunStats, Stage};
pub use sampler::{Frame, MoveCounter, MoveStats, Sampler, SamplerSpec};
pub use scattering::{BeadTable, Device, Scattering, ScatteringCurve};
pub use step_tuner::StepTuner;

use crate::{UnitQuaternion, Vector3};

/// Position and orientation of one rigid body; its beads follow from the
/// reference structure, which keeps the state to seven numbers per body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub position: Vector3,
    pub orientation: UnitQuaternion,
}

impl Pose {
    /// `x`, given in the body's own frame, in the lab frame.
    pub fn apply(&self, x: Vector3) -> Vector3 {
        self.position + self.orientation * x
    }
}

/// Side length in Å of the cubic box holding `n_bodies` at `molarity` (mol/L).
pub fn box_length(n_bodies: usize, molarity: f64) -> f64 {
    (n_bodies as f64 / crate::number_density(molarity)).cbrt()
}

#[cfg(test)]
mod tests {
    #[test]
    fn box_holds_the_requested_concentration() {
        // 200 bodies at 5 mM: ρ = 3.0110704e-6 Å⁻³, so L = (200/ρ)^(1/3).
        approx::assert_relative_eq!(super::box_length(200, 0.005), 404.98, max_relative = 1e-4);
    }
}
