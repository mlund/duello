//! What a dynamic run is asked for, and the reference diffusion it derives
//! its steps from.

use super::clock::Dynamics;
use super::DynamicsError;
use crate::allatom::AllAtom;
use crate::archive::{CgBody, ScanArchive, StructureFile};
use crate::hydro::{self, Diffusion, HydroContext, Solvent};
use serde::{Deserialize, Serialize};

/// Inputs of a dynamic run; serde, so a session can save them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DynamicSpec {
    /// Independent copies, one GPU workgroup each. The bootstrap wants
    /// ≥ 20 (Maginn et al. 2019, §4.2.3); equilibrated frames are
    /// replicated to fill them. The default, 48, about fills an Apple M4:
    /// twice 24's copies for some 10% more time per sweep.
    pub copies: usize,
    /// ns of dynamics before observing, so replicas of one start decorrelate.
    pub burn_in: f64,
    /// ns observed.
    pub production: f64,
    /// ns between frames, as asked; realised as a whole number of sweeps.
    pub frame_interval: f64,
    /// δt, ns; by default σ_t = 0.5 Å unless rotation needs less.
    pub time_step: Option<f64>,
    /// Pa·s; by default water at the scan's temperature.
    pub viscosity: Option<f64>,
    /// D_t (Å²/ns) and D_r (1/ns) instead of hydrodynamics.
    pub diffusion: Option<[f64; 2]>,
    pub seed: u64,
    pub record_trajectory: bool,
    /// Recording stops before this many bytes; the report says so.
    pub max_trajectory_bytes: u64,
    /// Cosolute contact energy added to every pair; off by default.
    pub contact: crate::contact::CosoluteContact,
}

impl Default for DynamicSpec {
    fn default() -> Self {
        Self {
            copies: 48,
            burn_in: 50.0,
            production: 500.0,
            frame_interval: 0.1,
            time_step: None,
            viscosity: None,
            diffusion: None,
            seed: 1,
            record_trajectory: false,
            max_trajectory_bytes: 256 << 20,
            contact: Default::default(),
        }
    }
}

/// Infinite-dilution diffusion and the steps it sets; computed once, so a
/// preview and the run it launches agree.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DynamicReference {
    /// Å²/ns.
    pub d_t: f64,
    /// 1/ns, the mean of hydrocrab's rotational tensor.
    pub d_r: f64,
    /// Pa·s; None only when the D's were given and water's η is unknown
    /// at the scan's temperature.
    pub viscosity: Option<f64>,
    /// δt, ns; also the time per sweep (the proposal clock).
    pub time_step: f64,
    /// Å per axis.
    pub translation_sigma: f64,
    /// rad per axis of the rotation vector.
    pub rotation_sigma: f64,
    /// Where D_t and D_r came from.
    pub model: String,
    pub hydro_context: Option<HydroContext>,
}

/// What a supplied diffusion is called in reports.
const GIVEN: &str = "given";

/// D_t and D_r for `archive`'s molecule, and the steps they give. The only
/// place hydrodynamics runs. `structure` is the scanned file with its
/// chains; it isn't needed when `spec.diffusion` is given.
///
/// # Errors
/// [`DynamicsError::NoStructure`] without either; a structure that doesn't
/// coarse-grain into the scanned body; bad viscosity, temperature or step.
pub fn reference(
    archive: &ScanArchive,
    structure: Option<&StructureFile>,
    spec: &DynamicSpec,
) -> Result<DynamicReference, DynamicsError> {
    // One temperature for kT, η and hydrodynamics (I5).
    let temperature = archive.settings.temperature;
    let (diffusion, model, context, viscosity) = match (spec.diffusion, structure) {
        (Some([t, r]), _) => {
            let viscosity = given_diffusion_viscosity(spec.viscosity, temperature)?;
            (Diffusion::new(t, r)?, GIVEN.to_string(), None, viscosity)
        }
        (None, Some(file)) => {
            let solvent = match spec.viscosity {
                Some(eta) => Solvent::new(temperature, eta)?,
                None => Solvent::water(temperature)?,
            };
            let body = &archive.bodies[0];
            let single_bead = archive.settings.single_bead;
            let (d, context) = structure_diffusion(file, body, single_bead, &solvent)?;
            let model = hydro::MODEL.to_string();
            (d, model, Some(context), Some(solvent.viscosity()))
        }
        (None, None) => return Err(DynamicsError::NoStructure),
    };
    let dynamics = match spec.time_step {
        Some(dt) => Dynamics::new(diffusion, dt)?,
        None => Dynamics::with_default_step(diffusion)?,
    };
    Ok(DynamicReference {
        d_t: diffusion.translation(),
        d_r: diffusion.rotation(),
        viscosity,
        time_step: dynamics.sweep_time(),
        translation_sigma: dynamics.translation_sigma(),
        rotation_sigma: dynamics.rotation_sigma(),
        model,
        hydro_context: context,
    })
}

/// Given D's need no η, so no temperature limit; it only scales the
/// microviscosity, and is left out when water's is unknown at `temperature`.
fn given_diffusion_viscosity(
    viscosity: Option<f64>,
    temperature: f64,
) -> Result<Option<f64>, DynamicsError> {
    Ok(match viscosity {
        Some(eta) => Some(hydro::checked_viscosity(eta)?),
        None => Solvent::water(temperature).ok().map(|s| s.viscosity()),
    })
}

/// Rigid-body hydrodynamics of `file` as scanned into `body` (same chains
/// and coarse-graining).
fn structure_diffusion(
    file: &StructureFile,
    body: &CgBody,
    single_bead: bool,
    solvent: &Solvent,
) -> Result<(Diffusion, HydroContext), DynamicsError> {
    let atoms = AllAtom::new(&file.contents, &file.chains, single_bead, body)
        .map_err(|e| DynamicsError::StructureMismatch(e.to_string()))?;
    Ok(hydro::with_context(&[atoms.atoms()], solvent)?)
}

impl DynamicReference {
    /// The steps from this reference's own D's and δt, not hydrodynamics
    /// again, so a launch uses what was previewed.
    pub(super) fn dynamics(&self) -> Result<Dynamics, DynamicsError> {
        Dynamics::new(Diffusion::new(self.d_t, self.d_r)?, self.time_step)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nbody::run_tests::archive;

    /// D_t = 10 Å²/ns, D_r = 0.02 /ns, δt = 0.01 ns: σ_t = √0.2 Å,
    /// σ_r = √(2·0.02·0.01) = 0.02 rad (I3); η defaults to water at the
    /// scan's 298.15 K, 0.8900 mPa·s (Kestin Table 7 at 25 °C: 890.2 µPa·s).
    #[test]
    fn a_diffusion_override_skips_hydrodynamics() {
        let spec = DynamicSpec {
            diffusion: Some([10.0, 0.02]),
            time_step: Some(0.01),
            ..DynamicSpec::default()
        };
        let r = reference(&archive(true, &["X"]), None, &spec).unwrap();
        assert_eq!((r.d_t, r.d_r, r.time_step), (10.0, 0.02, 0.01));
        approx::assert_relative_eq!(r.translation_sigma, 0.2f64.sqrt(), max_relative = 1e-12);
        approx::assert_relative_eq!(r.rotation_sigma, 0.02, max_relative = 1e-12);
        approx::assert_relative_eq!(r.viscosity.unwrap(), 890.2e-6, max_relative = 1e-3);
        assert!(r.hydro_context.is_none());
    }

    /// η only scales the reported microviscosity when D's are given, so
    /// it is checked but not required.
    #[test]
    fn a_given_diffusion_checks_but_does_not_need_viscosity() {
        let spec = DynamicSpec {
            diffusion: Some([10.0, 0.02]),
            viscosity: Some(-1.0),
            ..DynamicSpec::default()
        };
        let r = reference(&archive(true, &["X"]), None, &spec);
        assert!(matches!(r, Err(DynamicsError::OutOfRange { .. })), "{r:?}");
        let mut hot = archive(true, &["X"]);
        hot.settings.temperature = 450.0;
        let spec = DynamicSpec {
            viscosity: None,
            ..spec
        };
        assert_eq!(reference(&hot, None, &spec).unwrap().viscosity, None);
    }

    /// Only hydrocrab limits the temperature; given D's and η don't need it.
    #[test]
    fn a_given_diffusion_and_viscosity_take_any_temperature() {
        let spec = DynamicSpec {
            diffusion: Some([10.0, 0.02]),
            viscosity: Some(1e-3),
            ..DynamicSpec::default()
        };
        let mut hot = archive(true, &["X"]);
        hot.settings.temperature = 520.0;
        assert_eq!(reference(&hot, None, &spec).unwrap().viscosity, Some(1e-3));
    }

    #[test]
    fn without_structure_or_override_there_is_no_reference() {
        let r = reference(&archive(true, &["X"]), None, &DynamicSpec::default());
        assert_eq!(r, Err(DynamicsError::NoStructure));
    }

    /// The test archive with 2CDS as its scanned body, at 298.15 K.
    fn lysozyme() -> (ScanArchive, StructureFile) {
        use crate::backend::test_support::{example_path, scanned_body};
        let path = example_path("2CDS.cif");
        let file = StructureFile {
            name: "2CDS.cif".into(),
            contents: std::fs::read(&path).unwrap(),
            chains: vec![],
        };
        let body = scanned_body(crate::system::Source::File(&path), &file.chains);
        let mut archive = archive(true, &["X"]);
        archive.bodies = [body.clone(), body];
        (archive, file)
    }

    /// The facade adds nothing to the shared hydrodynamics (I5): same T,
    /// water η at that T, same model.
    #[test]
    fn hydrodynamics_follow_the_scan() {
        let (archive, file) = lysozyme();
        let r = reference(&archive, Some(&file), &DynamicSpec::default()).unwrap();
        let water = Solvent::water(298.15).unwrap();
        let atoms = AllAtom::new(&file.contents, &[], true, &archive.bodies[0]).unwrap();
        let d = hydro::diffusion(&[atoms.atoms()], &water).unwrap();
        assert_eq!(
            (r.d_t, r.d_r, r.viscosity),
            (d.translation(), d.rotation(), Some(water.viscosity()))
        );
        assert_eq!(r.model, hydro::MODEL);
        let context = r.hydro_context.unwrap();
        assert!(context
            .relaxation_times
            .iter()
            .all(|&t| t > 1.0 && t < 100.0));
    }

    #[test]
    fn another_molecule_is_a_mismatch() {
        use crate::backend::test_support::example_path;
        let (archive, _) = lysozyme();
        let other = StructureFile {
            name: "7KTZ.pdb".into(),
            contents: std::fs::read(example_path("7KTZ.pdb")).unwrap(),
            chains: vec![],
        };
        let r = reference(&archive, Some(&other), &DynamicSpec::default());
        assert!(
            matches!(r, Err(DynamicsError::StructureMismatch(_))),
            "{r:?}"
        );
    }
}
