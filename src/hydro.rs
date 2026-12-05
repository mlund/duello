//! Infinite-dilution diffusion of rigid all-atom bodies (hydrocrab). The
//! only module that names hydrocrab, so Dynamic MC and binding-mode dimers
//! share one model, one atom mapping and one set of units.

use crate::allatom::pdb_atom_name;
use crate::solution::PARTIAL_SPECIFIC_VOLUME;
use cgkitten::Atom;
use serde::{Deserialize, Serialize};

/// Å → m, for hydrocrab's SI positions.
const ANGSTROM: f64 = 1e-10;
/// m²/s → Å²/ns: 10²⁰ Å² per m², 10⁹ ns per s.
const M2_PER_S_IN_A2_PER_NS: f64 = 1e11;
/// 1/s → 1/ns.
const PER_S_IN_PER_NS: f64 = 1e-9;

/// D_t and D_r don't depend on it; hydrocrab needs one for sedimentation.
const WATER_DENSITY: f64 = 997.0; // kg/m³

/// Water is 0.3–1.8 mPa·s, glycerol 1.4 Pa·s; beyond, hydrocrab's
/// matrices break down with errors that wouldn't name the input.
const MIN_VISCOSITY: f64 = 1e-5;
const MAX_VISCOSITY: f64 = 10.0;

/// How reports name the model behind [`diffusion`].
pub const MODEL: &str = HydroModel::DEFAULT.label();

/// Why diffusion coefficients couldn't be computed.
#[derive(Clone, Debug, thiserror::Error, PartialEq)]
pub enum HydroError {
    #[error("{what} must be positive and finite, got {value}")]
    NonPositive { what: &'static str, value: f64 },
    #[error("{what} {value} is outside {min}–{max}")]
    OutOfRange {
        what: &'static str,
        value: f64,
        min: f64,
        max: f64,
    },
    #[error(
        "water viscosity is known from −8 to 150 °C, not at {:.1} °C",
        temperature - 273.15
    )]
    ViscosityRange { temperature: f64 },
    /// hydrocrab's own reason, e.g. two beads at the same position.
    #[error("hydrodynamics failed: {0}")]
    Failed(String),
}

/// D_t (Å²/ns) and D_r (1/ns), both positive and finite.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Diffusion {
    translation: f64,
    rotation: f64,
}

impl Diffusion {
    /// Given coefficients, Å²/ns and 1/ns.
    pub fn new(translation: f64, rotation: f64) -> Result<Self, HydroError> {
        Ok(Self {
            translation: positive("translational diffusion", translation)?,
            rotation: positive("rotational diffusion", rotation)?,
        })
    }

    /// From SI (m²/s, 1/s), as hydrocrab reports them; the only place
    /// diffusion coefficients change units.
    fn from_si(translation: f64, rotation: f64) -> Result<Self, HydroError> {
        Self::new(
            translation * M2_PER_S_IN_A2_PER_NS,
            rotation * PER_S_IN_PER_NS,
        )
    }

    /// D_t, Å²/ns.
    pub const fn translation(&self) -> f64 {
        self.translation
    }

    /// D_r, 1/ns, the mean of hydrocrab's rotational tensor.
    pub const fn rotation(&self) -> f64 {
        self.rotation
    }
}

/// hydrocrab's anisotropic relaxation times. Context only: rotation is
/// isotropic with D_r, so its own times are 1/(2D_r) and 1/(6D_r).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HydroContext {
    /// τ₁…τ₅, ns, longest first.
    pub relaxation_times: [f64; 5],
    /// ns; what fluorescence anisotropy would measure.
    pub harmonic_mean_relaxation_time: f64,
}

/// Temperature (K) and viscosity (Pa·s), checked once.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Solvent {
    temperature: f64,
    viscosity: f64,
}

impl Solvent {
    /// `temperature` 200–500 K; `viscosity` 10 µPa·s to 10 Pa·s.
    pub fn new(temperature: f64, viscosity: f64) -> Result<Self, HydroError> {
        let viscosity = checked_viscosity(viscosity)?;
        let temperature = within("temperature (K)", temperature, 200.0, 500.0)?;
        Ok(Self {
            temperature,
            viscosity,
        })
    }

    /// Water at `temperature`, −8 to 150 °C.
    pub fn water(temperature: f64) -> Result<Self, HydroError> {
        Self::new(temperature, water_viscosity(temperature)?)
    }

    /// K.
    pub const fn temperature(&self) -> f64 {
        self.temperature
    }

    /// Pa·s.
    pub const fn viscosity(&self) -> f64 {
        self.viscosity
    }
}

/// `viscosity` (Pa·s) if hydrocrab can use it: 10 µPa·s to 10 Pa·s.
pub(crate) fn checked_viscosity(viscosity: f64) -> Result<f64, HydroError> {
    within("viscosity (Pa·s)", viscosity, MIN_VISCOSITY, MAX_VISCOSITY)
}

/// One rigid body made of `parts` (each a molecule's atoms, in Å, in one
/// frame), at infinite dilution in `solvent`.
pub fn diffusion(parts: &[&[Atom]], solvent: &Solvent) -> Result<Diffusion, HydroError> {
    with_context(parts, solvent).map(|(d, _)| d)
}

/// As [`diffusion`], with the relaxation times Dynamic MC reports.
pub(crate) fn with_context(
    parts: &[&[Atom]],
    solvent: &Solvent,
) -> Result<(Diffusion, HydroContext), HydroError> {
    solve(parts, solvent, HydroModel::DEFAULT)
}

fn solve(
    parts: &[&[Atom]],
    solvent: &Solvent,
    model: HydroModel,
) -> Result<(Diffusion, HydroContext), HydroError> {
    let structure = hydrocrab::Structure {
        atoms: parts.iter().copied().flatten().map(hydro_atom).collect(),
    };
    let conditions = hydrocrab::Conditions {
        temperature: solvent.temperature,
        viscosity: solvent.viscosity,
        // Only sedimentation and [η] use these, never D_t or D_r, so a
        // nominal mass does; hydrocrab's s and [η] must never be reported.
        molar_mass: 25.0,                                // kg/mol
        specific_volume: PARTIAL_SPECIFIC_VOLUME * 1e-3, // cm³/g → m³/kg
        solvent_density: WATER_DENSITY,
    };
    let p = hydrocrab::compute(
        &structure,
        &model.hydrocrab(),
        &conditions,
        &Default::default(),
    )
    .map_err(|e| HydroError::Failed(e.to_string()))?;
    let context = HydroContext {
        relaxation_times: p.relaxation_times.map(|t| t / PER_S_IN_PER_NS),
        harmonic_mean_relaxation_time: p.harmonic_mean_relaxation_time / PER_S_IN_PER_NS,
    };
    let d = Diffusion::from_si(p.translational_diffusion, p.rotational_diffusion)?;
    Ok((d, context))
}

/// Water at `temperature` (K) and atmospheric pressure, Pa·s. Kestin,
/// Sokolov & Wakeham, J. Phys. Chem. Ref. Data 7, 941 (1978), Eq. (16),
/// p. 946: "Over the extended temperature range −8 °C ≤ t ≤ 150 °C ..."
///
/// ```text
/// log{μ(t)/μ(20 °C)} = (20−t)/(t+96) {1.2378 − 1.303×10⁻³(20−t)
///                      + 3.06×10⁻⁶(20−t)² + 2.55×10⁻⁸(20−t)³}
/// ```
///
/// with "the standard NBS datum μ = 1002.0 µPa s at 20 °C" (p. 941); ±0.2%.
/// Their Table 7 departs from it by up to 0.3% above 105 °C, beyond anything
/// we simulate.
fn water_viscosity(temperature: f64) -> Result<f64, HydroError> {
    let t = temperature - 273.15;
    if !(-8.0..=150.0).contains(&t) {
        return Err(HydroError::ViscosityRange { temperature });
    }
    let d = 20.0 - t;
    let log_ratio =
        d / (t + 96.0) * (1.2378 - 1.303e-3 * d + 3.06e-6 * d * d + 2.55e-8 * d * d * d);
    Ok(1002.0e-6 * 10f64.powf(log_ratio))
}

/// HYDROPRO's residue-level calculation types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HydroModel {
    /// Type 2: a shell around 4.8 Å Cα beads, extrapolated to zero minibead
    /// size. Kept to time against the default.
    #[cfg_attr(not(test), expect(dead_code, reason = "timing comparison only"))]
    ResidueShell,
    /// Type 4: 6.1 Å Cα beads directly; much faster.
    ResidueBeads,
}

impl HydroModel {
    /// Beads everywhere, so the CLI and the browser agree: the shell model
    /// takes ~5 s on one wasm thread at any size, beads 73 ms at 482
    /// residues, and they differ by ≤ 1.5% in D_t and ≤ 4% in D_r for
    /// lysozyme, less for larger proteins.
    const DEFAULT: Self = Self::ResidueBeads;

    const fn label(self) -> &'static str {
        match self {
            Self::ResidueShell => "hydrocrab residue shell (4.8 Å)",
            Self::ResidueBeads => "hydrocrab residue beads (6.1 Å)",
        }
    }

    fn hydrocrab(self) -> hydrocrab::Model {
        use hydrocrab::{Model, Primary, SigmaRange};
        match self {
            Self::ResidueShell => Model::shell(Primary::Residues, 4.8 * ANGSTROM, SigmaRange::Auto),
            Self::ResidueBeads => Model::beads(Primary::Residues, 6.1 * ANGSTROM),
        }
    }
}

/// hydrocrab selects beads by the PDB name field and record type.
fn hydro_atom(a: &Atom) -> hydrocrab::Atom {
    let position = [a.x, a.y, a.z].map(|x| x * ANGSTROM);
    hydrocrab::Atom::new(
        position,
        &pdb_atom_name(a),
        &a.res_name,
        a.record_name == "HETATM",
    )
}

/// Within `[min, max]`; NaN is outside.
pub(crate) fn within(
    what: &'static str,
    value: f64,
    min: f64,
    max: f64,
) -> Result<f64, HydroError> {
    if (min..=max).contains(&value) {
        Ok(value)
    } else {
        Err(HydroError::OutOfRange {
            what,
            value,
            min,
            max,
        })
    }
}

/// Phrased so NaN fails too.
pub(crate) fn positive(what: &'static str, value: f64) -> Result<f64, HydroError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(HydroError::NonPositive { what, value })
    }
}

/// hydrocrab on its own PDB parse: an oracle independent of our atom
/// mapping. Bead size and units restated on purpose, so a wrong constant
/// fails.
#[cfg(test)]
pub(crate) fn reference_from_pdb(pdb: &str, solvent: &Solvent) -> Diffusion {
    let structure = hydrocrab::Structure::from_pdb(pdb).unwrap();
    let conditions = hydrocrab::Conditions {
        temperature: solvent.temperature,
        viscosity: solvent.viscosity,
        molar_mass: 25.0,
        specific_volume: 0.73e-3,
        solvent_density: 997.0,
    };
    let model = hydrocrab::Model::beads(hydrocrab::Primary::Residues, 6.1e-10);
    let p = hydrocrab::compute(&structure, &model, &conditions, &Default::default()).unwrap();
    Diffusion::new(
        p.translational_diffusion * 1e11,
        p.rotational_diffusion * 1e-9,
    )
    .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::allatom::AllAtom;
    use crate::backend::test_support::{example_path, scanned_body};
    use crate::system::Source;
    use crate::Vector3;

    /// 7KTZ's atoms as a scan would place them.
    fn chymotrypsinogen() -> (String, AllAtom) {
        let path = example_path("7KTZ.pdb");
        let text = std::fs::read_to_string(&path).unwrap();
        let body = scanned_body(Source::File(&path), &[]);
        let atoms = AllAtom::new(text.as_bytes(), &[], true, &body).unwrap();
        (text, atoms)
    }

    /// Our atoms (cgkitten's parse, frame shift, name mapping) give what
    /// hydrocrab's own PDB reader gives.
    #[test]
    fn monomer_matches_hydrocrab_on_its_own_parse() {
        let (text, atoms) = chymotrypsinogen();
        let solvent = Solvent::new(293.15, 1.002e-3).unwrap();
        let ours = diffusion(&[atoms.atoms()], &solvent).unwrap();
        let expected = reference_from_pdb(&text, &solvent);
        approx::assert_relative_eq!(
            ours.translation(),
            expected.translation(),
            max_relative = 1e-9
        );
        approx::assert_relative_eq!(ours.rotation(), expected.rotation(), max_relative = 1e-9);
    }

    /// Rigidly moved copies of `atoms`.
    fn moved(atoms: &[Atom], f: impl Fn(Vector3) -> Vector3) -> Vec<Atom> {
        atoms
            .iter()
            .cloned()
            .map(|a| crate::allatom::moved(a, &f))
            .collect()
    }

    /// Two parts are one body: the same as hydrocrab on the dimer's PDB.
    #[test]
    fn two_parts_match_one_dimer_parse() {
        let (_, atoms) = chymotrypsinogen();
        let copy = moved(atoms.atoms(), |p| p + Vector3::new(80.0, 0.0, 0.0));
        let solvent = Solvent::new(298.15, 0.89e-3).unwrap();
        let ours = diffusion(&[atoms.atoms(), &copy], &solvent).unwrap();
        let dimer = crate::allatom::pdb(&[[atoms.atoms().to_vec(), copy]]);
        let expected = reference_from_pdb(&dimer, &solvent);
        approx::assert_relative_eq!(
            ours.translation(),
            expected.translation(),
            max_relative = 1e-9
        );
        approx::assert_relative_eq!(ours.rotation(), expected.rotation(), max_relative = 1e-9);
    }

    /// D is frame-free: rotating and shifting the whole dimer changes nothing.
    #[test]
    fn rigid_motion_of_the_dimer_changes_nothing() {
        let (_, atoms) = chymotrypsinogen();
        let a = atoms.atoms();
        let b = moved(a, |p| p + Vector3::new(40.0, 5.0, 0.0));
        let axis = nalgebra::Unit::new_normalize(Vector3::new(1.0, 2.0, 3.0));
        let rotation = crate::UnitQuaternion::from_axis_angle(&axis, 1.1);
        let shift = Vector3::new(-12.0, 33.0, 7.0);
        let motion = |p: Vector3| rotation * p + shift;
        let (a2, b2) = (moved(a, motion), moved(&b, motion));
        let solvent = Solvent::water(298.15).unwrap();
        let before = diffusion(&[a, &b], &solvent).unwrap();
        let after = diffusion(&[&a2, &b2], &solvent).unwrap();
        approx::assert_relative_eq!(
            after.translation(),
            before.translation(),
            max_relative = 1e-9
        );
        approx::assert_relative_eq!(after.rotation(), before.rotation(), max_relative = 1e-9);
    }

    /// Water's viscosity is only known from −8 to 150 °C (Kestin's range).
    #[test]
    fn water_outside_its_range_is_an_error() {
        for kelvin in [600.0, 264.9, 423.3, f64::NAN] {
            assert!(
                matches!(
                    Solvent::water(kelvin),
                    Err(HydroError::ViscosityRange { .. })
                ),
                "{kelvin}"
            );
        }
    }

    /// A pose that puts beads on top of each other fails with hydrocrab's
    /// reason, not a panic.
    #[test]
    fn coincident_beads_are_an_error() {
        let (_, atoms) = chymotrypsinogen();
        let solvent = Solvent::water(298.15).unwrap();
        let r = std::panic::catch_unwind(|| diffusion(&[atoms.atoms(), atoms.atoms()], &solvent))
            .expect("panicked");
        assert!(
            matches!(&r, Err(HydroError::Failed(why)) if why.contains("same position")),
            "{r:?}"
        );
    }

    /// Absurd but finite conditions fail naming the condition, not the
    /// diffusion coefficient they would overflow.
    #[test]
    fn bad_conditions_are_named() {
        for (t, eta, what) in [
            (298.15, 0.0, "viscosity (Pa·s)"),
            (298.15, f64::MIN_POSITIVE, "viscosity (Pa·s)"),
            (f64::NAN, 1e-3, "temperature (K)"),
            (f64::MAX, 1e-3, "temperature (K)"),
            // η is what a user sets; the temperature comes with the scan.
            (600.0, 0.0, "viscosity (Pa·s)"),
        ] {
            let r = Solvent::new(t, eta);
            assert!(
                matches!(&r, Err(HydroError::OutOfRange { what: w, .. }) if *w == what),
                "T={t:e}, η={eta:e}: {r:?}"
            );
        }
    }

    #[test]
    fn diffusion_rejects_non_positive_and_non_finite() {
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                Diffusion::new(bad, 1.0),
                Err(HydroError::NonPositive { .. })
            ));
            assert!(matches!(
                Diffusion::new(1.0, bad),
                Err(HydroError::NonPositive { .. })
            ));
        }
        assert!(Diffusion::new(10.98, 0.02).is_ok());
    }

    /// hydrocrab's README lysozyme, 1.098e-10 m²/s, is 10.98 Å²/ns since
    /// 1 m²/s = 10²⁰ Å² / 10⁹ ns; 2e7 /s is 0.02 /ns.
    #[test]
    fn si_converts_to_angstrom_and_nanoseconds() {
        let d = Diffusion::from_si(1.098e-10, 2.0e7).unwrap();
        approx::assert_relative_eq!(d.translation(), 10.98, max_relative = 1e-12);
        approx::assert_relative_eq!(d.rotation(), 0.02, max_relative = 1e-12);
    }

    /// Kestin, Sokolov & Wakeham (1978), Table 7, p. 947 (µPa·s). From 45 to
    /// 105 °C the table is their Eq. (16), so only its 0.1 µPa·s rounding
    /// separates us; from 0 to 40 °C it is Eq. (15), "compatible ... to 0.09%"
    /// (p. 941). Above 105 °C and at −5 °C the printed table departs from the
    /// printed Eq. (16) by up to 0.3%, within the paper's "±0.26%", so those
    /// rows can't test the port.
    #[test]
    fn water_viscosity_matches_kestin_table_7() {
        let eq16 = [(-8.0, 2421.0), (50.0, 547.1), (75.0, 378.5), (100.0, 282.1)];
        let eq15 = [(0.0, 1791.5), (20.0, 1002.0), (25.0, 890.2), (40.0, 652.7)];
        for (rows, tolerance) in [(eq16, 3e-4), (eq15, 9e-4 + 1e-4)] {
            for (celsius, micro_pa_s) in rows {
                let eta = Solvent::water(celsius + 273.15).unwrap().viscosity();
                approx::assert_relative_eq!(eta, micro_pa_s * 1e-6, max_relative = tolerance);
            }
        }
    }

    /// The 482-residue dimer stands in for a ~500-residue protein.
    fn dimer_atoms() -> Vec<Atom> {
        let (_, atoms) = chymotrypsinogen();
        let mut all = atoms.atoms().to_vec();
        all.extend(moved(atoms.atoms(), |p| p + Vector3::new(80.0, 0.0, 0.0)));
        all
    }

    /// Wall time per model, to choose the one that fits the browser budget
    /// (native here; the wasm figure comes from a Node run of hydrocrab alone).
    #[test]
    #[ignore = "timing table; run with --ignored --nocapture"]
    fn hydro_latency_table() {
        let (_, monomer) = chymotrypsinogen();
        let dimer = dimer_atoms();
        let solvent = Solvent::water(298.15).unwrap();
        println!("residues  model          ms      D_t Å²/ns  D_r 1/ns");
        for atoms in [monomer.atoms(), &dimer] {
            for model in [HydroModel::ResidueBeads, HydroModel::ResidueShell] {
                let start = std::time::Instant::now();
                let (d, _) = solve(&[atoms], &solvent, model).unwrap();
                let ms = start.elapsed().as_secs_f64() * 1e3;
                let residues = atoms.iter().filter(|a| a.name == "CA").count();
                println!(
                    "{residues:>8}  {:<12} {ms:>8.1}  {:>9.3}  {:>8.5}",
                    format!("{model:?}"),
                    d.translation(),
                    d.rotation()
                );
            }
        }
    }

    /// The default must fit 200 ms on the browser's one thread for ~500
    /// residues. Native here, with 8× margin: wasm in Node (V8, one thread)
    /// took 72.6 ms against 12.5 ms native for the 482-residue dimer (5.8×).
    #[test]
    #[ignore = "wall-clock; run on an idle machine with --ignored"]
    fn default_model_fits_the_browser_budget() {
        let atoms = dimer_atoms();
        let solvent = Solvent::water(298.15).unwrap();
        let start = std::time::Instant::now();
        diffusion(&[&atoms], &solvent).unwrap();
        let ms = start.elapsed().as_secs_f64() * 1e3;
        assert!(ms < 200.0 / 8.0, "{ms:.1} ms");
    }
}
