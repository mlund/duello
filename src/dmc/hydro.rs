//! Infinite-dilution diffusion coefficients in simulation units.
#![cfg_attr(
    not(test),
    expect(dead_code, reason = "used by the dmc facade from Stage 5")
)]

use super::spec::HydroContext;
use super::{positive, within, DynamicsError};
use crate::allatom::{pdb_atom_name, AllAtom};
use crate::archive::{CgBody, StructureFile};
use crate::solution::PARTIAL_SPECIFIC_VOLUME;

/// Å → m, for hydrocrab's SI positions.
const ANGSTROM: f64 = 1e-10;
/// D_t and D_r don't depend on it; hydrocrab needs one for sedimentation.
const WATER_DENSITY: f64 = 997.0; // kg/m³

/// m²/s → Å²/ns: 10²⁰ Å² per m², 10⁹ ns per s.
const M2_PER_S_IN_A2_PER_NS: f64 = 1e11;
/// 1/s → 1/ns.
const PER_S_IN_PER_NS: f64 = 1e-9;

/// Water is 0.3–1.8 mPa·s, glycerol 1.4 Pa·s; beyond, hydrocrab's
/// matrices break down with errors that wouldn't name the input.
pub(super) const MIN_VISCOSITY: f64 = 1e-5;
pub(super) const MAX_VISCOSITY: f64 = 10.0;
pub(super) const VISCOSITY: &str = "viscosity (Pa·s)";

/// D_t (Å²/ns) and D_r (1/ns), both positive and finite.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Diffusion {
    translation: f64,
    rotation: f64,
}

impl Diffusion {
    pub(super) fn new(translation: f64, rotation: f64) -> Result<Self, DynamicsError> {
        Ok(Self {
            translation: positive("translational diffusion", translation)?,
            rotation: positive("rotational diffusion", rotation)?,
        })
    }

    /// From SI (m²/s, 1/s), as hydrocrab reports them; the only place
    /// diffusion coefficients change units.
    pub(super) fn from_si(translation: f64, rotation: f64) -> Result<Self, DynamicsError> {
        Self::new(
            translation * M2_PER_S_IN_A2_PER_NS,
            rotation * PER_S_IN_PER_NS,
        )
    }

    #[cfg(test)]
    /// Rigid-body hydrodynamics of `file` as scanned into `body` (same chains
    /// and coarse-graining), at `temperature` (K, 200–500) and solvent
    /// `viscosity` (Pa·s). Water's viscosity, from [`water_viscosity`], has
    /// the narrower range −8 to 150 °C.
    pub(super) fn from_structure(
        file: &StructureFile,
        body: &CgBody,
        single_bead: bool,
        temperature: f64,
        viscosity: f64,
        model: HydroModel,
    ) -> Result<Self, DynamicsError> {
        Self::with_context(file, body, single_bead, temperature, viscosity, model).map(|(d, _)| d)
    }

    /// As [`Self::from_structure`], with hydrocrab's anisotropic relaxation
    /// times for context.
    pub(super) fn with_context(
        file: &StructureFile,
        body: &CgBody,
        single_bead: bool,
        temperature: f64,
        viscosity: f64,
        model: HydroModel,
    ) -> Result<(Self, HydroContext), DynamicsError> {
        let temperature = within("temperature (K)", temperature, 200.0, 500.0)?;
        let viscosity = within(VISCOSITY, viscosity, MIN_VISCOSITY, MAX_VISCOSITY)?;
        let atoms = AllAtom::new(&file.contents, &file.chains, single_bead, body)
            .map_err(|e| DynamicsError::StructureMismatch(e.to_string()))?;
        let structure = hydrocrab::Structure {
            atoms: atoms.atoms().iter().map(hydro_atom).collect(),
        };
        let conditions = hydrocrab::Conditions {
            temperature,
            viscosity,
            // Only sedimentation and [η] use these, never D_t or D_r, so the
            // coarse-grained mass and a typical volume are enough.
            molar_mass: body.mass() / 1000.0, // g/mol → kg/mol
            specific_volume: PARTIAL_SPECIFIC_VOLUME * 1e-3, // cm³/g → m³/kg
            solvent_density: WATER_DENSITY,
        };
        let p = hydrocrab::compute(
            &structure,
            &model.hydrocrab(),
            &conditions,
            &Default::default(),
        )
        .map_err(|e| DynamicsError::Hydro(e.to_string()))?;
        let context = HydroContext {
            relaxation_times: p.relaxation_times.map(|t| t / PER_S_IN_PER_NS),
            harmonic_mean_relaxation_time: p.harmonic_mean_relaxation_time / PER_S_IN_PER_NS,
        };
        Ok((
            Self::from_si(p.translational_diffusion, p.rotational_diffusion)?,
            context,
        ))
    }

    /// D_t, Å²/ns.
    pub(super) const fn translation(&self) -> f64 {
        self.translation
    }

    /// D_r, 1/ns.
    pub(super) const fn rotation(&self) -> f64 {
        self.rotation
    }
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
pub(super) fn water_viscosity(temperature: f64) -> Result<f64, DynamicsError> {
    let t = temperature - 273.15;
    if !(-8.0..=150.0).contains(&t) {
        return Err(DynamicsError::ViscosityRange { temperature });
    }
    let d = 20.0 - t;
    let log_ratio =
        d / (t + 96.0) * (1.2378 - 1.303e-3 * d + 3.06e-6 * d * d + 2.55e-8 * d * d * d);
    Ok(1002.0e-6 * 10f64.powf(log_ratio))
}

/// HYDROPRO's residue-level calculation types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HydroModel {
    /// Type 2: a shell around 4.8 Å Cα beads, extrapolated to zero minibead size.
    ResidueShell,
    /// Type 4: 6.1 Å Cα beads directly; much faster.
    ResidueBeads,
}

impl HydroModel {
    /// Beads everywhere, so the CLI and the browser agree: the shell model
    /// takes ~5 s on one wasm thread at any size (Stage 2 measurement),
    /// beads 73 ms at 482 residues, and they differ by ≤ 1.5% in D_t and
    /// ≤ 4% in D_r for lysozyme, less for larger proteins.
    pub(super) const DEFAULT: Self = Self::ResidueBeads;

    /// How a report names the model.
    pub(super) const fn label(self) -> &'static str {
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
fn hydro_atom(a: &cgkitten::Atom) -> hydrocrab::Atom {
    let position = [a.x, a.y, a.z].map(|x| x * ANGSTROM);
    hydrocrab::Atom::new(
        position,
        &pdb_atom_name(a),
        &a.res_name,
        a.record_name == "HETATM",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::test_support::{example_path, scanned_body};
    use crate::system::Source;

    #[test]
    fn diffusion_rejects_non_positive_and_non_finite() {
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                Diffusion::new(bad, 1.0),
                Err(DynamicsError::NonPositive { .. })
            ));
            assert!(matches!(
                Diffusion::new(1.0, bad),
                Err(DynamicsError::NonPositive { .. })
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
                let eta = water_viscosity(celsius + 273.15).unwrap();
                approx::assert_relative_eq!(eta, micro_pa_s * 1e-6, max_relative = tolerance);
            }
        }
    }

    /// Eq. (16) covers −8 to 150 °C; beyond, the user must say.
    #[test]
    fn water_viscosity_outside_its_range_is_an_error() {
        for celsius in [-8.1, 150.1, f64::NAN] {
            assert!(matches!(
                water_viscosity(celsius + 273.15),
                Err(DynamicsError::ViscosityRange { .. })
            ));
        }
    }

    /// A tracked example as a session would hold it, and its scanned body.
    fn example(name: &str) -> (StructureFile, CgBody) {
        let path = example_path(name);
        let file = StructureFile {
            name: name.into(),
            contents: std::fs::read(&path).unwrap(),
            chains: vec![],
        };
        let body = scanned_body(Source::File(&path), &file.chains);
        (file, body)
    }

    /// 7KTZ plus a copy 80 Å along x as chain B: 482 residues, standing in
    /// for a ~500-residue protein with only tracked files.
    fn chymotrypsinogen_dimer() -> (StructureFile, CgBody) {
        let monomer = std::fs::read_to_string(example_path("7KTZ.pdb")).unwrap();
        let atoms: Vec<&str> = monomer.lines().filter(|l| l.starts_with("ATOM")).collect();
        let shifted = atoms.iter().map(|l| {
            let x: f64 = l[30..38].trim().parse().unwrap();
            format!("{}B{}{:8.3}{}", &l[..21], &l[22..30], x + 80.0, &l[38..])
        });
        let mut text: Vec<String> = atoms.iter().map(|l| l.to_string()).collect();
        text.push("TER".into());
        text.extend(shifted);
        text.push("END".into());
        let file = StructureFile {
            name: "7KTZ-dimer.pdb".into(),
            contents: text.join("\n").into_bytes(),
            chains: vec![],
        };
        let body = scanned_body(Source::PdbBytes(&file.contents), &file.chains);
        (file, body)
    }

    /// Bad conditions name themselves, not the diffusion they would corrupt.
    #[test]
    fn bad_conditions_are_named() {
        let (file, body) = example("7KTZ.pdb");
        let model = HydroModel::DEFAULT;
        let err = Diffusion::from_structure(&file, &body, true, 298.15, 0.0, model);
        assert!(matches!(
            err,
            Err(DynamicsError::OutOfRange {
                what: "viscosity (Pa·s)",
                ..
            })
        ));
        let err = Diffusion::from_structure(&file, &body, true, f64::NAN, 1e-3, model);
        assert!(matches!(
            err,
            Err(DynamicsError::OutOfRange {
                what: "temperature (K)",
                ..
            })
        ));
    }

    /// Our atoms (cgkitten's parse, chain filter, frame shift) give what
    /// hydrocrab's own PDB reader gives for the same file. Bead size and
    /// units are restated on purpose, so a wrong constant fails here too.
    #[test]
    fn structure_matches_hydrocrab_on_its_own_parse() {
        let (file, body) = example("7KTZ.pdb");
        let (temperature, viscosity) = (293.15, 1.002e-3);
        let model = HydroModel::ResidueBeads;
        let ours =
            Diffusion::from_structure(&file, &body, true, temperature, viscosity, model).unwrap();
        let text = std::str::from_utf8(&file.contents).unwrap();
        let structure = hydrocrab::Structure::from_pdb(text).unwrap();
        let conditions = hydrocrab::Conditions {
            temperature,
            viscosity,
            molar_mass: body.mass() / 1000.0,
            specific_volume: PARTIAL_SPECIFIC_VOLUME * 1e-3,
            solvent_density: WATER_DENSITY,
        };
        let model = hydrocrab::Model::beads(hydrocrab::Primary::Residues, 6.1e-10);
        let p = hydrocrab::compute(&structure, &model, &conditions, &Default::default()).unwrap();
        let (d_t, d_r) = (
            p.translational_diffusion * 1e11,
            p.rotational_diffusion * 1e-9,
        );
        approx::assert_relative_eq!(ours.translation(), d_t, max_relative = 1e-9);
        approx::assert_relative_eq!(ours.rotation(), d_r, max_relative = 1e-9);
    }

    /// 7KTZ ATOM lines, and the same moved 80 Å along x with chain `chain`.
    fn monomer_and_copy(chain: char) -> (Vec<String>, Vec<String>) {
        let monomer = std::fs::read_to_string(example_path("7KTZ.pdb")).unwrap();
        let atoms: Vec<String> = monomer
            .lines()
            .filter(|l| l.starts_with("ATOM"))
            .map(String::from)
            .collect();
        let copy = atoms
            .iter()
            .map(|l| {
                let x: f64 = l[30..38].trim().parse().unwrap();
                format!(
                    "{}{chain}{}{:8.3}{}",
                    &l[..21],
                    &l[22..30],
                    x + 80.0,
                    &l[38..]
                )
            })
            .collect();
        (atoms, copy)
    }

    fn file_from(name: &str, lines: Vec<String>, chains: Vec<String>) -> (StructureFile, CgBody) {
        let file = StructureFile {
            name: name.into(),
            contents: lines.join("\n").into_bytes(),
            chains,
        };
        let body = scanned_body(Source::PdbBytes(&file.contents), &file.chains);
        (file, body)
    }

    fn beads_d(file: &StructureFile, body: &CgBody) -> Diffusion {
        Diffusion::from_structure(file, body, true, 298.15, 0.89e-3, HydroModel::DEFAULT).unwrap()
    }

    /// A chain filter must leave hydrodynamics of chain B alone: same as
    /// the monomer (D is translation invariant).
    #[test]
    fn chain_filter_keeps_only_chain_b() {
        let (atoms, copy) = monomer_and_copy('B');
        let (mono_file, mono_body) = file_from("mono.pdb", atoms.clone(), vec![]);
        let mut lines = atoms;
        lines.push("TER".into());
        lines.extend(copy);
        lines.push("END".into());
        let (file, body) = file_from("dimer.pdb", lines, vec!["B".into()]);
        let (mono, only_b) = (beads_d(&mono_file, &mono_body), beads_d(&file, &body));
        approx::assert_relative_eq!(
            only_b.translation(),
            mono.translation(),
            max_relative = 1e-9
        );
        approx::assert_relative_eq!(only_b.rotation(), mono.rotation(), max_relative = 1e-9);
    }

    /// An NMR-style file: the scan coarse-grains model 1 only, so
    /// hydrodynamics must see one copy, not every model's Cα.
    #[test]
    fn multi_model_pdb_counts_one_model() {
        let (atoms, copy) = monomer_and_copy('A');
        let (mono_file, mono_body) = file_from("mono.pdb", atoms.clone(), vec![]);
        let mut lines = vec!["MODEL        1".to_string()];
        lines.extend(atoms);
        lines.extend(["ENDMDL".into(), "MODEL        2".into()]);
        lines.extend(copy);
        lines.extend(["ENDMDL".into(), "END".into()]);
        let (file, body) = file_from("nmr.pdb", lines, vec![]);
        assert_eq!(body.positions.len(), mono_body.positions.len());
        let (mono, nmr) = (beads_d(&mono_file, &mono_body), beads_d(&file, &body));
        approx::assert_relative_eq!(nmr.translation(), mono.translation(), max_relative = 1e-9);
        approx::assert_relative_eq!(nmr.rotation(), mono.rotation(), max_relative = 1e-9);
    }

    /// Absurd but finite conditions must fail naming the condition, not
    /// the diffusion coefficient they overflow, and never panic.
    #[test]
    fn extreme_conditions_are_named() {
        let (file, body) = example("7KTZ.pdb");
        let model = HydroModel::DEFAULT;
        let run = |t: f64, eta: f64| {
            std::panic::catch_unwind(|| {
                Diffusion::from_structure(&file, &body, true, t, eta, model)
            })
            .expect("panicked")
        };
        for (t, eta, what) in [
            (298.15, f64::MIN_POSITIVE, "viscosity (Pa·s)"),
            (f64::MAX, 1e-3, "temperature (K)"),
        ] {
            let r = run(t, eta);
            assert!(
                matches!(&r, Err(DynamicsError::OutOfRange { what: w, .. }) if *w == what),
                "T={t:e}, η={eta:e}: {r:?}"
            );
        }
    }

    /// Wall time of `from_structure` per structure and model, with D_t and
    /// D_r, to choose the model that fits the browser budget (native here;
    /// the wasm figure comes from a Node run of hydrocrab alone).
    #[test]
    #[ignore = "timing table; run with --ignored --nocapture"]
    fn hydro_latency_table() {
        let files = [
            example("2CDS.cif"),
            example("7KTZ.pdb"),
            chymotrypsinogen_dimer(),
        ];
        println!("structure        residues  model          ms      D_t Å²/ns  D_r 1/ns");
        for (file, body) in &files {
            for model in [HydroModel::ResidueBeads, HydroModel::ResidueShell] {
                let start = std::time::Instant::now();
                let d =
                    Diffusion::from_structure(file, body, true, 298.15, 0.89e-3, model).unwrap();
                let ms = start.elapsed().as_secs_f64() * 1e3;
                let (residues, label) = (body.positions.len(), format!("{model:?}"));
                println!(
                    "{:<16} {residues:>8}  {label:<12} {ms:>8.1}  {:>9.3}  {:>8.5}",
                    file.name,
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
        let (file, body) = chymotrypsinogen_dimer();
        let start = std::time::Instant::now();
        Diffusion::from_structure(&file, &body, true, 298.15, 0.89e-3, HydroModel::DEFAULT)
            .unwrap();
        let ms = start.elapsed().as_secs_f64() * 1e3;
        assert!(ms < 200.0 / 8.0, "{ms:.1} ms");
    }
}
