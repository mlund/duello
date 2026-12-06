//! Infinite-dilution diffusion of each binding mode's dimer, for comparison
//! with DLS, NMR or FCS, where dimerisation shows as a drop in D.

use super::{mode_atoms, Modes};
use crate::allatom::AllAtom;
use crate::archive::ScanArchive;
use crate::hydro::{self, Diffusion, HydroError, Solvent};
use crate::poses::TablePose;

/// A mode's dimer, and its D_t over molecule 1's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModeDiffusion {
    pub dimer: Diffusion,
    /// D_t(dimer)/D_t(molecule 1).
    pub relative: f64,
}

/// Dimer diffusion of every mode, one hydrocrab solve per [`Self::step`] so a
/// browser can spread the work over frames: the monomers first, then the
/// modes by rank. Water at the scan's temperature.
pub struct DimerDiffusion {
    atoms: [AllAtom; 2],
    poses: Vec<TablePose>,
    solvent: Solvent,
    /// One for a homodimer, whose molecules are the same.
    n_monomers: usize,
    monomers: Vec<Result<Diffusion, HydroError>>,
    modes: Vec<Result<ModeDiffusion, HydroError>>,
}

impl DimerDiffusion {
    /// `modes` must come from `scan`, and `atoms` from its scanned structures.
    ///
    /// # Errors
    /// If water's viscosity is unknown at the scan's temperature.
    pub fn new(scan: &ScanArchive, modes: &Modes, atoms: [AllAtom; 2]) -> Result<Self, HydroError> {
        let n_monomers = if scan.settings.homo_dimer { 1 } else { 2 };
        Ok(Self {
            atoms,
            poses: modes.modes.iter().map(|m| m.pose.clone()).collect(),
            solvent: Solvent::water(scan.settings.temperature)?,
            n_monomers,
            monomers: Vec::new(),
            modes: Vec::new(),
        })
    }

    /// One solve; (done, total) after it, or None once everything is done.
    pub fn step(&mut self) -> Option<(usize, usize)> {
        if self.monomers.len() < self.n_monomers {
            let atoms = self.atoms[self.monomers.len()].atoms();
            self.monomers
                .push(hydro::diffusion(&[atoms], &self.solvent));
        } else if self.modes.len() < self.poses.len() {
            let mode = self.solve_mode(&self.poses[self.modes.len()]);
            self.modes.push(mode);
        } else {
            return None;
        }
        Some(self.progress())
    }

    /// Every step at once, for the CLI.
    pub fn run(mut self) -> Self {
        while self.step().is_some() {}
        self
    }

    /// Molecule 1's, then molecule 2's unless a homodimer; as far as solved.
    pub fn monomers(&self) -> &[Result<Diffusion, HydroError>] {
        &self.monomers
    }

    /// Mode `k`'s, by rank; None until solved.
    pub fn mode(&self, k: usize) -> Option<&Result<ModeDiffusion, HydroError>> {
        self.modes.get(k)
    }

    /// The modes solved so far, by rank.
    pub fn modes(&self) -> &[Result<ModeDiffusion, HydroError>] {
        &self.modes
    }

    /// Mode `k`'s if solved without error.
    pub fn solved(&self, k: usize) -> Option<&ModeDiffusion> {
        self.mode(k)?.as_ref().ok()
    }

    /// (done, total) solves, for a progress display.
    pub fn progress(&self) -> (usize, usize) {
        let done = self.monomers.len() + self.modes.len();
        (done, self.n_monomers + self.poses.len())
    }

    /// Whether every step has run.
    pub fn is_done(&self) -> bool {
        self.monomers.len() == self.n_monomers && self.modes.len() == self.poses.len()
    }

    fn solve_mode(&self, pose: &TablePose) -> Result<ModeDiffusion, HydroError> {
        let reference = self.monomers[0].clone()?;
        let [a, b] = mode_atoms(&self.atoms, pose);
        let dimer = hydro::diffusion(&[&a, &b], &self.solvent)?;
        let relative = dimer.translation() / reference.translation();
        Ok(ModeDiffusion { dimer, relative })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::archive::StructureFile;
    use crate::backend::test_support::{example_path, scanned_body, structure_file};
    use crate::modes::export::{atom_pair, ModeExport};
    use crate::modes::{binding_modes, ModeSpec};
    use crate::system::Source;
    use std::sync::LazyLock;

    /// A planted table on `names`' bodies at 30–32 Å, so the modes have
    /// real all-atom dimers; also molecule 1's structure.
    fn scan_of(names: [&str; 2]) -> (ScanArchive, StructureFile, [AllAtom; 2]) {
        let mut scan = crate::archive::tests::archive();
        scan.settings.homo_dimer = names[0] == names[1];
        (scan.settings.rmin, scan.settings.rmax) = (30.0, 32.0);
        let body = |name| scanned_body(Source::File(&example_path(name)), &[]);
        let a = body(names[0]);
        let b = if scan.settings.homo_dimer {
            a.clone()
        } else {
            body(names[1])
        };
        scan.bodies = [a, b];
        scan.table = crate::poses::tests::planted_table(&scan);
        let files = names.map(structure_file);
        let inputs = files
            .each_ref()
            .map(|f| (f.contents.as_slice(), f.chains.as_slice()));
        let atoms = atom_pair(inputs, &scan).unwrap();
        let [file, _] = files;
        (scan, file, atoms)
    }

    /// The lysozyme homodimer, its modes and their diffusion, solved once.
    struct Solved {
        scan: ScanArchive,
        file: StructureFile,
        atoms: [AllAtom; 2],
        modes: Modes,
        diffusion: DimerDiffusion,
    }

    static LYSOZYME: LazyLock<Solved> = LazyLock::new(|| {
        let (scan, file, atoms) = scan_of(["2CDS.cif", "2CDS.cif"]);
        let modes = binding_modes(&scan, ModeSpec::default()).unwrap();
        assert!(!modes.modes.is_empty(), "the fixture should attract");
        let diffusion = DimerDiffusion::new(&scan, &modes, atoms.clone())
            .unwrap()
            .run();
        Solved {
            scan,
            file,
            atoms,
            modes,
            diffusion,
        }
    });

    fn solved_mode(d: &DimerDiffusion, k: usize) -> ModeDiffusion {
        *d.solved(k).unwrap()
    }

    /// A homodimer solves one monomer, then each mode once.
    #[test]
    fn a_homodimer_takes_one_step_per_mode_plus_its_monomer() {
        let s = &*LYSOZYME;
        let n = s.modes.modes.len();
        let mut d = DimerDiffusion::new(&s.scan, &s.modes, s.atoms.clone()).unwrap();
        assert!(!d.is_done());
        assert_eq!(d.progress(), (0, n + 1));
        let steps: Vec<_> = std::iter::from_fn(|| d.step()).collect();
        assert!(d.is_done());
        assert_eq!(d.progress(), (n + 1, n + 1));
        let expected: Vec<_> = (1..=n + 1).map(|i| (i, n + 1)).collect();
        assert_eq!(steps, expected);
        assert_eq!(d.monomers().len(), 1);
        assert!((0..n).all(|k| matches!(d.mode(k), Some(Ok(_)))));
        assert!(d.mode(n).is_none());
    }

    /// Model `k` (from 0) of a multi-model PDB.
    fn model(pdb: &str, k: usize) -> String {
        let start = format!("MODEL     {:>4}", k + 1);
        let lines = pdb.lines().skip_while(|l| *l != start).skip(1);
        let body: Vec<&str> = lines.take_while(|l| *l != "ENDMDL").collect();
        body.join("\n")
    }

    /// Hydrodynamics sees the very atoms the all-atom export writes (I4), up
    /// to the PDB's 0.001 Å coordinates (≤ 2e-5 relative here; 1e-9 when our
    /// atoms are rounded likewise).
    #[test]
    fn each_mode_is_the_exported_dimer() {
        let s = &*LYSOZYME;
        let export = ModeExport::with_modes(&s.scan, s.modes.clone(), Some(s.atoms.clone()));
        let pdb = export.allatom_pdb().unwrap();
        let water = Solvent::water(s.scan.settings.temperature).unwrap();
        for k in 0..s.modes.modes.len() {
            let expected = crate::hydro::reference_from_pdb(&model(&pdb, k), &water);
            let ours = solved_mode(&s.diffusion, k).dimer;
            approx::assert_relative_eq!(
                ours.translation(),
                expected.translation(),
                max_relative = 1e-4
            );
            approx::assert_relative_eq!(ours.rotation(), expected.rotation(), max_relative = 1e-4);
        }
    }

    /// The monomer is the one Dynamic MC moves for the same scan (I5).
    #[test]
    fn the_monomer_is_dynamic_mcs() {
        let s = &*LYSOZYME;
        let ours = s.diffusion.monomers()[0].clone().unwrap();
        let dmc = crate::dmc::reference(&s.scan, Some(&s.file), &Default::default()).unwrap();
        approx::assert_relative_eq!(ours.translation(), dmc.d_t, max_relative = 1e-12);
        approx::assert_relative_eq!(ours.rotation(), dmc.d_r, max_relative = 1e-12);
    }

    /// A dimer is larger, so slower: for touching spheres D_t falls to about
    /// 0.7 of the monomer's (Stokes radius ×1.4), never below one half.
    #[test]
    fn every_dimer_diffuses_slower_than_its_monomer() {
        let d = &LYSOZYME.diffusion;
        let monomer = d.monomers()[0].clone().unwrap();
        for k in 0..LYSOZYME.modes.modes.len() {
            let mode = solved_mode(d, k);
            assert_eq!(
                mode.relative,
                mode.dimer.translation() / monomer.translation()
            );
            assert!(
                (0.5..1.0).contains(&mode.relative),
                "mode {k}: {}",
                mode.relative
            );
            assert!(mode.dimer.rotation() < monomer.rotation());
        }
    }

    /// Lysozyme on chymotrypsinogen: both monomers, and ratios to lysozyme's.
    #[test]
    fn a_heterodimer_relates_to_molecule_one() {
        let (scan, _, atoms) = scan_of(["2CDS.cif", "7KTZ.pdb"]);
        let modes = binding_modes(&scan, ModeSpec::default()).unwrap();
        let mut d = DimerDiffusion::new(&scan, &modes, atoms).unwrap();
        // Both monomers, then mode 0.
        assert_eq!(
            d.step().map(|(_, total)| total),
            Some(2 + modes.modes.len())
        );
        d.step();
        d.step();
        let [lysozyme, chymotrypsinogen] = [0, 1].map(|i| d.monomers()[i].clone().unwrap());
        // 14 vs 26 kDa.
        assert!(chymotrypsinogen.translation() < lysozyme.translation());
        let mode = solved_mode(&d, 0);
        assert_eq!(
            mode.relative,
            mode.dimer.translation() / lysozyme.translation()
        );
    }

    /// `modes` led by a pose that puts B exactly on A.
    fn with_clash(modes: &Modes, scan: &ScanArchive) -> Modes {
        let mut modes = modes.clone();
        let mut clash = modes.modes[0].clone();
        let twist = icotable::lookup::Lookup6D::twist(&scan.table);
        let z = crate::Vector3::z();
        clash.pose = TablePose::off_grid(twist, 0.0, 0.0, [z, -z]);
        modes.modes.insert(0, clash);
        modes
    }

    /// A pose with B on top of A fails alone; the other modes still compute (I6).
    #[test]
    fn a_failing_mode_leaves_the_others() {
        let s = &*LYSOZYME;
        let modes = with_clash(&s.modes, &s.scan);
        let d = DimerDiffusion::new(&s.scan, &modes, s.atoms.clone())
            .unwrap()
            .run();
        assert!(
            matches!(d.mode(0), Some(Err(HydroError::Failed(why))) if why.contains("same position")),
            "{:?}",
            d.mode(0)
        );
        assert!((1..modes.modes.len()).all(|k| matches!(d.mode(k), Some(Ok(_)))));
    }

    const HEADER: &str = "rank,share/%,share_Ka/%,b2/Å³,n_poses,U/kT,R/Å,ω/°,ix,iy,iz,jx,jy,jz";

    /// With diffusion, the CSV gains D_t, D_r and the ratio per mode; without,
    /// it is today's.
    #[test]
    fn the_csv_gains_diffusion_columns() {
        let s = &*LYSOZYME;
        let plain = ModeExport::with_modes(&s.scan, s.modes.clone(), None);
        assert_eq!(plain.csv().lines().next(), Some(HEADER));
        let with_d =
            ModeExport::with_modes(&s.scan, s.modes.clone(), None).with_diffusion(&s.diffusion);
        let csv = with_d.csv();
        assert_eq!(csv.lines().count(), plain.csv().lines().count());
        let mut lines = csv.lines();
        let header = format!("{HEADER},D_t/(Å²/ns),D_r/(1/ns),D_t/D_t1");
        assert_eq!(lines.next(), Some(header.as_str()));
        for ((k, row), plain_row) in lines.enumerate().zip(plain.csv().lines().skip(1)) {
            let mode = solved_mode(&s.diffusion, k);
            let expected = format!(
                "{plain_row},{:.4},{:.4e},{:.4}",
                mode.dimer.translation(),
                mode.dimer.rotation(),
                mode.relative
            );
            assert_eq!(row, expected);
        }
    }

    /// A mode that failed keeps its row, with empty D cells.
    #[test]
    fn a_failed_mode_has_empty_diffusion_cells() {
        let s = &*LYSOZYME;
        let modes = with_clash(&s.modes, &s.scan);
        let d = DimerDiffusion::new(&s.scan, &modes, s.atoms.clone())
            .unwrap()
            .run();
        let csv = ModeExport::with_modes(&s.scan, modes, None)
            .with_diffusion(&d)
            .csv();
        let rows: Vec<&str> = csv.lines().skip(1).collect();
        assert!(rows[0].ends_with(",,,"), "{}", rows[0]);
        assert!(!rows[1].ends_with(','), "{}", rows[1]);
    }

    /// Until every mode is solved, the CSV is the one without diffusion, so
    /// a browser saving early writes no half-filled columns.
    #[test]
    fn an_unfinished_diffusion_adds_no_columns() {
        let s = &*LYSOZYME;
        let mut d = DimerDiffusion::new(&s.scan, &s.modes, s.atoms.clone()).unwrap();
        d.step(); // the monomer only
        let plain = ModeExport::with_modes(&s.scan, s.modes.clone(), None).csv();
        let early = ModeExport::with_modes(&s.scan, s.modes.clone(), None).with_diffusion(&d);
        assert_eq!(early.csv(), plain);
    }
}
