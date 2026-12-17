//! Self-contained two-body scan.
//!
//! Holds everything needed to view a scan or run a many-body simulation from
//! it without the original PDB: the 6D table, the coarse-grained bodies, and
//! the derived PMF and virial results.

use crate::icoscan::{ScanParams, ScanResult};
use crate::nbody::RunSpec;
use crate::report::{compute_pmf, PmfPoint};
use crate::structure::Structure;
use crate::{Subdivision, Table6DAdaptive, VirialCoeff};
use anyhow::{ensure, Result};
use faunus::topology::AtomKind;
use serde::{Deserialize, Serialize};

/// The scan settings shared by the web tool and the CLI, recorded with a scan.
///
/// Not exhaustive. CLI-only inputs that also shape the table are not recorded:
/// fixed dielectric, pKa overrides, hydrophobic scaling, chain selection,
/// locator, and spline grid type/energy cap. A `--top` file is kept in
/// [`ScanArchive::topology_yaml`]; it replaces coarse-graining, so `model` is
/// then `"custom topology"` and `ph` has no meaning.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScanSettings {
    pub ph: f64,
    pub model: String,
    pub single_bead: bool,
    pub rmin: f64,
    /// `rmin` came from bead overlap ([`crate::steric::auto_rmin`]) at scan start.
    /// Defaulted, as older trajectory headers had an explicit one.
    #[serde(default)]
    pub rmin_auto: bool,
    pub rmax: f64,
    pub dr: f64,
    #[serde(alias = "molarity")]
    pub ionic_strength: f64,
    pub temperature: f64,
    pub max_ndiv: usize,
    pub gradient_threshold: f64,
    pub grid_size: usize,
    pub homo_dimer: bool,
    /// Angular mesh scheme of the table. Defaulted so trajectory headers
    /// (JSON) written before it existed still read.
    #[serde(default)]
    pub subdivision: Subdivision,
    /// Yukawa truncation (Å), shifted to vanish there; None = untruncated.
    /// Defaulted, so older bundles read as untruncated, which they were.
    #[serde(default)]
    pub coulomb_cutoff: Option<f64>,
}

/// Energy backend that filled a scan's table. A result, not an input, so it
/// sits on [`ScanArchive`] rather than in [`ScanSettings`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ScanBackend {
    /// Exact pair potentials on the CPU.
    Reference,
    /// Splined short range and exact Yukawa, CPU SIMD.
    Simd,
    /// Splined short range and exact Yukawa, GPU pair kernel.
    Gpu,
    /// Short-range maps (trilinear, so slightly biased) and exact Yukawa, GPU.
    Grid(crate::backend::grid::GridSpec),
}

/// Coarse-grained rigid body in its own frame (mass center at origin).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CgBody {
    pub positions: Vec<[f64; 3]>,
    pub masses: Vec<f64>,
    pub charges: Vec<f64>,
    pub radii: Vec<f64>,
    /// Atom kind name per bead, e.g. residue names for single-bead models.
    pub kinds: Vec<String>,
    /// From the titration that set `charges`; None for fixed-charge (XYZ) input.
    /// Skipped when None so existing many-body trajectory headers still read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multipole: Option<Multipole>,
}

/// Titration moments about the mass centre; owned here so the session format
/// doesn't follow cgkitten's.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Multipole {
    /// ⟨Z⟩
    pub charge: f64,
    /// ⟨Z²⟩
    pub charge_sq: f64,
    /// ⟨|μ|⟩, e·Å
    pub dipole: f64,
    /// ⟨μ²⟩, (e·Å)²
    pub dipole_sq: f64,
    /// ⟨‖Θ‖⟩, e·Å² (traceless, Frobenius norm)
    pub quadrupole: f64,
    /// ⟨‖Θ‖²⟩, (e·Å²)²
    pub quadrupole_sq: f64,
}

impl Multipole {
    /// C = ⟨Z²⟩ − ⟨Z⟩²: how readily the net charge responds to a field.
    pub fn capacitance(&self) -> f64 {
        self.charge.mul_add(-self.charge, self.charge_sq).max(0.0)
    }
}

/// One log line per titrated molecule.
impl std::fmt::Display for Multipole {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "Z = {:.2} e, C = {:.2} e², ⟨|μ|⟩ = {:.1} eÅ",
            self.charge,
            self.capacitance(),
            self.dipole
        )
    }
}

impl From<&cgkitten::Multipole> for Multipole {
    fn from(m: &cgkitten::Multipole) -> Self {
        Self {
            charge: m.charge,
            charge_sq: m.charge_sq,
            dipole: m.dipole,
            dipole_sq: m.dipole_sq,
            quadrupole: m.quadrupole,
            quadrupole_sq: m.quadrupole_sq,
        }
    }
}

/// A finished two-body scan; saved and loaded via [`crate::bundle`].
#[derive(Clone, Debug)]
pub struct ScanArchive {
    pub settings: ScanSettings,
    pub backend: ScanBackend,
    pub table: Table6DAdaptive<f32>,
    pub bodies: [CgBody; 2],
    pub points: Vec<PmfPoint>,
    pub virial: VirialCoeff,
    pub topology_yaml: String,
    /// Cosolute contact areas on `table`'s layout, if the scan tabulated them.
    pub contact: crate::contact::ScanContact,
}

/// The web app's inputs, so opening a session restores the user's work;
/// inputs only, never results. Empty when the CLI saved it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Session {
    /// What the tabs showed when saved; None from the CLI, whose scan
    /// settings then stand in.
    pub inputs: Option<ScanSettings>,
    /// Input structures as loaded, so Onebody can be restored.
    pub structures: Vec<StructureFile>,
    /// Indices into `structures` of the scanned pair; None if made elsewhere.
    pub scanned: Option<[usize; 2]>,
    /// What a free-salt estimate assumed; None if the ionic strength was entered.
    pub estimate: Option<FreeSaltEstimate>,
    /// Many-body inputs last used with this scan.
    pub run: Option<RunSpec>,
    /// Cosolute contact energy the two-body results were last shown with.
    pub contact: crate::contact::CosoluteContact,
}

/// A structure file as loaded, e.g. a PDB or mmCIF.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StructureFile {
    pub name: String,
    pub contents: Vec<u8>,
    /// Chain IDs to keep when coarse-graining; empty keeps all, so a file
    /// saved that way keeps meaning "all chains".
    pub chains: Vec<String>,
}

/// Inputs to [`crate::solution::free_salt`]; the charge and volume come from
/// the scanned body.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FreeSaltEstimate {
    /// mol/L
    pub reservoir: f64,
    /// mol/L
    pub protein_molarity: f64,
}

impl ScanArchive {
    /// Packages a finished scan; its table already carries the metadata (tail
    /// fit, temperature, point group) that consumers need.
    pub(crate) fn from_scan(
        settings: ScanSettings,
        params: &ScanParams,
        scan: ScanResult,
        bodies: [&Structure; 2],
        multipoles: [Option<Multipole>; 2],
        kinds: &[AtomKind],
        topology_yaml: String,
    ) -> Result<Self> {
        let pmf = compute_pmf(&scan.samples, bodies, params.homo_dimer)?;
        let [a, b] = [0, 1].map(|i| CgBody {
            multipole: multipoles[i].clone(),
            ..CgBody::new(bodies[i], kinds)
        });
        Ok(Self {
            settings,
            backend: scan.backend,
            table: scan.table,
            bodies: [a, b],
            points: pmf.points,
            virial: pmf.virial,
            topology_yaml,
            contact: Default::default(),
        })
    }

    /// Molecular weights in g/mol.
    pub fn molar_masses(&self) -> (f64, f64) {
        (self.bodies[0].mass(), self.bodies[1].mass())
    }

    /// Net charges in elementary charges.
    pub fn net_charges(&self) -> (f64, f64) {
        (self.bodies[0].net_charge(), self.bodies[1].net_charge())
    }
}

/// Mass, charge and XYZ are derived rather than stored, so they always describe
/// the beads a simulation will use.
impl CgBody {
    /// `structure`'s beads as a scan stores them, kinds named by `kinds`.
    pub fn new(structure: &Structure, kinds: &[AtomKind]) -> Self {
        Self {
            positions: structure.pos.iter().map(|p| [p.x, p.y, p.z]).collect(),
            masses: structure.masses.clone(),
            charges: structure.charges.clone(),
            radii: structure.radii.clone(),
            kinds: structure
                .atom_ids
                .iter()
                .map(|&id| kinds[id].name().to_string())
                .collect(),
            multipole: None,
        }
    }

    pub fn mass(&self) -> f64 {
        self.masses.iter().sum()
    }

    pub fn net_charge(&self) -> f64 {
        self.charges.iter().sum()
    }

    /// Same layout as [`Structure::to_xyz`].
    pub fn to_xyz(&self) -> String {
        xyz_string(
            self.positions.len(),
            self.kinds.iter().zip(self.positions.iter().copied()),
        )
    }
}

/// XYZ text (Å), shared by body and many-body trajectory topologies.
pub(crate) fn xyz_string<'a>(
    n_atoms: usize,
    atoms: impl Iterator<Item = (&'a String, [f64; 3])>,
) -> String {
    xyz_with_comment("Generated by Duello", n_atoms, atoms)
}

/// As [`xyz_string`], with `comment` on the second line.
pub(crate) fn xyz_with_comment<'a>(
    comment: &str,
    n_atoms: usize,
    atoms: impl Iterator<Item = (&'a String, [f64; 3])>,
) -> String {
    let mut xyz = format!("{n_atoms}\n{comment}\n");
    for (kind, [x, y, z]) in atoms {
        xyz += &format!("{kind} {x:.3} {y:.3} {z:.3}\n");
    }
    xyz
}

impl Session {
    /// Whether any input carries an active cosolute contact term.
    pub(crate) fn has_cosolute(&self) -> bool {
        let run = self.run.as_ref().is_some_and(|r| r.contact.is_active());
        self.contact.is_active() || run
    }

    /// This session with every cosolute contact term off.
    pub(crate) fn without_cosolutes(&self) -> Self {
        let mut session = self.clone();
        session.contact = Default::default();
        if let Some(run) = &mut session.run {
            run.contact = Default::default();
        }
        session
    }

    /// Restoring indexes `structures` by `scanned`.
    pub(crate) fn check_consistency(&self) -> Result<()> {
        let n = self.structures.len();
        ensure!(
            self.scanned.is_none_or(|pair| pair.iter().all(|&i| i < n)),
            "session's scanned pair {:?} is beyond its {n} structures",
            self.scanned
        );
        Ok(())
    }
}

impl CgBody {
    /// Per-bead code zips these vectors, so a short one would silently drop beads.
    pub(crate) fn check_consistency(&self) -> Result<()> {
        let n = self.positions.len();
        let lengths = [
            self.masses.len(),
            self.charges.len(),
            self.radii.len(),
            self.kinds.len(),
        ];
        ensure!(
            lengths.iter().all(|&len| len == n),
            "body has inconsistent per-bead data ({n} positions vs {lengths:?})"
        );
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::AdaptiveBuilder;

    /// C = 58 − 7.5² = 1.75; the dipole is no rounding tie.
    pub(crate) fn multipole() -> Multipole {
        Multipole {
            charge: 7.5,
            charge_sq: 58.0,
            dipole: 40.21,
            dipole_sq: 1700.0,
            quadrupole: 900.0,
            quadrupole_sq: 820_000.0,
        }
    }

    #[test]
    fn a_multipole_reads_as_charge_capacitance_and_dipole() {
        assert_eq!(
            multipole().to_string(),
            "Z = 7.50 e, C = 1.75 e², ⟨|μ|⟩ = 40.2 eÅ"
        );
    }

    /// Energy varies with both directions, so a broken table shows up in lookups.
    fn table() -> Table6DAdaptive<f32> {
        let mut builder =
            AdaptiveBuilder::new(5.0, 7.0, 1.0, std::f64::consts::TAU / 4.0, 1, 1e-9, 1.0);
        for ri in 0..builder.n_r() {
            let verts = builder.vertex_directions(builder.current_level()).to_vec();
            let data: Vec<f64> = verts
                .iter()
                .flat_map(|a| verts.iter().map(move |b| a[0] - 2.0 * b[1]))
                .collect();
            for oi in 0..builder.n_omega() {
                builder.set_slab(ri, oi, &data);
            }
            builder.finish_r_slice(ri);
        }
        builder.build()
    }

    pub(crate) fn body(kind: &str) -> CgBody {
        CgBody {
            positions: vec![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
            masses: vec![110.0, 110.0],
            charges: vec![1.0, -0.5],
            radii: vec![3.0, 3.0],
            kinds: vec![kind.into(), "GLU".into()],
            multipole: None,
        }
    }

    pub(crate) fn archive() -> ScanArchive {
        let points = vec![
            PmfPoint {
                r: 5.0,
                free_energy: 1.5,
                mean_energy: 2.0,
                energy_variance: 0.5,
            },
            PmfPoint {
                r: 6.0,
                free_energy: -0.25,
                mean_energy: -0.5,
                energy_variance: 0.25,
            },
        ];
        ScanArchive {
            settings: ScanSettings {
                ph: 4.5,
                model: "calvados3".into(),
                single_bead: true,
                rmin: 5.0,
                rmin_auto: false,
                rmax: 7.0,
                dr: 1.0,
                ionic_strength: 0.5,
                temperature: 298.15,
                max_ndiv: 1,
                gradient_threshold: 0.5,
                grid_size: 200,
                homo_dimer: false,
                subdivision: Default::default(),
                coulomb_cutoff: Some(12.0),
            },
            // The struct-shaped variant, so round trips exercise its JSON.
            backend: ScanBackend::Grid(Default::default()),
            table: table(),
            bodies: [body("LYS"), body("ARG")],
            virial: VirialCoeff::from_pmf([(5.0, 1.5), (6.0, -0.25)], None).unwrap(),
            points,
            topology_yaml: "atoms: []".into(),
            contact: Default::default(),
        }
    }

    /// Derived from the beads, so they can't disagree with what a simulation uses.
    #[test]
    fn body_summaries_come_from_the_beads() {
        let body = body("LYS");
        assert_eq!(body.mass(), 220.0);
        assert_eq!(body.net_charge(), 0.5);
        assert_eq!(
            body.to_xyz(),
            "2\nGenerated by Duello\nLYS 1.000 0.000 0.000\nGLU -1.000 0.000 0.000\n"
        );
    }
}
