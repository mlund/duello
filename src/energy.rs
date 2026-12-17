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

mod polarization;

use crate::structure::Structure;
use crate::Vector3;
use faunus::energy::{NonbondedMatrix, PairPot, SquareMatrix};
use faunus::interatomic::coulomb::permittivity::ConstantPermittivity;
use faunus::interatomic::coulomb::{DebyeLength as _, Medium, Temperature as _};
use faunus::interatomic::twobody::{
    Combined, IsotropicTwobodyEnergy, SplineConfig, SplinedPotential,
};
use faunus::interatomic::Cutoff;
use faunus::topology::AtomKind;
use polarization::InducedDipole;
use std::sync::Arc;

/// Coulomb parameters for analytical evaluation in GPU/SIMD backends.
///
/// Splining the combined SR+Coulomb potential causes polynomial ringing when the
/// SR hard cutoff (~20Å) falls inside the spline grid. Evaluating Coulomb/Yukawa
/// analytically as `prefactor * exp(-kappa * r) / r` avoids this entirely.
#[derive(Clone)]
pub struct CoulombParams {
    /// Per-pair prefactors in kJ/mol·Å, indexed as `[id_a * n_types + id_b]`.
    /// Each entry = `ELECTRIC_PREFACTOR * z_i * z_j / ε_r`.
    /// Zero prefactor means no electrostatic interaction for that pair.
    /// Stored as f32 because GPU/SIMD backends consume them directly.
    pub prefactors: Vec<f32>,
    /// Inverse Debye screening length κ (1/Å). 0.0 for unscreened Coulomb.
    pub kappa: f32,
    /// Pairs at or beyond this distance (Å) don't interact; ∞ = untruncated.
    pub cutoff: f32,
    /// e^{−κ·cutoff}/cutoff, subtracted so each pair's energy reaches 0 at the cutoff.
    pub shift: f32,
    /// Cached to avoid `isqrt(prefactors.len())` on every pair lookup.
    n_types: usize,
}

impl CoulombParams {
    /// Create zero-valued Coulomb params (no analytical Coulomb contribution).
    pub fn zero(n_types: usize) -> Self {
        Self {
            prefactors: vec![0.0; n_types * n_types],
            kappa: 0.0,
            cutoff: f32::INFINITY,
            shift: 0.0,
            n_types,
        }
    }

    /// Truncated at `cutoff` (Å) and shifted to vanish there. Set together here
    /// so `shift` can't go stale.
    fn with_cutoff(self, cutoff: f64) -> anyhow::Result<Self> {
        anyhow::ensure!(
            cutoff.is_finite() && cutoff > 0.0,
            "Coulomb cutoff must be finite and positive, got {cutoff}"
        );
        // From the stored f32 cutoff, so the shift cancels where backends truncate.
        let cutoff = f64::from(cutoff as f32);
        let kappa = f64::from(self.kappa);
        Ok(Self {
            cutoff: cutoff as f32,
            shift: ((-kappa * cutoff).exp() / cutoff) as f32,
            ..self
        })
    }

    /// Squared cutoff for f32 kernels; f32::MAX rather than ∞ when untruncated,
    /// as GPU fast-math needn't honour ∞ in comparisons.
    pub fn cutoff_sq(&self) -> f32 {
        (self.cutoff * self.cutoff).min(f32::MAX)
    }
}

/// Coulomb prefactors for analytical evaluation, `to_kjmol·q_i·q_j` per pair.
/// Polarizability doesn't enter: its term lives in the short-range pairs.
fn coulomb_params(atomkinds: &[AtomKind], to_kjmol: f64, kappa: Option<f64>) -> CoulombParams {
    let n_types = atomkinds.len();
    let prefactors = itertools::iproduct!(atomkinds, atomkinds)
        .map(|(a, b)| (to_kjmol * a.charge() * b.charge()) as f32)
        .collect();
    CoulombParams {
        prefactors,
        kappa: kappa.unwrap_or(0.0) as f32,
        ..CoulombParams::zero(n_types)
    }
}

/// A pair's short-range energy: the topology's term plus ion–induced dipole.
type ShortRangePair = Combined<PairPot, InducedDipole>;

/// Short-range pairs by atom kind. Every evaluation path reads this one table,
/// so splines and the exact reference can't disagree on the model.
type PairTable = SquareMatrix<ShortRangePair>;

/// Each pair's polarization, cut and shifted at the pair's own range.
fn induced_dipoles(
    nonbonded: &NonbondedMatrix,
    atomkinds: &[AtomKind],
    alphas: &[f64],
    (to_kjmol, kappa): (f64, f64),
) -> SquareMatrix<InducedDipole> {
    let source = nonbonded.get_potentials();
    SquareMatrix::from_fn(source.order(), |i, j| {
        let charges = (atomkinds[i].charge(), atomkinds[j].charge());
        let alphas = (alphas[i], alphas[j]);
        InducedDipole::new(to_kjmol, charges, alphas, kappa, source[(i, j)].cutoff())
    })
}

/// Adds each pair's polarization to its short-range term.
fn pair_table(nonbonded: &NonbondedMatrix, dipoles: &SquareMatrix<InducedDipole>) -> PairTable {
    let source = nonbonded.get_potentials();
    SquareMatrix::from_fn(source.order(), |i, j| {
        Combined::new(source[(i, j)].clone(), dipoles[(i, j)].clone())
    })
}

/// Largest |u_pol(r_c)| (kT) a pair's cutoff may drop: the shift spreads it
/// over the whole range, so a short cutoff would quietly weaken α.
const POLARIZATION_CUT_BUDGET: f64 = 0.02;

/// A pair whose cutoff drops more polarization than the budget allows.
#[derive(Clone, Debug)]
struct CutRefusal {
    kinds: (usize, usize),
    message: String,
}

/// Pairs whose cutoff can't hold their polarization to the budget, `kt` in
/// kJ/mol; each message names the pair and the shortest cutoff that would do.
/// Collected, not refused: only pairs a calculation evaluates matter.
fn cut_refusals(
    dipoles: &SquareMatrix<InducedDipole>,
    atomkinds: &[AtomKind],
    kt: f64,
) -> Vec<CutRefusal> {
    let budget = POLARIZATION_CUT_BUDGET * kt;
    itertools::iproduct!(0..dipoles.order(), 0..dipoles.order())
        .filter(|&kinds| dipoles[kinds].cut_part() > budget)
        .map(|(i, j)| {
            let names = (atomkinds[i].name(), atomkinds[j].name());
            CutRefusal {
                kinds: (i, j),
                message: cut_message(&dipoles[(i, j)], names, budget, kt),
            }
        })
        .collect()
}

fn cut_message(dipole: &InducedDipole, names: (&str, &str), budget: f64, kt: f64) -> String {
    let lost = match dipole.cutoff() {
        0.0 => "has no short-range term to cut its custom alpha polarization at".to_owned(),
        cutoff => format!(
            "its cutoff ({cutoff:.1} Å) would cut {:.3} kT off the custom alpha \
             polarization (budget {POLARIZATION_CUT_BUDGET} kT)",
            dipole.cut_part() / kt
        ),
    };
    format!(
        "pair {names:?} {lost}; give it a short-range cutoff of at least {:.1} Å",
        dipole.shortest_cutoff(budget)
    )
}

/// Energy (kJ/mol) of a pose with a pair closer than its table start, where
/// the model is undefined: ~400 kT, so it carries no weight. Set, not added,
/// so it stays finite (coincident charges give ±∞) and backends agree on it.
pub const OVERLAP_ENERGY: f64 = 1000.0;

/// Splined pair potentials for GPU/SIMD backends.
///
/// Created via [`PairMatrix::create_sr_splines`] and consumed by backend constructors.
/// Owns the data directly rather than wrapping faunus's `NonbondedMatrixSplined`,
/// so Duello is decoupled from faunus's internal matrix layout.
pub struct SplinedPotentials {
    potentials: Vec<SplinedPotential>,
    n_types: usize,
}

impl SplinedPotentials {
    /// Spline every short-range pair, treating entries opaquely
    /// via [`IsotropicTwobodyEnergy`].
    fn from_pairs(table: &PairTable, config: SplineConfig) -> anyhow::Result<Self> {
        let potentials = table
            .iter()
            .map(|pair| SplinedPotential::new(pair, config.clone()))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            potentials,
            n_types: table.order(),
        })
    }

    /// Number of atom types (matrix side length).
    pub fn n_types(&self) -> usize {
        self.n_types
    }

    /// Get the splined potential for atom type pair `(i, j)`.
    pub fn get(&self, i: usize, j: usize) -> &SplinedPotential {
        &self.potentials[i * self.n_types + j]
    }

    /// Distance beyond which the `(i, j)` energy is negligible (< 1 µJ/mol).
    ///
    /// A pair can vanish well inside its nominal range (e.g. Ashbaugh–Hatch with
    /// λ ≈ 0), so callers that size or cull by range should use this rather
    /// than the pair's range or the table's extent.
    pub fn vanishes_beyond(&self, i: usize, j: usize) -> f64 {
        const STEP: f64 = 0.05;
        const NEGLIGIBLE: f64 = 1e-6; // kJ/mol
        let spline = self.get(i, j);
        // Where the pair acts: its range, which a shorter table truncates. The
        // table's extent alone overstates an absent pair.
        let range = spline.cutoff().min(spline.r_max());
        let mut r = range;
        while r > STEP && spline.isotropic_twobody_energy(r * r).abs() < NEGLIGIBLE {
            r -= STEP;
        }
        (r + STEP).min(range)
    }

    /// The `(i, j)` well's bottom (r, U) in (Å, kJ/mol), sampled over the
    /// spline's own range; None for a purely repulsive pair (U ≥ 0).
    pub fn minimum(&self, i: usize, j: usize) -> Option<(f64, f64)> {
        const STEP: f64 = 0.005;
        let spline = self.get(i, j);
        let end = self.vanishes_beyond(i, j);
        (0..)
            .map(|k| spline.r_min() + k as f64 * STEP)
            .take_while(|&r| r < end)
            .map(|r| (r, spline.isotropic_twobody_energy(r * r)))
            .filter(|&(_, u)| u < 0.0)
            .min_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// Iterate over all splined potentials in row-major order.
    pub fn iter(&self) -> impl Iterator<Item = &SplinedPotential> {
        self.potentials.iter()
    }
}

/// Pair-matrix of twobody energies combining SR potentials and analytical Coulomb.
///
/// Single entry point for all energy evaluation in Duello. Internally stores
/// SR potentials from the faunus `NonbondedMatrix` and precomputed Coulomb
/// prefactors. Callers don't need to know whether energy comes from a spline,
/// exact potential, or analytical formula.
#[derive(Clone)]
pub struct PairMatrix {
    /// Shared: scans clone the matrix per worker.
    pairs: Arc<PairTable>,
    coulomb_params: CoulombParams,
    /// Empty unless a kind has `custom: {alpha}`.
    cut_refusals: Arc<[CutRefusal]>,
}

impl PairMatrix {
    /// Build from SR potentials + medium (determines Coulomb parameters).
    ///
    /// Fails unless every pair is short-ranged only: duello adds electrostatics
    /// from the medium itself, and each pair's own range sizes its spline.
    /// A kind's `custom: {alpha}` (Å³) adds the ion–induced dipole term to its
    /// short-range pairs, cut and shifted at their range; Coulomb is unaffected.
    /// A cutoff too short for it is refused by [`Self::check_polarization_cut`].
    pub fn new(
        nonbonded: NonbondedMatrix,
        atomkinds: &[AtomKind],
        medium: &Medium,
    ) -> anyhow::Result<Self> {
        validate_pairs(&nonbonded, atomkinds)?;
        let alphas = polarization::polarizabilities(atomkinds)?;
        // κ = 1/λ_D where λ_D is the Debye screening length from the electrolyte
        let kappa = medium.debye_length().map(|dl| 1.0 / dl);
        let permittivity: ConstantPermittivity = medium.permittivity().into();
        let to_kjmol = faunus::interatomic::ELECTRIC_PREFACTOR / f64::from(permittivity);
        let electrostatics = (to_kjmol, kappa.unwrap_or(0.0));
        let dipoles = induced_dipoles(&nonbonded, atomkinds, &alphas, electrostatics);
        let kt = crate::thermal_energy(medium.temperature());
        Ok(Self {
            pairs: Arc::new(pair_table(&nonbonded, &dipoles)),
            coulomb_params: coulomb_params(atomkinds, to_kjmol, kappa),
            cut_refusals: cut_refusals(&dipoles, atomkinds, kt).into(),
        })
    }

    /// Refuses `a`–`b` if a pair between them would have its cutoff drop more
    /// than 0.02 kT of `custom: {alpha}` polarization. Only evaluated pairs
    /// count, so unused kinds in a shared topology can't block a scan.
    ///
    /// # Errors
    /// Names the pair and the shortest cutoff that fits the budget.
    pub fn check_polarization_cut(&self, a: &Structure, b: &Structure) -> anyhow::Result<()> {
        let (a, b) = (a.unique_atom_types(), b.unique_atom_types());
        match self
            .cut_refusals
            .iter()
            .find(|r| a.contains(&r.kinds.0) && b.contains(&r.kinds.1))
        {
            Some(refusal) => anyhow::bail!("{}", refusal.message),
            None => Ok(()),
        }
    }

    /// Sum energy between two structures (kJ/mol): SR + analytical Coulomb.
    /// A pair inside its `lower_cutoff` makes it an overlap ([`OVERLAP_ENERGY`]).
    pub fn sum_energy(&self, a: &Structure, b: &Structure) -> f64 {
        let sr = compute_pairwise_energy(a, b, self.pairs.as_ref());
        let coulomb = pairwise_analytical_coulomb(a, b, &self.coulomb_params);
        let energy = sr.pose_energy(coulomb);
        trace!("molecule-molecule energy: {energy:.2} kJ/mol");
        energy
    }

    /// Sum energy between all atoms in a structure and a single test atom (kJ/mol).
    pub fn energy_with_atom(&self, structure: &Structure, atom_id: usize, pos: &Vector3) -> f64 {
        let sr = single_atom_energy(structure, atom_id, pos, self.pairs.as_ref());
        let coulomb = single_atom_analytical_coulomb(structure, atom_id, pos, &self.coulomb_params);
        sr.pose_energy(coulomb)
    }

    /// Create splined SR potentials for GPU/SIMD backends.
    ///
    /// Each pair is tabulated over its own range, unshifted, so splines and the
    /// exact reference evaluate the same model.
    pub fn create_sr_splines(&self, config: SplineConfig) -> anyhow::Result<SplinedPotentials> {
        let config = SplineConfig {
            shift_energy: false,
            ..config
        };
        SplinedPotentials::from_pairs(&self.pairs, config)
    }

    /// Truncate Yukawa at `cutoff` (Å), shifted to vanish there, as a cutoff MC
    /// reference does. None keeps it untruncated.
    pub fn with_coulomb_cutoff(mut self, cutoff: Option<f64>) -> anyhow::Result<Self> {
        if let Some(cutoff) = cutoff {
            self.coulomb_params = self.coulomb_params.with_cutoff(cutoff)?;
        }
        Ok(self)
    }

    /// Mass-centre separation (Å) at and beyond which `a` and `b` don't interact:
    /// the longest pair range plus both radii. ∞ while Yukawa is untruncated.
    pub fn reach(&self, a: &Structure, b: &Structure) -> f64 {
        let pairs = self.pairs.as_ref();
        let short_range = itertools::iproduct!(a.unique_atom_types(), b.unique_atom_types())
            .map(|(i, j)| pairs[(i, j)].cutoff())
            .fold(0.0, f64::max);
        let range = short_range.max(f64::from(self.coulomb_params.cutoff));
        range + a.radius() + b.radius()
    }

    /// Coulomb parameters for analytical evaluation in backends.
    pub const fn coulomb_params(&self) -> &CoulombParams {
        &self.coulomb_params
    }
}

/// Every pair must be Coulomb-free with a finite range; the error names the pair.
fn validate_pairs(nonbonded: &NonbondedMatrix, atomkinds: &[AtomKind]) -> anyhow::Result<()> {
    let pairs = nonbonded.get_potentials();
    for (i, j) in itertools::iproduct!(0..pairs.order(), 0..pairs.order()) {
        let names = (atomkinds[i].name(), atomkinds[j].name());
        anyhow::ensure!(
            !pairs[(i, j)].has_coulomb(),
            "pair {names:?}: the topology has a Coulomb term; remove it, \
             duello adds electrostatics from the medium"
        );
        anyhow::ensure!(
            pairs[(i, j)].cutoff().is_finite(),
            "pair {names:?} has unbounded range; give it a cutoff, e.g. Lennard-Jones \
             cut and shifted as !AshbaughHatch {{mixing: …, cutoff: rc}} with !Lambda 1.0"
        );
    }
    Ok(())
}

/// The pose's energy given whether a pair sits closer than its table start:
/// an overlap is [`OVERLAP_ENERGY`], whatever Yukawa attracts.
#[inline]
pub(crate) fn overlap_or(energy: f64, overlap: bool) -> f64 {
    if overlap {
        OVERLAP_ENERGY
    } else {
        energy
    }
}

/// Short-range energy over pairs, and whether one is closer than its
/// `lower_cutoff`, below which the pair's model is undefined.
#[derive(Clone, Copy, Default)]
struct ShortRange {
    energy: f64,
    overlap: bool,
}

impl ShortRange {
    fn add<T: IsotropicTwobodyEnergy + Cutoff + ?Sized>(self, pair: &T, r_sq: f64) -> Self {
        Self {
            energy: self.energy + pair.isotropic_twobody_energy(r_sq),
            overlap: self.overlap || r_sq < pair.lower_cutoff().powi(2),
        }
    }

    fn pose_energy(self, coulomb: f64) -> f64 {
        overlap_or(self.energy + coulomb, self.overlap)
    }
}

/// Short-range energy between two structures using a potential matrix.
fn compute_pairwise_energy<P, T>(a: &Structure, b: &Structure, potentials: &P) -> ShortRange
where
    P: std::ops::Index<(usize, usize), Output = T>,
    T: IsotropicTwobodyEnergy + Cutoff + ?Sized,
{
    itertools::iproduct!(a.pos.iter().zip(&a.atom_ids), b.pos.iter().zip(&b.atom_ids))
        .fold(ShortRange::default(), |sr, ((pa, &ida), (pb, &idb))| {
            sr.add(&potentials[(ida, idb)], (pa - pb).norm_squared())
        })
}

/// Screened Coulomb (Yukawa) energy for a single pair.
/// Skips uncharged pairs to avoid the exp() call and division by zero at r=0.
#[inline]
pub(crate) fn yukawa_energy(prefactor: f32, params: &CoulombParams, r_sq: f64) -> f64 {
    if prefactor.abs() <= 1e-12 || r_sq >= f64::from(params.cutoff).powi(2) {
        return 0.0;
    }
    let (r, kappa) = (r_sq.sqrt(), f64::from(params.kappa));
    f64::from(prefactor) * ((-kappa * r).exp() / r - f64::from(params.shift))
}

/// Analytical Coulomb/Yukawa energy between two structures.
fn pairwise_analytical_coulomb(a: &Structure, b: &Structure, params: &CoulombParams) -> f64 {
    let n = params.n_types;
    itertools::iproduct!(a.pos.iter().zip(&a.atom_ids), b.pos.iter().zip(&b.atom_ids))
        .map(|((pa, &ida), (pb, &idb))| {
            yukawa_energy(
                params.prefactors[ida * n + idb],
                params,
                (pa - pb).norm_squared(),
            )
        })
        .sum()
}

/// Short-range energy between all atoms in a structure and a single test atom.
fn single_atom_energy<P, T>(
    structure: &Structure,
    atom_id: usize,
    pos: &Vector3,
    potentials: &P,
) -> ShortRange
where
    P: std::ops::Index<(usize, usize), Output = T>,
    T: IsotropicTwobodyEnergy + Cutoff + ?Sized,
{
    structure
        .pos
        .iter()
        .zip(&structure.atom_ids)
        .fold(ShortRange::default(), |sr, (atom_pos, &aid)| {
            sr.add(&potentials[(aid, atom_id)], (atom_pos - pos).norm_squared())
        })
}

/// Analytical Coulomb energy between all atoms in a structure and a single test atom.
fn single_atom_analytical_coulomb(
    structure: &Structure,
    atom_id: usize,
    pos: &Vector3,
    params: &CoulombParams,
) -> f64 {
    let n = params.n_types;
    structure
        .pos
        .iter()
        .zip(structure.atom_ids.iter())
        .map(|(atom_pos, &aid)| {
            let idx = aid * n + atom_id;
            yukawa_energy(
                params.prefactors[idx],
                params,
                (atom_pos - pos).norm_squared(),
            )
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::{assert_abs_diff_eq, assert_relative_eq};

    /// Two bead kinds, A (σ = 4) and B (σ = 6), whose every pair is `terms`.
    fn pair_matrix(terms: &str) -> anyhow::Result<PairMatrix> {
        pair_matrix_with(terms, "")
    }

    /// As [`pair_matrix`], with `extra` (e.g. `custom: {alpha: 40.0}`) added to A.
    fn pair_matrix_with(terms: &str, extra: &str) -> anyhow::Result<PairMatrix> {
        nonbonded_matrix(&format!("default: [{terms}]"), extra)
    }

    /// Kinds A and B with `pairs` as the `!Nonbonded` body, `extra` added to A.
    fn nonbonded_matrix(pairs: &str, extra: &str) -> anyhow::Result<PairMatrix> {
        let extra = if extra.is_empty() {
            String::new()
        } else {
            format!(", {extra}")
        };
        let yaml = format!(
            "atoms:\n  \
             - {{name: A, mass: 1.0, charge: 1.0, σ: 4.0, ε: 1.0, hydrophobicity: !Lambda 0.5{extra}}}\n  \
             - {{name: B, mass: 1.0, charge: -1.0, σ: 6.0, ε: 1.0, hydrophobicity: !Lambda 0.5}}\n\
             system:\n  energy:\n    - !Nonbonded\n      {pairs}\n"
        );
        let mut topology = faunus::topology::Topology::from_str_partial(&yaml)?;
        topology.finalize_atoms()?;
        let medium = Medium::salt_water(
            298.15,
            faunus::interatomic::coulomb::Salt::SodiumChloride,
            0.02,
        );
        let nonbonded = NonbondedMatrix::from_str(&yaml, &topology, Some(medium.clone()))?;
        PairMatrix::new(nonbonded, topology.atomkinds(), &medium)
    }

    fn error_of(terms: &str) -> String {
        format!(
            "{:#}",
            pair_matrix(terms).err().expect("topology is refused")
        )
    }

    /// An unbounded pair can't size its spline; the error names it and the bounded form.
    #[test]
    fn unbounded_pair_is_refused() {
        let err = error_of("!LennardJones {mixing: LB}");
        assert!(
            err.contains("\"A\"") && err.contains("!AshbaughHatch") && err.contains("!Lambda 1"),
            "{err}"
        );
        assert!(pair_matrix("!AshbaughHatch {mixing: arithmetic, cutoff: 20.0}").is_ok());
    }

    /// Each pair's spline spans exactly its own range: exact inside, zero beyond.
    #[test]
    fn spline_range_is_the_pair_range() {
        let matrix = pair_matrix("!AshbaughHatch {mixing: arithmetic, cutoff: 12.0}").unwrap();
        let splines = matrix.create_sr_splines(SplineConfig::default()).unwrap();
        let (spline, exact) = (splines.get(0, 1), &matrix.pairs[(0, 1)]);
        assert_eq!(spline.r_max(), 12.0);
        let u = |p: &dyn IsotropicTwobodyEnergy, r: f64| p.isotropic_twobody_energy(r * r);
        assert_abs_diff_eq!(u(spline, 11.9), u(exact, 11.9), epsilon = 1e-6);
        assert_eq!(u(spline, 12.1), 0.0);
    }

    /// A pair without any term is exactly zero at every distance.
    #[test]
    fn absent_pair_splines_to_zero() {
        let splines = pair_matrix("")
            .unwrap()
            .create_sr_splines(SplineConfig::default())
            .unwrap();
        for r in [1.0, 5.0, 50.0] {
            assert_eq!(
                splines.get(0, 1).isotropic_twobody_energy(r * r),
                0.0,
                "r = {r}"
            );
        }
        assert_eq!(splines.get(0, 1).cutoff(), 0.0);
        assert_eq!(splines.vanishes_beyond(0, 1), 0.0);
    }

    /// Electrostatics belong to duello, not the topology: a Coulomb term is refused by name.
    #[test]
    fn coulomb_in_topology_is_refused() {
        let err =
            error_of("!AshbaughHatch {mixing: arithmetic, cutoff: 20.0}, !Coulomb {cutoff: 50.0}");
        assert!(err.contains("A") && err.contains("Coulomb"), "{err}");
    }

    /// A(e^{−κr}/r − e^{−κr_el}/r_el) inside r_el, continuous to 0 there, 0 beyond.
    #[test]
    fn yukawa_is_shifted_and_truncated_at_the_coulomb_cutoff() {
        let matrix = pair_matrix("")
            .unwrap()
            .with_coulomb_cutoff(Some(15.0))
            .unwrap();
        let (a, b) = (
            matrix.coulomb_params().prefactors[1],
            matrix.coulomb_params().kappa,
        );
        let (a, kappa) = (f64::from(a), f64::from(b));
        let u = |r: f64| matrix.sum_energy(&atom(Vector3::zeros(), 0), &atom(Vector3::x() * r, 1));
        let yukawa = |r: f64| (-kappa * r).exp() / r;
        assert_relative_eq!(
            u(5.0),
            a * (yukawa(5.0) - yukawa(15.0)),
            max_relative = 1e-6
        );
        assert_abs_diff_eq!(u(15.0 - 1e-6), 0.0, epsilon = 1e-6);
        assert_eq!(u(15.0), 0.0);
        assert_eq!(u(20.0), 0.0);
    }

    /// Charged bead 10 Å from the mass centre, balanced by a neutral one opposite.
    fn off_center(atom_id: usize) -> Structure {
        Structure {
            pos: vec![Vector3::x() * 10.0, -Vector3::x() * 10.0],
            masses: vec![1.0, 1.0],
            charges: vec![0.0; 2],
            radii: vec![1.0; 2],
            atom_ids: vec![atom_id, atom_id],
        }
    }

    /// Beyond R* = max(r_SR, r_el) + R_a + R_b no bead pair interacts.
    #[test]
    fn reach_adds_both_radii_to_the_longest_range() {
        let (a, b) = (off_center(0), off_center(1));
        let untruncated = pair_matrix("").unwrap();
        assert_eq!(untruncated.reach(&a, &b), f64::INFINITY);
        let coulomb_only = untruncated.with_coulomb_cutoff(Some(15.0)).unwrap();
        assert_eq!(coulomb_only.reach(&a, &b), 35.0);
        let sr = pair_matrix("!AshbaughHatch {mixing: arithmetic, cutoff: 20.0}").unwrap();
        assert_eq!(
            sr.with_coulomb_cutoff(Some(15.0)).unwrap().reach(&a, &b),
            40.0
        );
    }

    #[test]
    fn coulomb_cutoff_must_be_finite_and_positive() {
        for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            let result = pair_matrix("").unwrap().with_coulomb_cutoff(Some(bad));
            assert!(result.is_err(), "{bad} accepted");
        }
    }

    const AH20: &str = "!AshbaughHatch {mixing: arithmetic, cutoff: 20.0}";

    // Invariant I6: a bad α is an error naming the kind, never a panic.
    #[test]
    fn nonfinite_alpha_is_refused() {
        for alpha in [".nan", ".inf", "true"] {
            let err = pair_matrix_with(AH20, &format!("custom: {{alpha: {alpha}}}"))
                .err()
                .map(|e| format!("{e:#}"));
            let err = err.unwrap_or_else(|| panic!("alpha {alpha} accepted"));
            assert!(err.contains("\"A\"") && err.contains("alpha"), "{err}");
        }
        assert!(pair_matrix_with(AH20, "custom: {alpha: -3.0}").is_ok());
        assert!(pair_matrix_with(AH20, "custom: {alpha: 40}").is_ok());
    }

    // Invariant I1: α never touches the Coulomb prefactors.
    #[test]
    fn alpha_keeps_coulomb() {
        let plain = pair_matrix(AH20).unwrap();
        let polar = pair_matrix_with(AH20, "custom: {alpha: 40.0}").unwrap();
        assert!(plain.coulomb_params().prefactors.iter().all(|&p| p != 0.0));
        assert_eq!(
            polar.coulomb_params().prefactors,
            plain.coulomb_params().prefactors
        );
        assert_eq!(polar.coulomb_params().kappa, plain.coulomb_params().kappa);
    }

    const ALPHA40: &str = "custom: {alpha: 40.0}";

    /// Issue #100 closed form for A (q = 1, α = 40) facing B (q = −1), shifted at 20 Å.
    fn polarization_ab(matrix: &PairMatrix, r: f64) -> f64 {
        let to_kjmol = -f64::from(matrix.coulomb_params().prefactors[1]);
        let kappa = f64::from(matrix.coulomb_params().kappa);
        let w = |r: f64| {
            let field = (1.0 + kappa * r) * (-kappa * r).exp() / (r * r);
            -0.5 * to_kjmol * 40.0 * field * field
        };
        w(r) - w(20.0)
    }

    // Invariants I3 and I7: α changes no pair's range or overlap distance.
    #[test]
    fn alpha_keeps_ranges_and_overlap() {
        let plain = pair_matrix(AH20).unwrap();
        let polar = pair_matrix_with(AH20, ALPHA40).unwrap();
        for (i, j) in itertools::iproduct!(0..2, 0..2) {
            assert_eq!(polar.pairs[(i, j)].cutoff(), plain.pairs[(i, j)].cutoff());
            assert_eq!(
                polar.pairs[(i, j)].lower_cutoff(),
                plain.pairs[(i, j)].lower_cutoff()
            );
        }
        let (a, b) = (off_center(0), off_center(1));
        let truncated = |m: PairMatrix| m.with_coulomb_cutoff(Some(15.0)).unwrap();
        assert_eq!(
            truncated(polar).reach(&a, &b),
            truncated(plain).reach(&a, &b)
        );
    }

    // Invariant I3: zero α is today's model, bit for bit.
    #[test]
    fn zero_alpha_changes_nothing() {
        let plain = pair_matrix(AH20).unwrap();
        let zero = pair_matrix_with(AH20, "custom: {alpha: 0.0}").unwrap();
        for r in [3.0, 6.0, 12.0, 25.0] {
            let (a, b) = (atom(Vector3::zeros(), 0), atom(Vector3::x() * r, 1));
            assert_eq!(zero.sum_energy(&a, &b), plain.sum_energy(&a, &b), "r = {r}");
        }
    }

    /// A polarizable pair's cut check, as a scan of `a` against `b` makes it.
    fn cut_check(matrix: &PairMatrix, a: usize, b: usize) -> anyhow::Result<()> {
        matrix.check_polarization_cut(&off_center(a), &off_center(b))
    }

    // Invariant I4: a polarizable pair with nothing to bound it is refused, not dropped.
    #[test]
    fn polarizable_pair_without_range_is_refused() {
        let matrix = pair_matrix_with("", ALPHA40).unwrap();
        let err = format!("{:#}", cut_check(&matrix, 0, 1).unwrap_err());
        assert!(err.contains("\"A\"") && err.contains("alpha"), "{err}");
    }

    // Invariant I4: a cutoff too short for the polarization is refused, not cut.
    #[test]
    fn polarization_cut_beyond_budget_is_refused() {
        let wca = "!WeeksChandlerAndersen {mixing: arithmetic}";
        assert!(cut_check(&pair_matrix(wca).unwrap(), 0, 1).is_ok());
        let matrix = pair_matrix_with(wca, ALPHA40).unwrap();
        let err = format!("{:#}", cut_check(&matrix, 0, 1).unwrap_err());
        assert!(
            err.contains("\"A\"") && err.contains("alpha") && err.contains("kT"),
            "{err}"
        );
        assert!(cut_check(&pair_matrix_with(AH20, ALPHA40).unwrap(), 0, 1).is_ok());
    }

    // Invariant I4: only pairs a scan evaluates are checked. A heterodimer of
    // A against B never evaluates A–A, so its missing range can't refuse it.
    #[test]
    fn unevaluated_pairs_are_not_checked() {
        let pairs = format!("default: []\n      replace:\n        [A, B]: [{AH20}]");
        let matrix = nonbonded_matrix(&pairs, ALPHA40).unwrap();
        assert!(cut_check(&matrix, 0, 1).is_ok());
        assert!(cut_check(&matrix, 1, 0).is_ok());
        assert!(cut_check(&matrix, 1, 1).is_ok(), "B has no alpha");
        let err = format!("{:#}", cut_check(&matrix, 0, 0).unwrap_err());
        assert!(err.contains("(\"A\", \"A\")"), "{err}");
    }

    // Invariant I5, exact path: SR + Yukawa + u_pol, for pairs and single atoms.
    #[test]
    fn alpha_adds_the_shifted_polarization_energy() {
        let plain = pair_matrix(AH20).unwrap();
        let polar = pair_matrix_with(AH20, ALPHA40).unwrap();
        for r in [5.0, 8.0, 15.0] {
            let (a, b) = (atom(Vector3::zeros(), 0), atom(Vector3::x() * r, 1));
            let added = polar.sum_energy(&a, &b) - plain.sum_energy(&a, &b);
            let expected = polarization_ab(&polar, r);
            assert!(expected < 0.0);
            assert_relative_eq!(added, expected, max_relative = 1e-5);
            let pos = Vector3::x() * r;
            let single = polar.energy_with_atom(&a, 1, &pos) - plain.energy_with_atom(&a, 1, &pos);
            assert_relative_eq!(single, expected, max_relative = 1e-5);
        }
    }

    // Invariant I5, spline path: tables carry the same u_pol as the exact pair.
    #[test]
    fn splines_carry_the_polarization() {
        let polar = pair_matrix_with(AH20, ALPHA40).unwrap();
        let plain = pair_matrix(AH20).unwrap();
        let spline = |m: &PairMatrix| m.create_sr_splines(SplineConfig::default()).unwrap();
        let (polar_s, plain_s) = (spline(&polar), spline(&plain));
        let u = |p: &dyn IsotropicTwobodyEnergy, r: f64| p.isotropic_twobody_energy(r * r);
        for r in [5.0, 8.0, 15.0, 19.5] {
            let added = u(polar_s.get(0, 1), r) - u(plain_s.get(0, 1), r);
            assert_abs_diff_eq!(added, polarization_ab(&polar, r), epsilon = 1e-5);
            assert_abs_diff_eq!(
                u(polar_s.get(0, 1), r),
                u(&polar.pairs[(0, 1)], r),
                epsilon = 1e-5
            );
        }
    }

    #[test]
    fn test_coulomb_params_zero() {
        let params = CoulombParams::zero(3);
        assert_eq!(params.prefactors.len(), 9);
        assert!(params.prefactors.iter().all(|&p| p == 0.0));
        assert_eq!(params.kappa, 0.0);
        assert_eq!(params.n_types, 3);
    }

    /// Helper: single-atom structure at `pos` with given atom type id.
    fn atom(pos: Vector3, atom_id: usize) -> Structure {
        Structure {
            pos: vec![pos],
            masses: vec![1.0],
            charges: vec![0.0],
            radii: vec![1.0],
            atom_ids: vec![atom_id],
        }
    }

    #[test]
    fn test_analytical_coulomb_symmetry() {
        let a = atom(Vector3::new(0.0, 0.0, 0.0), 0);
        let b = atom(Vector3::new(5.0, 0.0, 0.0), 0);
        let params = CoulombParams {
            prefactors: vec![10.0],
            kappa: 0.0,
            ..CoulombParams::zero(1)
        };
        let e_ab = pairwise_analytical_coulomb(&a, &b, &params);
        let e_ba = pairwise_analytical_coulomb(&b, &a, &params);
        assert_abs_diff_eq!(e_ab, e_ba, epsilon = 1e-12);
        // At r=5, unscreened: prefactor/r = 10/5 = 2
        assert_abs_diff_eq!(e_ab, 2.0, epsilon = 1e-12);
    }

    #[test]
    fn test_analytical_coulomb_screening() {
        let a = atom(Vector3::zeros(), 0);
        let b = atom(Vector3::new(10.0, 0.0, 0.0), 0);
        let params = CoulombParams {
            prefactors: vec![7.0],
            kappa: 0.1,
            ..CoulombParams::zero(1)
        };
        let e = pairwise_analytical_coulomb(&a, &b, &params);
        let expected = 7.0 * (-1.0_f64).exp() / 10.0;
        assert_abs_diff_eq!(e, expected, epsilon = 1e-6);
    }
}
