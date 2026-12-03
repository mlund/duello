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

//! Backend abstraction for energy calculations.
//!
//! Provides a trait for computing pairwise energies between molecular poses,
//! with implementations for CPU, GPU (using wgpu), and SIMD (using AVX2).

/// Used internally by the Reference backend for exact (non-splined) evaluation.
pub mod cpu;
mod gpu;
pub(crate) mod gpu_context;
pub mod grid;
mod simd;
#[cfg(test)]
pub(crate) mod test_support;

pub use crate::archive::ScanBackend;
pub use gpu::GpuBackend;
pub use simd::SimdBackend;

use crate::{structure::Structure, UnitQuaternion, Vector3};
use icotable::Twist;

/// One rigid pose of B relative to A, which sits at the origin unrotated.
///
/// Only [`PoseParams::new`] builds one, from table coordinates through the
/// table's [`Twist`], so no backend owns a pose convention: each just applies
/// [`PoseParams::place`].
#[derive(Clone, Copy, Debug)]
pub struct PoseParams {
    q_b: UnitQuaternion,
    separation: Vector3,
}

impl PoseParams {
    /// B's pose at table coordinates (r, ω, `dir_a`, `dir_b`) in `twist`.
    /// Directions need not be normalized.
    pub fn new(twist: Twist, r: f64, omega: f64, dir_a: &Vector3, dir_b: &Vector3) -> Self {
        let (q_a, q_b, separation) = twist.orient(r, omega, dir_a, dir_b);
        debug_assert!(q_a.angle() < 1e-12, "backends assume A stays unrotated");
        Self { q_b, separation }
    }

    /// Mass-center separation, |separation|.
    pub fn r(&self) -> f64 {
        self.separation.norm()
    }

    /// B's orientation.
    pub const fn q_b(&self) -> &UnitQuaternion {
        &self.q_b
    }

    /// B's center minus A's.
    pub const fn separation(&self) -> &Vector3 {
        &self.separation
    }

    /// Where B's body-frame point `p` lands: q_b·p + separation.
    pub fn place(&self, p: &Vector3) -> Vector3 {
        self.q_b.transform_vector(p) + self.separation
    }
}

/// Backend trait for computing pairwise energies between molecular poses.
///
/// Implementations can use different computational strategies:
/// - `GpuBackend`: Uses wgpu compute shaders
/// - `SimdBackend`: Uses SIMD vectorization (AVX2 on x86_64, NEON on aarch64)
pub trait EnergyBackend {
    /// Compute energy for a single pose.
    ///
    /// Returns the interaction energy in kJ/mol between the two molecules
    /// when molecule B is positioned at the given pose relative to molecule A.
    fn compute_energy(&self, pose: &PoseParams) -> f64;

    /// Compute energies for a batch of poses.
    ///
    /// Default implementation calls `compute_energy` for each pose.
    /// GPU backends can override this to batch GPU dispatches.
    fn compute_energies(&self, poses: &[PoseParams]) -> Vec<f64> {
        poses.iter().map(|p| self.compute_energy(p)).collect()
    }

    /// Returns true if this backend prefers batched processing.
    ///
    /// GPU backends return true because they benefit from processing many
    /// poses at once. CPU backends return false because they use rayon
    /// for parallelization at a higher level.
    fn prefers_batch(&self) -> bool {
        false
    }

    /// What this backend is, for scan sessions to record.
    fn kind(&self) -> ScanBackend;

    /// Get reference to molecule A structure (at origin).
    fn ref_a(&self) -> &Structure;

    /// Get reference to molecule B structure (at origin).
    fn ref_b(&self) -> &Structure;
}

/// A backend whose results arrive asynchronously, as GPU readback must in
/// the browser.
pub trait AsyncEnergyBackend: EnergyBackend {
    fn compute_energies_async(
        &self,
        poses: &[PoseParams],
    ) -> impl std::future::Future<Output = Vec<f64>>;
}

#[cfg(test)]
mod tests {
    use super::test_support::{along_x, soft_ion_pair, TestPair};
    use super::*;

    /// Every backend on `pair`.
    fn backends(pair: TestPair) -> Vec<(&'static str, Box<dyn EnergyBackend>)> {
        use super::grid::{GridBackend, GridSpec};
        use super::test_support::no_gpu;
        let (a, b) = (pair.ref_a.clone(), pair.ref_b.clone());
        let simd = SimdBackend::new(a.clone(), b.clone(), &pair.splines, &pair.coulomb);
        let mut backends: Vec<(&str, Box<dyn EnergyBackend>)> = vec![("simd", Box::new(simd))];
        if !no_gpu() {
            let gpu = GpuBackend::new(a.clone(), b.clone(), &pair.splines, &pair.coulomb).unwrap();
            // A cap far above the overlap floor, so only the table start can trip it.
            let spec = GridSpec {
                energy_cap: 1e4,
                ..GridSpec::default()
            };
            let grid =
                GridBackend::new(a.clone(), b.clone(), &pair.splines, &pair.coulomb, spec).unwrap();
            backends.push(("gpu", Box::new(gpu)));
            backends.push(("grid", Box::new(grid)));
        }
        backends.push(("reference", Box::new(pair.into_exact(a, b))));
        backends
    }

    // Invariant: a pair closer than its table start makes the pose an overlap,
    // however much Yukawa attracts.
    #[test]
    fn opposite_charges_cannot_collapse_through_a_soft_wall() {
        for (label, backend) in backends(soft_ion_pair().0) {
            let u = backend.compute_energy(&along_x(0.05));
            assert!(
                u >= crate::energy::OVERLAP_ENERGY,
                "{label}: overlap scored {u:.1} kJ/mol"
            );
        }
    }

    // Invariant: an overlap stays finite, even with like charges coincident.
    #[test]
    fn coincident_like_charges_stay_finite() {
        let (mut pair, _) = soft_ion_pair();
        pair.ref_b = pair.ref_a.clone(); // cation on cation
        for (label, backend) in backends(pair) {
            let u = backend.compute_energy(&along_x(0.0));
            assert_eq!(u, crate::energy::OVERLAP_ENERGY, "{label}");
        }
    }

    // Invariant: poses with every pair at or beyond its table start are unchanged.
    #[test]
    fn pairs_beyond_the_table_start_are_not_overlaps() {
        let (pair, lower) = soft_ion_pair();
        let r = 2.0 * lower;
        let (ia, ib) = (pair.ref_a.atom_ids[0], pair.ref_b.atom_ids[0]);
        let prefactor = pair.coulomb.prefactors[ia * pair.splines.n_types() + ib];
        let yukawa = crate::energy::yukawa_energy(prefactor, &pair.coulomb, r * r);
        for (label, backend) in backends(pair) {
            let u = backend.compute_energy(&along_x(r));
            assert!(u < 0.5 * yukawa, "{label}: {u:.1} kJ/mol at {r} Å");
        }
    }

    /// Poses that differ between the twists, so a backend that kept its own
    /// convention would land B elsewhere.
    fn twist_poses(twist: Twist) -> Vec<PoseParams> {
        super::test_support::pose_coords()
            .map(|(r, omega, a, b)| PoseParams::new(twist, r, omega, &a, &b))
            .collect()
    }

    // Invariant D1/D5: every backend places B at q_b·p + separation, whatever
    // the twist, so CPU, SIMD and GPU agree pose by pose.
    #[test]
    fn backends_place_b_at_q_b_and_separation() {
        use super::test_support::{assert_matches_exact, lysozyme};
        for twist in [Twist::Legacy, Twist::HalfTurn] {
            let poses = twist_poses(twist);
            let pair = lysozyme();
            // CPU: the pair sum over B placed straight from icotable's orient.
            let placed: Vec<f64> = poses.iter().map(|p| pair.exact_placed(p)).collect();
            let backends = backends(pair);
            let (_, reference) = backends.last().expect("reference backend");
            for (pose, &u) in poses.iter().zip(&placed) {
                assert_eq!(
                    reference.compute_energy(pose),
                    u,
                    "{twist:?} r={}",
                    pose.r()
                );
            }
            // SIMD's f32 placement agrees with `place`.
            for pose in &poses {
                for p in &reference.ref_b().pos {
                    let want = pose.place(p);
                    let got = simd::place_f32(&simd::GlamPose::from(pose), glam_vec(p));
                    let err = (got.as_dvec3() - glam::DVec3::new(want.x, want.y, want.z)).length();
                    assert!(err < 1e-3, "{twist:?} r={}: SIMD off by {err} Å", pose.r());
                }
            }
            // SIMD and GPU energies match the CPU's.
            let exact = lysozyme().into_exact(reference.ref_a().clone(), reference.ref_b().clone());
            for (label, backend) in &backends {
                let got = backend.compute_energies(&poses);
                assert_matches_exact(&format!("{label} {twist:?}"), &poses, &got, &exact);
            }
        }
    }

    fn glam_vec(p: &Vector3) -> glam::Vec3 {
        glam::Vec3::new(p.x as f32, p.y as f32, p.z as f32)
    }

    #[test]
    fn pose_params_new_follows_twist_orient() {
        let (a, b) = (Vector3::new(0.3, 0.7, 0.5), Vector3::new(-0.5, 0.2, 0.8));
        for twist in [Twist::Legacy, Twist::HalfTurn] {
            let pose = PoseParams::new(twist, 12.0, 2.1, &a, &b);
            let (_, q_b, sep) = twist.orient(12.0, 2.1, &a, &b);
            assert_eq!(*pose.separation(), sep);
            assert_eq!(*pose.q_b(), q_b);
            assert!((pose.r() - 12.0).abs() < 1e-12);
        }
    }
}
