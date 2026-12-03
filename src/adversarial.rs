//! Adversarial tests for the HalfTurn homodimer change.

use crate::backend::{test_support, EnergyBackend, PoseParams};
use crate::icoscan::{compute_scan, ScanParams, ScanResult};
use crate::{UnitQuaternion, Vector3};
use icotable::lookup::Lookup6D;
use icotable::SlabResolution;
use icotable::{PointGroup, Subdivision, Twist};
use std::sync::OnceLock;

/// Lysozyme homodimer, exact CPU backend. Spans contact to well past it, with
/// a low gradient threshold so the mesh coarsens across R.
fn homo_params() -> ScanParams {
    ScanParams {
        rmin: 30.0,
        rmax: 42.0,
        dr: 2.0,
        temperature: 298.15,
        charges: [0.0, 0.0],
        dipole_moments: [0.0, 0.0],
        kappa: None,
        permittivity: 80.0,
        max_n_div: 1,
        gradient_threshold: 5.0,
        subdivision: Subdivision::Geodesic,
        homo_dimer: true,
        reach: f64::INFINITY,
    }
}

fn backend() -> crate::backend::cpu::CpuBackend {
    let pair = test_support::lysozyme();
    let (a, b) = (pair.ref_a.clone(), pair.ref_b.clone());
    pair.into_exact(a, b)
}

fn scan() -> &'static ScanResult {
    static SCAN: OnceLock<ScanResult> = OnceLock::new();
    SCAN.get_or_init(|| compute_scan(&homo_params(), &backend(), None).expect("scan runs"))
}

/// Hypothesis 1 (D2 vs physics): mirroring the upper triangle is only right if
/// E(ω, a, b) really equals E(ω, b, a) for the real pair; check every mirrored
/// entry of every mesh slab, at every adaptive level, against the energy
/// computed directly at its own HalfTurn pose.
#[test]
#[ignore = "exact lysozyme scan: minutes in debug; run in release with --ignored"]
fn mirrored_entries_equal_direct_half_turn_energies() {
    let table = &scan().table;
    assert_eq!(table.twist(), Twist::HalfTurn);
    table.validate_metadata().expect("symmetric slabs");
    let backend = backend();
    let (mut checked, mut levels) = (0, std::collections::BTreeSet::new());
    for ri in 0..table.n_r {
        let Some((energies, level)) = table.energies_at_r(ri) else {
            continue;
        };
        let n_v = level.n_vertices;
        levels.insert(level.n_div);
        let r = table.rmin + ri as f64 * table.dr;
        for oi in 0..table.n_omega {
            if !matches!(
                table.slab_res[ri * table.n_omega + oi],
                SlabResolution::Mesh { .. }
            ) {
                continue;
            }
            let omega = oi as f64 * crate::icoscan::omega_step(Subdivision::Geodesic, 1);
            for vi in 0..n_v {
                for vj in 0..vi {
                    let stored = energies[(vi * n_v + vj) * table.n_omega + oi];
                    let (a, b) = (
                        Vector3::from(level.vertices[vi]),
                        Vector3::from(level.vertices[vj]),
                    );
                    let direct =
                        backend.compute_energy(&PoseParams::new(Twist::HalfTurn, r, omega, &a, &b));
                    assert!(
                        (stored - direct).abs() <= 1e-5 * direct.abs() + 1e-4,
                        "R={r} ω={omega:.3} ({vi},{vj}): stored {stored} vs direct {direct}"
                    );
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 100, "only {checked} mirrored entries checked");
    eprintln!("levels seen: {levels:?}");
}

/// Hypothesis 2 (D3, n-body reader): placing an entry's pose, then moving the
/// whole complex rigidly to an arbitrary lab frame (A rotated, so q_a ≠ 1)
/// and asking pair_energy in either body order, returns that entry.
#[test]
#[ignore = "exact lysozyme scan: minutes in debug; run in release with --ignored"]
fn pair_energy_reads_back_entries_in_any_lab_frame_and_order() {
    let table = &scan().table;
    let beta = 1.0 / crate::thermal_energy(298.15);
    let lab = UnitQuaternion::from_euler_angles(0.7, -1.3, 2.9);
    let shift = Vector3::new(3.0, -11.0, 5.5);
    let mut checked = 0;
    for ri in 1..table.n_r {
        // R = rmin sits on the wall: an ulp below is +inf
        let Some((energies, level)) = table.energies_at_r(ri) else {
            continue;
        };
        let n_v = level.n_vertices;
        let r = table.rmin + ri as f64 * table.dr;
        for oi in 0..table.n_omega {
            if !matches!(
                table.slab_res[ri * table.n_omega + oi],
                SlabResolution::Mesh {
                    interpolate: true,
                    ..
                }
            ) {
                continue;
            }
            let omega = oi as f64 * crate::icoscan::omega_step(Subdivision::Geodesic, 1);
            for vi in (0..n_v).step_by(3) {
                for vj in (0..n_v).step_by(5) {
                    let stored = energies[(vi * n_v + vj) * table.n_omega + oi];
                    if !stored.is_finite() || stored * beta > 30.0 {
                        continue;
                    }
                    let (a, b) = (
                        Vector3::from(level.vertices[vi]),
                        Vector3::from(level.vertices[vj]),
                    );
                    let (q_a, q_b, sep) = table.twist().orient(r, omega, &a, &b);
                    let (qa, qb) = (lab * q_a, lab * q_b);
                    let pa = shift;
                    let pb = shift + lab * sep;
                    let fwd = table.pair_energy(&(pb - pa), &qa, &qb, beta).energy;
                    let rev = table.pair_energy(&(pa - pb), &qb, &qa, beta).energy;
                    assert_eq!(
                        fwd.to_bits(),
                        rev.to_bits(),
                        "order matters at ({vi},{vj},{oi})"
                    );
                    assert!(
                        (fwd - stored).abs() <= 1e-4 * stored.abs() + 1e-3,
                        "R={r} ({vi},{vj},{oi}): lookup {fwd} vs stored {stored}"
                    );
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 20, "only {checked} entries checked");
}

/// Hypothesis 3 (D4): a format-11 legacy Exchange table, slabs asymmetric as
/// legacy scans wrote them, still saves, loads, is accepted by the n-body
/// sampler, keeps its twist, and reads its entries back through the legacy
/// pose; pair_energy stays order-independent.
#[test]
fn legacy_exchange_table_round_trips_and_reads_back() {
    let mut params = homo_params();
    params.homo_dimer = false; // legacy-style full, asymmetric slabs
    params.rmin = 36.0;
    params.rmax = 40.0;
    let mut table = compute_scan(&params, &backend(), None).unwrap().table;
    table.metadata.as_mut().unwrap().point_group = PointGroup::Exchange;
    let bytes = table
        .to_bytes()
        .expect("asymmetric legacy tables still save");
    let table = icotable::Table6DAdaptive::<f32>::from_bytes(&bytes).expect("and load");
    assert_eq!(table.twist(), Twist::Legacy);
    assert!(crate::nbody::PairEnergy::new(table.clone()).is_ok());

    let beta = 1.0 / crate::thermal_energy(298.15);
    let mut checked = 0;
    for ri in 1..table.n_r {
        // R = rmin sits on the wall: an ulp below is +inf
        let Some((energies, level)) = table.energies_at_r(ri) else {
            continue;
        };
        let n_v = level.n_vertices;
        let r = table.rmin + ri as f64 * table.dr;
        for oi in 0..table.n_omega {
            if !matches!(
                table.slab_res[ri * table.n_omega + oi],
                SlabResolution::Mesh {
                    interpolate: true,
                    ..
                }
            ) {
                continue;
            }
            let omega = oi as f64 * crate::icoscan::omega_step(Subdivision::Geodesic, 1);
            let swap_oi = (table.n_omega - oi) % table.n_omega;
            for vi in (0..n_v).step_by(4) {
                for vj in (0..n_v).step_by(7) {
                    let idx = |i: usize, j: usize, o: usize| (i * n_v + j) * table.n_omega + o;
                    let (u, u_swap) = (energies[idx(vi, vj, oi)], energies[idx(vj, vi, swap_oi)]);
                    if !(u.is_finite() && u_swap.is_finite()) || u * beta > 30.0 {
                        continue;
                    }
                    let (a, b) = (
                        Vector3::from(level.vertices[vi]),
                        Vector3::from(level.vertices[vj]),
                    );
                    let (q_a, q_b, sep) = table.twist().orient(r, omega, &a, &b);
                    // Forward order reads the entry back.
                    let fwd = table.lookup(r, omega, &a, &b, Some(beta));
                    assert!((fwd - u).abs() <= 1e-4 * u.abs() + 1e-3, "fwd {fwd} vs {u}");
                    // pair_energy is order-independent on a legacy table.
                    let e1 = table.pair_energy(&sep, &q_a, &q_b, beta).energy;
                    let e2 = table.pair_energy(&-sep, &q_b, &q_a, beta).energy;
                    assert!((e1 - e2).abs() <= 1e-9 * e1.abs(), "{e1} vs {e2}");
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 10, "only {checked} entries checked");
}

/// D5 near HalfTurn's frame pole: directions at and next to −p, where F(d)
/// twists fastest, must still give SIMD/GPU energies matching the CPU.
#[test]
fn backends_agree_at_half_turn_frame_pole() {
    let p = Vector3::new(
        0.325_440_263_453_168_5,
        -0.597_942_632_187_536,
        0.732_497_947_803_387,
    );
    let near = (-p + Vector3::new(1e-7, -2e-7, 0.0)).normalize();
    let dirs = [-p, near, p, Vector3::z(), -Vector3::z()];
    let mut poses = Vec::new();
    for (i, a) in dirs.iter().enumerate() {
        for b in &dirs {
            for omega in [0.0, 1.3, 4.0] {
                poses.push(PoseParams::new(
                    Twist::HalfTurn,
                    32.0 + i as f64,
                    omega,
                    a,
                    b,
                ));
            }
        }
    }
    let pair = test_support::lysozyme();
    let (a, b) = (pair.ref_a.clone(), pair.ref_b.clone());
    let simd = crate::backend::SimdBackend::new(a.clone(), b.clone(), &pair.splines, &pair.coulomb);
    let mut got = vec![("simd", simd.compute_energies(&poses))];
    if !test_support::no_gpu() {
        let gpu =
            crate::backend::GpuBackend::new(a.clone(), b.clone(), &pair.splines, &pair.coulomb)
                .unwrap();
        got.push(("gpu", gpu.compute_energies(&poses)));
    }
    let exact = pair.into_exact(a, b);
    for (label, energies) in got {
        for (pose, u) in poses.iter().zip(energies) {
            let want = exact.compute_energy(pose);
            assert!(
                (u - want).abs() < 1e-3 * want.abs() + 0.05 || (want > 50.0 && u > 50.0),
                "{label} r={}: {u} vs {want}",
                pose.r()
            );
        }
    }
}

/// Probe for D4's diffusion symmetrization: it pairs legacy (vi, vj, ω) with
/// (vj, vi, −ω). Is that what swapping the bodies gives in legacy coordinates?
/// Fails: legacy swap moves the directions too (a=b=+y at ω=0.3 swaps to
/// directions rotated by ω about z), so the pairing has no grid partner.
/// Pre-existing; D4 keeps that behaviour on purpose.
#[test]
#[ignore = "pre-existing legacy defect, not introduced by HalfTurn"]
fn legacy_swap_is_vj_vi_minus_omega() {
    let level = icotable::MeshLevel::new(1);
    let mut worst: f64 = 0.0;
    for (i, a) in level.vertices.iter().enumerate().step_by(3) {
        for b in level.vertices.iter().step_by(4) {
            let (a, b) = (Vector3::from(*a), Vector3::from(*b));
            let omega = 0.3 + 0.1 * i as f64;
            let (q_a, q_b, sep) = Twist::Legacy.orient(20.0, omega, &a, &b);
            let (_, w, da, db) = Twist::Legacy.inverse_orient(&-sep, &q_b, &q_a);
            assert!(
                (da - b).norm() < 1e-9 && (db - a).norm() < 1e-9,
                "a={a:?} b={b:?} da={da:?} db={db:?}"
            );
            let d = (w + omega).rem_euclid(std::f64::consts::TAU);
            worst = worst.max(d.min(std::f64::consts::TAU - d));
        }
    }
    assert!(
        worst < 1e-6,
        "swapped ω differs from −ω by up to {worst:.3} rad"
    );
}
