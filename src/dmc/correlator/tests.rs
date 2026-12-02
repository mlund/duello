use super::*;
use crate::dmc::propagator::DynamicFrame;
use crate::nbody::{Frame, Pose};
use crate::{UnitQuaternion, Vector3};
use approx::assert_relative_eq;
use nalgebra::Matrix3;

const L: f64 = 100.0;

/// A frame from unwrapped positions: wrapped into [0, L) with the crossings
/// counted, as the propagator reads them back.
fn frame(
    copy: usize,
    sweep: u64,
    unwrapped: &[Vector3],
    orientations: &[UnitQuaternion],
) -> DynamicFrame {
    let images = unwrapped
        .iter()
        .map(|r| r.map(|x| (x / L).floor()))
        .collect::<Vec<_>>();
    let poses = unwrapped
        .iter()
        .zip(&images)
        .zip(orientations)
        .map(|((r, n), q)| Pose {
            position: r - n * L,
            orientation: *q,
        })
        .collect();
    DynamicFrame {
        frame: Frame {
            copy,
            sweep,
            box_length: L,
            poses,
        },
        images: images.iter().map(|n| n.map(|x| x as i32).into()).collect(),
        accepted: 0,
        attempted: 0,
        old_overlaps: 0,
        accepted_steps: [0.0; 2],
    }
}

fn lag(curves: &Curves, tau: f64) -> &LagPoint {
    curves
        .lags
        .iter()
        .find(|p| (p.tau - tau).abs() < 1e-9 * tau)
        .unwrap_or_else(|| panic!("no lag {tau}"))
}

// no averaging of positions, so a constant velocity is exact.
#[test]
fn constant_velocity_gives_ballistic_msd() {
    let v = Vector3::new(0.3, -0.4, 1.2);
    let start = [Vector3::new(1.0, 2.0, 3.0), Vector3::new(50.0, 60.0, 70.0)];
    let q = [UnitQuaternion::identity(); 2];
    let dt = 0.5;
    let mut correlator = Correlator::new(2, 1, dt).unwrap();
    for n in 0..600 {
        let r = start.map(|r0| r0 + v * n as f64);
        correlator.observe(&frame(0, n, &r, &q)).unwrap();
    }
    let curves = correlator.curves();
    for k in [1, 5, 7, 8, 40, 64, 448] {
        let point = lag(&curves, k as f64 * dt);
        let steps = k as f64;
        assert_relative_eq!(
            point.msd,
            v.norm_squared() * steps * steps,
            max_relative = 1e-12
        );
    }
}

/// N(0, 1) by Box–Muller.
fn normal(rng: &mut impl rand::Rng) -> f64 {
    let (u, v): (f64, f64) = (rng.gen(), rng.gen());
    (-2.0 * (1.0 - u).ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

fn rng(seed: u64) -> rand_pcg::Pcg64 {
    rand::SeedableRng::seed_from_u64(seed)
}

/// Gaussian steps of `sigma` Å per axis; `copies` × `n` bodies, `frames` frames.
fn random_walk(sigma: [f64; 3], copies: usize, n: usize, frames: usize, dt: f64) -> Correlator {
    let mut correlator = Correlator::new(n, copies, dt).unwrap();
    let mut rng = rng(1);
    let q = vec![UnitQuaternion::identity(); n];
    for copy in 0..copies {
        let mut r = vec![Vector3::repeat(L / 2.0); n];
        for sweep in 0..frames as u64 {
            correlator.observe(&frame(copy, sweep, &r, &q)).unwrap();
            for ri in &mut r {
                *ri += Vector3::from(sigma.map(|s| s * normal(&mut rng)));
            }
        }
    }
    correlator
}

/// Standard error from a 95% interval of a normal estimate.
/// From the 95% interval, as for a normal estimate.
fn standard_error(e: &Estimate) -> f64 {
    let [lo, hi] = e.ci95.unwrap();
    (hi - lo) / (2.0 * 1.96)
}

// σ² = 2·D·Δt per axis, and slope 1 everywhere past the first decade.
#[test]
fn random_walk_gives_its_diffusion_coefficient() {
    let (sigma, dt) = (0.3, 0.1);
    let translation = random_walk([sigma; 3], 20, 40, 1000, dt)
        .curves()
        .translation
        .unwrap();
    let expected = sigma * sigma / (2.0 * dt);
    let d = &translation.d;
    assert!(
        (d.value - expected).abs() < 3.0 * standard_error(d),
        "{d:?} vs {expected}"
    );
    let lags = random_walk([sigma; 3], 1, 1, 1000, dt).curves().lags;
    let past_first_decade = lags.iter().find(|p| p.tau >= 10.0 * dt).unwrap().tau;
    assert_relative_eq!(translation.window[0], past_first_decade);
    let run = 999.0 * dt;
    assert!(
        translation.window[1] <= run / 10.0,
        "{:?}",
        translation.window
    );
}

// With 4096 frames the 3584-frame lag has one origin per copy; such lags
// are reported but must not steer the fit.
#[test]
fn sparsely_sampled_lags_stay_out_of_the_fit() {
    let (frames, dt) = (4096, 0.1);
    let curves = random_walk([0.3; 3], 4, 4, frames, dt).curves();
    let run = (frames - 1) as f64 * dt;
    assert_relative_eq!(curves.lags.last().unwrap().tau, 3584.0 * dt);
    let window = curves.translation.unwrap().window;
    assert!(window[1] <= run / 10.0, "{window:?}");
}

// per-axis D, by hand σ_α²/(2Δt) = 0.05, 0.2, 0.45 Å²/ns.
#[test]
fn anisotropic_walk_gives_each_axis() {
    let (sigma, dt) = ([0.1, 0.2, 0.3], 0.1);
    let translation = random_walk(sigma, 20, 40, 1000, dt)
        .curves()
        .translation
        .unwrap();
    for (d, expected) in translation.axes.iter().zip([0.05, 0.2, 0.45]) {
        assert!(
            (d.value - expected).abs() < 3.0 * standard_error(d),
            "{d:?} vs {expected}"
        );
    }
}

// velocities persist (AR(1), a = 0.8), so MSD per axis is
// s²[n(1+a)/(1−a) − 2a(1−aⁿ)/(1−a)²]: ballistic at first, then 2·D·t with
// D = s²(1+a)/(2(1−a)·Δt). Its log-log slope is above 1.15 below 35 frames
// (1.124 at 40); the quarter-decade smoothing blurs 1.1 into that margin.
#[test]
fn window_excludes_the_ballistic_start() {
    let (a, s, dt, n) = (0.8_f64, 0.2, 0.1, 5);
    let mut correlator = Correlator::new(n, 10, dt).unwrap();
    let mut rng = rng(2);
    let q = vec![UnitQuaternion::identity(); n];
    for copy in 0..10 {
        let mut r = vec![Vector3::zeros(); n];
        let mut v: Vec<Vector3> = (0..n)
            .map(|_| Vector3::from_fn(|_, _| s * normal(&mut rng)))
            .collect();
        for sweep in 0..20_000 {
            correlator.observe(&frame(copy, sweep, &r, &q)).unwrap();
            for (ri, vi) in r.iter_mut().zip(&mut v) {
                *ri += *vi;
                *vi =
                    *vi * a + Vector3::from_fn(|_, _| s * (1.0 - a * a).sqrt() * normal(&mut rng));
            }
        }
    }
    let translation = correlator.curves().translation.unwrap();
    assert!(
        translation.window[0] >= 35.0 * dt,
        "{:?}",
        translation.window
    );
    let expected = s * s * (1.0 + a) / (2.0 * (1.0 - a) * dt);
    let d = &translation.d;
    assert!(
        (d.value - expected).abs() < 3.0 * standard_error(d),
        "{d:?} vs {expected}"
    );
    assert_eq!(translation.check, WindowCheck::Confirmed);
}

/// A free walk of σ = 0.1 per axis plus a cage, an AR(1) offset with
/// a = 0.98 and variance s² = 0.0742: per axis MSD = 0.01·k + 2s²(1 − aᵏ),
/// so D_eff/D∞ = 1 + 0.3·aᵏ falls from 1.25 to within 5% only past k ≈ 80,
/// while the log-log slope stays above 0.92: inside 1 ± 0.1 throughout,
/// as near-contact crowding bends the MSD of a protein solution.
fn caged_walk(copies: usize, n: usize, frames: usize, dt: f64) -> Correlator {
    let (a, s, sigma) = (0.98_f64, 0.0742_f64.sqrt(), 0.1);
    let mut correlator = Correlator::new(n, copies, dt).unwrap();
    let mut rng = rng(3);
    let q = vec![UnitQuaternion::identity(); n];
    let mut gauss = |scale: f64| Vector3::from_fn(|_, _| scale * normal(&mut rng));
    for copy in 0..copies {
        let mut free = vec![Vector3::repeat(L / 2.0); n];
        let mut cage: Vec<Vector3> = (0..n).map(|_| gauss(s)).collect();
        for sweep in 0..frames as u64 {
            let r: Vec<Vector3> = free.iter().zip(&cage).map(|(f, c)| f + c).collect();
            correlator.observe(&frame(copy, sweep, &r, &q)).unwrap();
            for (f, c) in free.iter_mut().zip(&mut cage) {
                *f += gauss(sigma);
                *c = *c * a + gauss(s * (1.0 - a * a).sqrt());
            }
        }
    }
    correlator
}

// The window starts where D_eff stops falling, not where the slope first
// nears one; D∞ = σ²/(2Δt); doubling the start confirms it.
#[test]
fn window_starts_on_the_late_plateau() {
    let dt = 0.1;
    let translation = caged_walk(10, 20, 12_000, dt).curves().translation.unwrap();
    let expected = 0.01 / (2.0 * dt);
    let d = &translation.d;
    assert!(
        (d.value - expected).abs() < 3.0 * standard_error(d),
        "{d:?} vs {expected}"
    );
    assert!(
        translation.window[0] >= 80.0 * dt,
        "{:?}",
        translation.window
    );
    assert_eq!(translation.check, WindowCheck::Confirmed);
    let doubled = translation.start_doubled.unwrap();
    assert_relative_eq!(doubled.value, d.value, max_relative = 0.05);
}

// A run whose longest fitted lag is still in the crossover has no plateau:
// its D is flagged, not passed off as long-time.
#[test]
fn a_run_ending_in_the_crossover_has_no_plateau() {
    let translation = caged_walk(10, 20, 1200, 0.1).curves().translation.unwrap();
    assert_eq!(translation.check, WindowCheck::NoPlateau);
}

// The curves a reader plots to judge the window: on the caged walk D_eff
// falls from 1.25·D∞ and the log-log slope dips below one, then both
// settle (see `caged_walk`).
#[test]
fn lags_carry_d_eff_and_log_log_slope() {
    let dt = 0.1;
    let curves = caged_walk(10, 20, 12_000, dt).curves();
    let d_inf = 0.01 / (2.0 * dt);
    let early = lag(&curves, 0.4);
    let late = lag(&curves, 25.6);
    assert_relative_eq!(early.d_eff.unwrap() / d_inf, 1.27, max_relative = 0.03);
    assert_relative_eq!(late.d_eff.unwrap() / d_inf, 1.0, max_relative = 0.03);
    assert_relative_eq!(early.msd_slope.unwrap(), 0.99, max_relative = 0.02);
    assert!(lag(&curves, 6.4).msd_slope.unwrap() < 0.95);
}

// A plain walk diffuses from the first decade on; a small ensemble's noisy
// last lags mustn't hide that plateau.
#[test]
fn a_small_ensemble_still_finds_its_plateau() {
    for seed_copies in [8, 12, 16, 20] {
        let translation = random_walk([0.3; 3], seed_copies, 1, 4000, 0.1)
            .curves()
            .translation
            .unwrap();
        assert_ne!(translation.check, WindowCheck::NoPlateau, "{seed_copies}");
    }
}

// Confirmation needs the doubled start's relative shift shown within 5%:
// its whole interval, not a symmetric error about the point. A 2% shift
// with interval [1%, 6%] is not; neither is a shift with no interval.
#[test]
fn noise_never_confirms_a_shift() {
    let at = |value: f64, ci95: Option<[f64; 2]>| Estimate { value, ci95 };
    assert!(!translation::confirmed(&at(0.02, Some([0.01, 0.06]))));
    assert!(!translation::confirmed(&at(0.0, None)));
    assert!(!translation::confirmed(&at(-0.02, Some([-0.051, 0.0]))));
    assert!(translation::confirmed(&at(0.02, Some([0.0, 0.04]))));
}

// Four times the replicas halve the interval. Not from fewer than 20:
// Maginn et al. (2019, §4.2.3, p. 6) find the bootstrap "most reliable
// when Nreps ≥ 20", and 5 copies scatter the width by tens of percent.
#[test]
fn bootstrap_interval_covers_d_and_narrows_with_replicas() {
    let (sigma, dt) = (0.3, 0.1);
    let expected = sigma * sigma / (2.0 * dt);
    let width = |copies| {
        let d = random_walk([sigma; 3], copies, 50, 500, dt)
            .curves()
            .translation
            .unwrap()
            .d;
        let [lo, hi] = d.ci95.unwrap();
        assert!((lo..=hi).contains(&expected), "{d:?} vs {expected}");
        hi - lo
    };
    let ratio = width(20) / width(80);
    assert!(
        (1.4..=2.8).contains(&ratio),
        "ratio {ratio}, expected about 2"
    );
}

// One copy has nothing to resample.
#[test]
fn one_copy_has_no_interval() {
    let d = random_walk([0.3; 3], 1, 50, 500, 0.1)
        .curves()
        .translation
        .unwrap()
        .d;
    assert!(d.ci95.is_none());
}

/// `steps` frames of each body turning by `angle` about `axis` in its own
/// frame, from random lab orientations.
fn spin(axis: Vector3, angle: f64, n: usize, steps: usize, dt: f64) -> Correlator {
    let mut correlator = Correlator::new(n, 1, dt).unwrap();
    let mut rng = rng(3);
    let turn = UnitQuaternion::from_scaled_axis(axis.normalize() * angle);
    let mut q: Vec<_> = (0..n)
        .map(|_| crate::random_orientation(&mut rng))
        .collect();
    let r = vec![Vector3::zeros(); n];
    for sweep in 0..steps as u64 {
        correlator.observe(&frame(0, sweep, &r, &q)).unwrap();
        q.iter_mut().for_each(|qi| *qi *= turn);
    }
    correlator
}

// averaged over body directions u, ⟨P_l(u·R u)⟩ = χ_l(θ)/(2l+1), so a
// turn by θ gives C₁ = (1 + 2cos θ)/3 and C₂ = (1 + 2cos θ + 2cos 2θ)/5.
#[test]
fn fixed_axis_rotation_gives_c1_and_c2() {
    let (omega, dt) = (0.01, 0.5);
    let curves = spin(Vector3::new(1.0, 2.0, 3.0), omega, 5, 600, dt).curves();
    for k in [1, 7, 16, 56, 448] {
        let point = lag(&curves, k as f64 * dt);
        let theta = k as f64 * omega;
        assert_relative_eq!(point.c1, (1.0 + 2.0 * theta.cos()) / 3.0, epsilon = 1e-12);
        let c2 = (1.0 + 2.0 * theta.cos() + 2.0 * (2.0 * theta).cos()) / 5.0;
        assert_relative_eq!(point.c2, c2, epsilon = 1e-12);
    }
}

// I9: x hops 99.9 ↔ 100.1 Å across the edge of a 100 Å box, so the
// wrapped coordinate jumps by 99.8 Å while the body moves 0.2 Å.
#[test]
fn crossing_the_box_edge_is_no_jump() {
    let mut correlator = Correlator::new(1, 1, 1.0).unwrap();
    let q = [UnitQuaternion::identity()];
    for n in 0..20 {
        let x = if n % 2 == 0 { 99.9 } else { 100.1 };
        correlator
            .observe(&frame(0, n, &[Vector3::new(x, 1.0, 1.0)], &q))
            .unwrap();
    }
    let curves = correlator.curves();
    assert_relative_eq!(lag(&curves, 1.0).msd, 0.04, max_relative = 1e-9);
    assert_relative_eq!(lag(&curves, 2.0).msd, 0.0, epsilon = 1e-12);
}

// A frame for another run is refused, not mixed in.
#[test]
fn mismatched_frames_are_refused() {
    let mut correlator = Correlator::new(2, 1, 1.0).unwrap();
    let q = [UnitQuaternion::identity(); 2];
    let r = [Vector3::zeros(); 2];
    assert!(matches!(
        correlator.observe(&frame(1, 0, &r, &q)),
        Err(DynamicsError::FrameMismatch(_))
    ));
    assert!(matches!(
        correlator.observe(&frame(0, 0, &r[..1], &q[..1])),
        Err(DynamicsError::FrameMismatch(_))
    ));
    assert!(correlator.curves().lags.is_empty());
    assert!(Correlator::new(2, 1, 0.0).is_err());
    assert!(Correlator::new(0, 1, 1.0).is_err());
}

/// Gaussian rotation vectors of `sigma` rad per body axis, applied in the
/// body frame (q ← q·exp(ω)); bodies start at random orientations.
fn tumble(sigma: [f64; 3], copies: usize, n: usize, frames: usize, dt: f64) -> Correlator {
    let mut correlator = Correlator::new(n, copies, dt).unwrap();
    let mut rng = rng(4);
    let r = vec![Vector3::zeros(); n];
    for copy in 0..copies {
        let mut q: Vec<_> = (0..n)
            .map(|_| crate::random_orientation(&mut rng))
            .collect();
        for sweep in 0..frames as u64 {
            correlator.observe(&frame(copy, sweep, &r, &q)).unwrap();
            for qi in &mut q {
                let omega = Vector3::from(sigma.map(|s| s * normal(&mut rng)));
                *qi *= UnitQuaternion::from_scaled_axis(omega);
            }
        }
    }
    correlator
}

// no turn, no spread.
#[test]
fn still_bodies_have_zero_quaternion_covariance() {
    let curves = spin(Vector3::x(), 0.0, 3, 100, 1.0).curves();
    for point in &curves.lags {
        assert_relative_eq!(point.q_cov.norm(), 0.0, epsilon = 1e-12);
    }
}

// a turn by θ about body axis u has vector part v = sin(θ/2)·u,
// and every body and origin gives the same, so Q̃ = v vᵀ.
#[test]
fn fixed_turn_gives_its_outer_product() {
    let (axis, omega) = (Vector3::new(1.0, 2.0, 3.0).normalize(), 0.02);
    let curves = spin(axis, omega, 4, 200, 1.0).curves();
    for k in [1.0, 5.0, 24.0, 64.0] {
        let v = (k * omega / 2.0).sin() * axis;
        assert_relative_eq!(lag(&curves, k).q_cov, v * v.transpose(), epsilon = 1e-12);
    }
}

// Favro's isotropic limit, Q_ii = (1 − e^(−2Dτ))/4, so Tr Q̃ → ¾,
// Q̃ stays diagonal, and Eq. 11 returns D = σ²/(2Δt) on every axis. The
// direction-averaged C_l decay as e^(−l(l+1)Dτ): τ₁ = 1/(2D), τ₂ = 1/(6D).
#[test]
fn isotropic_tumbling_gives_one_rotational_d() {
    let (sigma, dt) = (0.1, 0.1);
    let curves = tumble([sigma; 3], 20, 25, 1500, dt).curves();
    let last = curves.lags.last().unwrap();
    assert_relative_eq!(last.q_cov.trace(), 0.75, epsilon = 0.02);
    // Off-diagonal noise is about 0.2/√(bodies) per lag.
    for point in &curves.lags {
        let off = [(0, 1), (0, 2), (1, 2)].map(|(i, j)| point.q_cov[(i, j)].abs());
        assert!(
            off.iter().all(|&x| x < 0.05),
            "{:?} at {}",
            point.q_cov,
            point.tau
        );
    }
    let expected = sigma * sigma / (2.0 * dt);
    let early = curves.lags.iter().find(|p| p.tau >= 1.0).unwrap();
    for d in early.rotation_d.unwrap() {
        assert_relative_eq!(d, expected, max_relative = 0.1);
    }
    let rotation = curves.rotation.unwrap();
    for d in rotation.d.iter().chain([&rotation.d_iso]) {
        assert!(
            (d.value - expected).abs() < 3.0 * standard_error(d),
            "{d:?} vs {expected}"
        );
    }
    for (tau, l) in [(&rotation.tau1, 1.0), (&rotation.tau2, 2.0)] {
        let tau = tau.as_ref().unwrap();
        let expected = 1.0 / (l * (l + 1.0) * expected);
        assert!(
            (tau.value - expected).abs() < 3.0 * standard_error(tau),
            "{tau:?} vs {expected}"
        );
    }
}

// I12: a turn by θ about body x seen from 10 random lab
// orientations is the same body-frame increment, so Q̃ = diag(sin²(θ/2), 0, 0).
// The lab-frame increment q(t)·q(t+τ)⁻¹ would spread it over the lab axes.
#[test]
fn quaternion_covariance_is_body_frame() {
    let theta = 0.3;
    let curves = spin(Vector3::x(), theta, 10, 4, 1.0).curves();
    let expected = Matrix3::from_diagonal(&Vector3::new((theta / 2.0).sin().powi(2), 0.0, 0.0));
    assert_relative_eq!(lag(&curves, 1.0).q_cov, expected, epsilon = 1e-12);
}

// body-frame steps with σ_i per body axis give, by hand,
// D_i = σ_i²/(2Δt) = 0.0125, 0.05, 0.1125 rad²/ns, in that order.
#[test]
fn anisotropic_tumbling_gives_three_ordered_d() {
    let (sigma, dt) = ([0.05, 0.1, 0.15], 0.1);
    let rotation = tumble(sigma, 20, 25, 1500, dt).curves().rotation.unwrap();
    for (d, s) in rotation.d.iter().zip(sigma) {
        let expected = s * s / (2.0 * dt);
        assert!(
            (d.value - expected).abs() < 3.0 * standard_error(d),
            "{d:?} vs {expected}"
        );
    }
}

type Trajectory = Vec<Vec<Vec<(Vector3, UnitQuaternion)>>>;

/// [copy][frame][body]: Gaussian translation steps `sigma` Å and body-frame
/// rotation steps `turn` rad per axis, on top of a constant `drift` and `spin`.
fn trajectory(
    copies: usize,
    n: usize,
    frames: usize,
    noise: [f64; 2],
    drift: Vector3,
    spin: Vector3,
) -> Trajectory {
    let mut rng = rng(5);
    let spin = UnitQuaternion::from_scaled_axis(spin);
    (0..copies)
        .map(|_| {
            let mut body: Vec<_> = (0..n)
                .map(|_| {
                    (
                        Vector3::repeat(L / 2.0),
                        crate::random_orientation(&mut rng),
                    )
                })
                .collect();
            (0..frames)
                .map(|_| {
                    let now = body.clone();
                    for (r, q) in &mut body {
                        *r += drift + Vector3::from_fn(|_, _| noise[0] * normal(&mut rng));
                        let omega = Vector3::from_fn(|_, _| noise[1] * normal(&mut rng));
                        *q = *q * spin * UnitQuaternion::from_scaled_axis(omega);
                    }
                    now
                })
                .collect()
        })
        .collect()
}

/// MSD, C₁, C₂ and Q̃'s six entries over every origin, per copy. C_l come
/// from the rotation matrix: ⟨uᵀRu⟩ = Tr R/3 and
/// ⟨(uᵀRu)²⟩ = ((Tr R)² + 3 + Tr R²)/15 over unit vectors u.
fn direct(copy: &[Vec<(Vector3, UnitQuaternion)>], k: usize) -> [f64; 9] {
    let mut sum = [0.0; 9];
    let mut count = 0.0;
    for (a, b) in copy.iter().zip(&copy[k..]) {
        for ((ra, qa), (rb, qb)) in a.iter().zip(b) {
            let dq = qa.inverse() * qb;
            let rot = dq.to_rotation_matrix().into_inner();
            let tr = rot.trace();
            let p2 = 1.5 * (tr * tr + 3.0 + (rot * rot).trace()) / 15.0 - 0.5;
            let v = dq.imag();
            let values = [
                (rb - ra).norm_squared(),
                tr / 3.0,
                p2,
                v.x * v.x,
                v.y * v.y,
                v.z * v.z,
                v.x * v.y,
                v.x * v.z,
                v.y * v.z,
            ];
            sum.iter_mut().zip(values).for_each(|(s, x)| *s += x);
            count += 1.0;
        }
    }
    sum.map(|s| s / count)
}

fn decimated(point: &LagPoint) -> [f64; 9] {
    let q = point.q_cov;
    [
        point.msd,
        point.c1,
        point.c2,
        q[(0, 0)],
        q[(1, 1)],
        q[(2, 2)],
        q[(0, 1)],
        q[(0, 2)],
        q[(1, 2)],
    ]
}

fn correlate(trajectory: &Trajectory, dt: f64) -> Curves {
    let n = trajectory[0][0].len();
    let mut correlator = Correlator::new(n, trajectory.len(), dt).unwrap();
    for (c, copy) in trajectory.iter().enumerate() {
        for (sweep, bodies) in (0..).zip(copy) {
            let (r, q): (Vec<_>, Vec<_>) = bodies.iter().copied().unzip();
            correlator.observe(&frame(c, sweep, &r, &q)).unwrap();
        }
    }
    correlator.curves()
}

// decimation keeps raw poses, so each lag is an unbiased (if
// noisier) estimate of the all-origins one: per copy, their difference
// averages to 0 for a random trajectory, and is 0 for a deterministic one.
// 5 standard errors since ~225 lag × entry pairs are checked on 24 copies.
#[test]
fn decimation_agrees_with_all_origins() {
    let noisy = trajectory(
        24,
        10,
        1000,
        [0.3, 0.05],
        Vector3::zeros(),
        Vector3::zeros(),
    );
    let differences: Vec<Vec<(usize, [f64; 9])>> = noisy
        .iter()
        .map(|copy| {
            let curves = correlate(&vec![copy.clone()], 1.0);
            curves
                .lags
                .iter()
                .map(|point| {
                    let k = point.tau.round() as usize;
                    let want = direct(copy, k);
                    (k, std::array::from_fn(|i| decimated(point)[i] - want[i]))
                })
                .collect()
        })
        .collect();
    let m = differences.len() as f64;
    for (lag, (k, _)) in differences[0].iter().enumerate() {
        for i in 0..9 {
            let d: Vec<f64> = differences.iter().map(|c| c[lag].1[i]).collect();
            let mean = d.iter().sum::<f64>() / m;
            let se = (d.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (m - 1.0) / m).sqrt();
            assert!(
                mean.abs() <= 5.0 * se + 1e-12,
                "lag {k}, entry {i}: {mean} ± {se}"
            );
        }
    }
    let steady = trajectory(
        1,
        3,
        2000,
        [0.0, 0.0],
        Vector3::new(0.1, 0.2, -0.3),
        Vector3::new(0.0, 0.002, 0.001),
    );
    for point in &correlate(&steady, 1.0).lags {
        let expected = direct(&steady[0], point.tau.round() as usize);
        for (got, want) in decimated(point).iter().zip(expected) {
            assert_relative_eq!(*got, want, epsilon = 1e-9, max_relative = 1e-9);
        }
    }
}

// q and −q are the same orientation, so flipping random stored
// signs changes no output.
#[test]
fn quaternion_sign_changes_nothing() {
    let original = trajectory(4, 5, 600, [0.3, 0.1], Vector3::zeros(), Vector3::zeros());
    let mut rng = rng(6);
    let mut flipped = original.clone();
    for (_, q) in flipped.iter_mut().flatten().flatten() {
        if rand::Rng::gen_bool(&mut rng, 0.5) {
            *q = UnitQuaternion::new_unchecked(-q.into_inner());
        }
    }
    let (a, b) = (correlate(&original, 0.1), correlate(&flipped, 0.1));
    for (p, q) in a.lags.iter().zip(&b.lags) {
        for (x, y) in decimated(p).iter().zip(decimated(q)) {
            assert_relative_eq!(*x, y, epsilon = 1e-12);
        }
    }
    let (ra, rb) = (a.rotation.unwrap(), b.rotation.unwrap());
    for (x, y) in ra.d.iter().zip(&rb.d) {
        assert_relative_eq!(x.value, y.value, max_relative = 1e-9);
    }
    assert_relative_eq!(
        ra.tau1.unwrap().value,
        rb.tau1.unwrap().value,
        max_relative = 1e-9
    );
}

// I9: a repeated, reordered or unevenly spaced frame would put a wrong time on
// every lag after it, so it is refused and leaves the curves unchanged.
#[test]
fn frames_off_the_cadence_are_refused() {
    let mut correlator = Correlator::new(1, 2, 1.0).unwrap();
    let (r, q) = ([Vector3::zeros()], [UnitQuaternion::identity()]);
    let at = |copy, sweep| frame(copy, sweep, &r, &q);
    for sweep in [10, 15, 20] {
        correlator.observe(&at(0, sweep)).unwrap();
    }
    let before = correlator.curves().lags.len();
    // Copies share the stride: copy 1 may start anywhere, then step by 5.
    correlator.observe(&at(1, 3)).unwrap();
    for (copy, sweep) in [(0, 20), (0, 15), (0, 26), (1, 4)] {
        assert!(
            matches!(
                correlator.observe(&at(copy, sweep)),
                Err(DynamicsError::FrameMismatch(_))
            ),
            "copy {copy} sweep {sweep}"
        );
    }
    assert_eq!(correlator.curves().lags.len(), before);
    correlator.observe(&at(0, 25)).unwrap();
}

mod adversarial {
    use super::*;

    // No panics on input: `new` validates copies only as positive, then
    // allocates one store per copy, so an absurd count panics with
    // "capacity overflow" instead of returning an error.
    #[test]
    fn absurd_copy_count_is_an_error_not_a_panic() {
        let result = std::panic::catch_unwind(|| Correlator::new(1, usize::MAX, 1.0).is_err());
        assert!(matches!(result, Ok(true)), "panicked: {}", result.is_err());
    }

    // Bootstrap: `estimate` keeps only the draws `f` accepts. With copy A
    // spinning (C₁ < 0 at some fitted lag) and copy B still (C₁ = 1, so
    // −ln C₁ = 0), both {A,A} and {B,B} draws fail and only the mixed draws,
    // each equal to the pooled value, survive: a zero-width "95% interval"
    // for two wildly different replicas.
    #[test]
    fn dropped_bootstrap_draws_do_not_collapse_the_interval() {
        let mut correlator = Correlator::new(1, 2, 1.0).unwrap();
        let r = [Vector3::zeros()];
        let turn = UnitQuaternion::from_scaled_axis(Vector3::z() * 0.1);
        let mut q = UnitQuaternion::identity();
        for sweep in 0..200 {
            correlator.observe(&frame(0, sweep, &r, &[q])).unwrap();
            correlator
                .observe(&frame(1, sweep, &r, &[UnitQuaternion::identity()]))
                .unwrap();
            q *= turn;
        }
        let tau1 = correlator.curves().rotation.and_then(|r| r.tau1).unwrap();
        if let Some([lo, hi]) = tau1.ci95 {
            assert!(
                hi - lo > 1e-9 * tau1.value.abs(),
                "zero-width CI {:?} around {} from disagreeing copies",
                tau1.ci95,
                tau1.value
            );
        }
    }

    // Principal axes picked from noisy, isotropic Q̃ split D_x ≤ D_y ≤ D_z
    // apart (an order statistic, about ±8% with 2 bodies × 20 copies), so
    // the per-axis values are a diagnostic. The trace needs no axes; its
    // interval covers the truth with few bodies (at 2 bodies this seed
    // misses by 2.3σ, which a 95% interval allows).
    #[test]
    fn isotropic_d_is_unbiased_with_few_bodies() {
        let (sigma, dt) = (0.1, 0.1);
        let rotation = tumble([sigma; 3], 20, 4, 1500, dt)
            .curves()
            .rotation
            .unwrap();
        let expected = sigma * sigma / (2.0 * dt);
        let [lo, hi] = rotation.d_iso.ci95.unwrap();
        assert!(
            lo <= expected && expected <= hi,
            "{:?} vs {expected}",
            rotation.d_iso
        );
    }
}

// One copy (allowed by `DynamicSpec`) has no bootstrap draws: every SE is
// 0, so the plateau bounds stay a bare 5% on noisy late rates and a plain
// walk is flagged as still falling.
#[test]
fn one_copy_is_never_said_to_have_no_plateau() {
    let translation = random_walk([0.3; 3], 1, 50, 4000, 0.1)
        .curves()
        .translation
        .unwrap();
    // No draws: no noise scale, so neither a trend nor agreement is shown.
    assert_eq!(
        translation.check,
        WindowCheck::Unconfirmed,
        "{:?}",
        translation.window
    );
}

// Frozen bodies, MSD zero at every lag: no panic, no NaN, never confirmed.
#[test]
fn frozen_bodies_are_never_confirmed() {
    let curves = random_walk([0.0; 3], 4, 3, 2000, 0.1).curves();
    assert!(curves
        .lags
        .iter()
        .all(|l| l.d_eff.is_none() && l.msd_slope.is_none()));
    if let Some(t) = curves.translation {
        assert_ne!(t.check, WindowCheck::Confirmed);
        assert!(t.d.value.is_finite());
    }
}
