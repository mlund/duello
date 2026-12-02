//! What a dynamic run reports, in simulation and experimental units.

use super::correlator::{self, Curves, WindowCheck};
use super::spec::{DynamicReference, DynamicSpec};
use serde::{Deserialize, Serialize};

/// A value with its 95% interval over copies; no interval from one copy.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Estimate {
    pub value: f64,
    pub ci95: Option<[f64; 2]>,
}

impl Estimate {
    /// `k·x`, for k > 0.
    fn times(self, k: f64) -> Self {
        Self {
            value: k * self.value,
            ci95: self.ci95.map(|ci| ci.map(|x| k * x)),
        }
    }

    /// `k/x` for k > 0; the bounds swap. None unless x > 0, and no
    /// interval unless its lower bound is, as k/x has no finite bound
    /// otherwise and JSON has no infinity.
    fn over(self, k: f64) -> Option<Self> {
        (self.value > 0.0).then(|| Self {
            value: k / self.value,
            ci95: self
                .ci95
                .filter(|[lo, _]| *lo > 0.0)
                .map(|[lo, hi]| [k / hi, k / lo]),
        })
    }
}

impl From<&correlator::Estimate> for Estimate {
    fn from(e: &correlator::Estimate) -> Self {
        Self {
            value: e.value,
            ci95: e.ci95,
        }
    }
}

/// Results of a dynamic run. Times are on the proposal clock (I3): one
/// sweep is δt.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DynamicReport {
    pub reference: DynamicReference,
    /// Accepted over attempted moves in production; None before two frames.
    pub acceptance: Option<f64>,
    /// Frames observed per copy.
    pub frames: u64,
    /// Lag times (ns) and, per lag, MSD (Å²), ⟨P₁⟩, ⟨P₂⟩ and Tr Q̃.
    pub lag: Vec<f64>,
    pub msd: Vec<f64>,
    /// Per lag, local ⅙ dMSD/dτ (Å²/ns) and log-log slope of the MSD: the
    /// curves that place the Einstein window. Empty from format 11, which
    /// predates them.
    #[serde(default)]
    pub d_eff: Vec<Option<f64>>,
    #[serde(default)]
    pub msd_slope: Vec<Option<f64>>,
    pub c1: Vec<f64>,
    pub c2: Vec<f64>,
    pub trace_q: Vec<f64>,
    /// D_t, Å²/ns, and per lab axis.
    pub d_t: Option<Estimate>,
    pub d_axes: Option<[Estimate; 3]>,
    /// Isotropic D_r from Tr Q̃, 1/ns.
    pub d_rot: Option<Estimate>,
    /// D_x ≤ D_y ≤ D_z from Q̃, 1/ns; a diagnostic of isotropy.
    pub d_rot_axes: Option<[Estimate; 3]>,
    /// First and last lag of the Einstein fit, ns.
    pub fit_window: Option<[f64; 2]>,
    /// Whether that window is long-time diffusion; see [`WindowCheck`].
    /// `None` from format 11, whose window rule had no such check.
    #[serde(default)]
    pub window_check: Option<WindowCheck>,
    /// D_t, Å²/ns, with the window's start doubled.
    #[serde(default)]
    pub window_start_doubled: Option<Estimate>,
    /// Format 11's D_t with the window starting half a decade earlier and
    /// later. Kept so a resave isn't lossy; new runs leave it `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_sensitivity: Option<[Option<f64>; 2]>,
    /// √MSD at the longest lag over the body's radius of gyration.
    pub rms_over_rg: Option<f64>,
    /// τ₁ and τ₂ of ⟨P₁⟩ and ⟨P₂⟩, ns.
    pub tau: [Option<Estimate>; 2],
    /// Realised ns between frames (I9).
    pub frame_interval: f64,
    pub equilibrated: bool,
    /// Recording stopped at `max_trajectory_bytes`; analysis did not.
    pub trajectory_truncated: bool,
    pub experimental: ExperimentalView,
    /// A heuristic comparison on another clock; see [`Rescaled`].
    pub rescaled: Option<Rescaled>,
}

/// The proposal-clock results on the acceptance-rescaled clock Δt = A·δt:
/// a heuristic comparison, not a measurement.
///
/// García Daza, Cuetos & Patti, arXiv:2006.03510v1 (PRE 102, 013302, 2020),
/// p. 4: "To relate the DMC simulation time step, δt_MC, to the time unit
/// in a BD simulation, t_BD, we apply the Einstein relation", Eq. (7)
/// δξ² = 2D δt_MC, giving Eq. (9) t_BD = (A/3)·C_MC·δt_MC; they credit the
/// rescaling to Patti & Cuetos, PRE 86, 011403 (2012) (their ref. 6). The
/// ⅓ and C_MC belong to their uniform moves of maximum δξ. Ours are
/// Gaussian with variance σ² = 2Dδt per axis, so the same argument,
/// ⟨ξ²⟩ = A·σ² = 2D·t, gives t = A·δt. That step assumes acceptance is
/// independent of the proposed step; contact and Metropolis rejections
/// favour short steps, so the accepted translational and rotational
/// variances can each differ from A·σ². Hence a heuristic, reported only
/// for comparison and never fed back into the run.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rescaled {
    /// D_t / A, Å²/ns.
    pub d_t: Option<Estimate>,
    /// τ₁·A and τ₂·A, ns.
    pub tau: [Option<Estimate>; 2],
}

/// The results as experiments report them, so every client shows the same.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ExperimentalView {
    /// Self-diffusion, µm²/s, as PFG-NMR, FRAP or FCS measure it.
    pub d_self: Option<Estimate>,
    /// D_s/D₀.
    pub d_self_ratio: Option<Estimate>,
    /// Rotational correlation time τ₂ of ⟨P₂⟩, ns (NMR relaxation,
    /// fluorescence anisotropy).
    pub tau_c: Option<Estimate>,
    /// τ_c over the isotropic infinite-dilution 1/(6·D_r).
    pub tau_c_ratio: Option<Estimate>,
    /// η·D₀/D_s, mPa·s: the viscosity Stokes–Einstein would infer.
    pub microviscosity: Option<Estimate>,
    /// mg/mL.
    pub concentration: f64,
}

/// 1 Å²/ns = 10⁻²⁰ m² / 10⁻⁹ s = 10⁻¹¹ m²/s = 10 µm²/s.
const UM2_PER_S_IN_A2_PER_NS: f64 = 10.0;
const MPA_S_IN_PA_S: f64 = 1000.0;

impl ExperimentalView {
    fn new(
        d_t: Option<Estimate>,
        tau_c: Option<Estimate>,
        reference: &DynamicReference,
        concentration: f64,
    ) -> Self {
        let d0 = reference.d_t;
        let eta = reference.viscosity.map(|eta| eta * MPA_S_IN_PA_S);
        Self {
            d_self: d_t.map(|d| d.times(UM2_PER_S_IN_A2_PER_NS)),
            d_self_ratio: d_t.map(|d| d.times(1.0 / d0)),
            tau_c,
            tau_c_ratio: tau_c.map(|t| t.times(6.0 * reference.d_r)),
            microviscosity: d_t.zip(eta).and_then(|(d, eta)| d.over(eta * d0)),
            concentration,
        }
    }
}

/// What a report needs besides the curves.
pub(super) struct Facts<'a> {
    pub reference: &'a DynamicReference,
    pub frame_interval: f64,
    pub equilibrated: bool,
    pub trajectory_truncated: bool,
    pub acceptance: Option<f64>,
    pub frames: u64,
    /// Å.
    pub radius_of_gyration: f64,
    /// mg/mL.
    pub concentration: f64,
}

pub(super) fn build(curves: &Curves, facts: &Facts) -> DynamicReport {
    let lags = &curves.lags;
    let translation = curves.translation.as_ref();
    let rotation = curves.rotation.as_ref();
    let d_t = translation.map(|t| Estimate::from(&t.d));
    let tau = rotation.map_or([None, None], |r| {
        [r.tau1.as_ref(), r.tau2.as_ref()].map(|t| t.map(Estimate::from))
    });
    let rescaled = facts.acceptance.filter(|&a| a > 0.0).map(|a| Rescaled {
        d_t: d_t.map(|d| d.times(1.0 / a)),
        tau: tau.map(|t| t.map(|t| t.times(a))),
    });
    DynamicReport {
        reference: facts.reference.clone(),
        acceptance: facts.acceptance,
        frames: facts.frames,
        lag: lags.iter().map(|l| l.tau).collect(),
        msd: lags.iter().map(|l| l.msd).collect(),
        d_eff: lags.iter().map(|l| l.d_eff).collect(),
        msd_slope: lags.iter().map(|l| l.msd_slope).collect(),
        c1: lags.iter().map(|l| l.c1).collect(),
        c2: lags.iter().map(|l| l.c2).collect(),
        trace_q: lags.iter().map(|l| l.q_cov.trace()).collect(),
        d_t,
        d_axes: translation.map(|t| t.axes.each_ref().map(Estimate::from)),
        d_rot: rotation.map(|r| Estimate::from(&r.d_iso)),
        d_rot_axes: rotation.map(|r| r.d.each_ref().map(Estimate::from)),
        fit_window: translation.map(|t| t.window),
        window_check: translation.map(|t| t.check),
        window_start_doubled: translation
            .and_then(|t| t.start_doubled.as_ref().map(Estimate::from)),
        window_sensitivity: None,
        rms_over_rg: lags
            .last()
            .filter(|_| facts.radius_of_gyration > 0.0)
            .map(|l| l.msd.sqrt() / facts.radius_of_gyration),
        tau,
        frame_interval: facts.frame_interval,
        equilibrated: facts.equilibrated,
        trajectory_truncated: facts.trajectory_truncated,
        experimental: ExperimentalView::new(d_t, tau[1], facts.reference, facts.concentration),
        rescaled,
    }
}

impl DynamicReport {
    /// One row per lag, with the fits as `#` comments.
    pub fn to_csv(&self) -> String {
        let mut csv = String::from("# Dynamic MC; times on the proposal clock (one sweep = δt)\n");
        let fit = |name: &str, e: Option<Estimate>, unit: &str| {
            e.map_or(String::new(), |e| {
                format!("# {name} = {} {unit}\n", e.value)
            })
        };
        csv += &fit("D_t", self.d_t, "Å²/ns");
        csv += &fit("D_r", self.d_rot, "1/ns");
        csv += &fit("tau_1", self.tau[0], "ns");
        csv += &fit("tau_2", self.tau[1], "ns");
        if let (Some([from, to]), Some(check)) = (self.fit_window, self.window_check) {
            csv += &format!("# fit window = {from}..{to} ns, {check}\n");
        }
        csv += &fit("D_t, start doubled", self.window_start_doubled, "Å²/ns");
        csv += "lag_ns,msd_A2,d_eff_A2_per_ns,msd_slope,c1,c2,trace_q\n";
        // Read back from a file, columns may differ in length: blank, not panic.
        let cell = |x: Option<f64>| x.map_or(String::new(), |x| x.to_string());
        let at = |v: &[f64], i: usize| cell(v.get(i).copied());
        let maybe = |v: &[Option<f64>], i: usize| cell(v.get(i).copied().flatten());
        for i in 0..self.lag.len() {
            let row = [
                at(&self.lag, i),
                at(&self.msd, i),
                maybe(&self.d_eff, i),
                maybe(&self.msd_slope, i),
                at(&self.c1, i),
                at(&self.c2, i),
                at(&self.trace_q, i),
            ];
            csv += &row.join(",");
            csv.push('\n');
        }
        csv
    }
}

/// A saved dynamic run: what was asked and what came out.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DynamicRecord {
    pub spec: DynamicSpec,
    pub report: DynamicReport,
}

/// Two lags of a plausible run, for tests.
#[cfg(test)]
fn sample_lags() -> Vec<correlator::LagPoint> {
    let lag = |tau: f64| correlator::LagPoint {
        tau,
        msd: 60.0 * tau,
        d_eff: Some(10.0),
        msd_slope: Some(1.0),
        c1: (-0.04 * tau).exp(),
        c2: (-0.12 * tau).exp(),
        q_cov: nalgebra::Matrix3::from_diagonal_element(0.25 * (1.0 - (-0.04 * tau).exp())),
        rotation_d: None,
    };
    vec![lag(0.1), lag(0.2)]
}

/// Facts of a finished, equilibrated three-frame run, for tests.
#[cfg(test)]
fn sample_facts(reference: &DynamicReference) -> Facts<'_> {
    Facts {
        reference,
        frame_interval: 0.1,
        equilibrated: true,
        trajectory_truncated: false,
        acceptance: None,
        frames: 3,
        radius_of_gyration: 14.0,
        concentration: 1.0,
    }
}

/// A small finished record, for tests elsewhere in the crate.
#[cfg(test)]
pub(crate) fn sample_record() -> DynamicRecord {
    let curves = Curves {
        lags: sample_lags(),
        translation: None,
        rotation: None,
    };
    let reference = tests::reference();
    let facts = Facts {
        equilibrated: false,
        trajectory_truncated: true,
        acceptance: Some(0.8),
        concentration: 20.0,
        ..sample_facts(&reference)
    };
    DynamicRecord {
        spec: DynamicSpec::default(),
        report: build(&curves, &facts),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lysozyme-like: D₀ = 10.98 Å²/ns, D_r = 0.02 /ns, water at 25 °C.
    pub(super) fn reference() -> DynamicReference {
        DynamicReference {
            d_t: 10.98,
            d_r: 0.02,
            viscosity: Some(0.89e-3),
            time_step: 0.01,
            translation_sigma: 0.47,
            rotation_sigma: 0.02,
            model: "given".into(),
            hydro_context: None,
        }
    }

    fn exact(value: f64) -> Estimate {
        Estimate {
            value,
            ci95: Some([0.9 * value, 1.1 * value]),
        }
    }

    /// 1 Å²/ns = 10 µm²/s: D₀ = 10.98 Å²/ns is 109.8 µm²/s, and
    /// D_s = 0.42·D₀ = 4.6116 Å²/ns is 46.116 µm²/s. η_micro = 0.89 mPa·s
    /// / 0.42 = 2.119 mPa·s. τ_c⁰ = 1/(6·0.02) = 8.333 ns, so τ_c = 17.5 ns
    /// is 2.1 τ_c⁰.
    #[test]
    fn experimental_units_by_hand() {
        let view =
            ExperimentalView::new(Some(exact(4.6116)), Some(exact(17.5)), &reference(), 286.0);
        let close = |e: Option<Estimate>, v: f64| {
            approx::assert_relative_eq!(e.unwrap().value, v, max_relative = 1e-4)
        };
        close(view.d_self, 46.116);
        close(view.d_self_ratio, 0.42);
        close(view.microviscosity, 0.89 / 0.42);
        close(view.tau_c, 17.5);
        close(view.tau_c_ratio, 2.1);
        assert_eq!(view.concentration, 286.0);
        // The viscosity interval flips: the fast end of D gives the low η.
        let [lo, hi] = view.microviscosity.unwrap().ci95.unwrap();
        approx::assert_relative_eq!(lo, 0.89 / (1.1 * 0.42), max_relative = 1e-4);
        approx::assert_relative_eq!(hi, 0.89 / (0.9 * 0.42), max_relative = 1e-4);
    }

    /// A bootstrap interval reaching D ≤ 0 has no finite η bound, and a
    /// non-finite value would not survive JSON.
    #[test]
    fn viscosity_needs_a_positive_diffusion() {
        let wide = Estimate {
            value: 4.0,
            ci95: Some([-0.5, 8.0]),
        };
        let view = ExperimentalView::new(Some(wide), None, &reference(), 1.0);
        let eta = view.microviscosity.unwrap();
        assert!(eta.value.is_finite() && eta.ci95.is_none());
        let stalled = Estimate {
            value: 0.0,
            ci95: None,
        };
        let view = ExperimentalView::new(Some(stalled), None, &reference(), 1.0);
        assert!(view.microviscosity.is_none());
        let unknown = DynamicReference {
            viscosity: None,
            ..reference()
        };
        let view = ExperimentalView::new(Some(exact(4.0)), None, &unknown, 1.0);
        assert!(view.microviscosity.is_none());
    }

    #[test]
    fn without_data_there_is_nothing_to_view() {
        let view = ExperimentalView::new(None, None, &reference(), 1.0);
        assert_eq!(
            view,
            ExperimentalView {
                concentration: 1.0,
                ..ExperimentalView::default()
            }
        );
    }

    fn estimate(value: f64) -> correlator::Estimate {
        correlator::Estimate { value, ci95: None }
    }

    /// Δt = A·δt: at A = 0.5, D_t = 4 Å²/ns becomes 8, and τ₂ = 10 ns
    /// becomes 5 ns; the proposal-clock values stay as they are (I3).
    #[test]
    fn rescaling_divides_d_and_multiplies_tau_by_acceptance() {
        use super::correlator::{Rotation, Translation};
        let curves = Curves {
            lags: vec![],
            translation: Some(Translation {
                d: estimate(4.0),
                axes: [4.0; 3].map(estimate),
                window: [1.0, 10.0],
                check: WindowCheck::Confirmed,
                start_doubled: None,
            }),
            rotation: Some(Rotation {
                d: [0.02; 3].map(estimate),
                d_iso: estimate(0.02),
                tau1: None,
                tau2: Some(estimate(10.0)),
            }),
        };
        let reference = reference();
        let facts = Facts {
            acceptance: Some(0.5),
            ..sample_facts(&reference)
        };
        let report = build(&curves, &facts);
        let rescaled = report.rescaled.unwrap();
        assert_eq!(rescaled.d_t.unwrap().value, 8.0);
        assert_eq!(rescaled.tau[1].unwrap().value, 5.0);
        assert!(rescaled.tau[0].is_none());
        assert_eq!(report.d_t.unwrap().value, 4.0);
        assert_eq!(report.tau[1].unwrap().value, 10.0);
        assert!(report.rms_over_rg.is_none());
    }

    /// The curves that chose the window travel with the report and its CSV.
    #[test]
    fn report_carries_the_window_curves() {
        let reference = reference();
        let curves = Curves {
            lags: sample_lags(),
            translation: None,
            rotation: None,
        };
        let report = build(&curves, &sample_facts(&reference));
        assert_eq!(report.d_eff, vec![Some(10.0); 2]);
        assert_eq!(report.msd_slope, vec![Some(1.0); 2]);
        let csv = report.to_csv();
        assert!(
            csv.contains("lag_ns,msd_A2,d_eff_A2_per_ns,msd_slope,c1,c2,trace_q\n0.1,6,10,1,"),
            "{csv}"
        );
    }

    /// A one-bead body has no size to compare the MSD with.
    #[test]
    fn a_point_body_has_no_msd_ratio() {
        let mut record = sample_record();
        assert!(record.report.rms_over_rg.is_some_and(f64::is_finite));
        let reference = record.report.reference.clone();
        let facts = Facts {
            radius_of_gyration: 0.0,
            ..sample_facts(&reference)
        };
        let curves = Curves {
            lags: sample_lags(),
            translation: None,
            rotation: None,
        };
        record.report = build(&curves, &facts);
        assert!(record.report.rms_over_rg.is_none());
    }
}
