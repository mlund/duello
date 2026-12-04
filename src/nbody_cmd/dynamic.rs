//! `duello nbody --dynamic`: equilibrate on the CPU as usual, then Dynamic
//! MC on the GPU through the same facade the web tool uses.

use anyhow::{bail, Context, Result};
use duello::archive::{ScanArchive, Session, StructureFile};
use duello::dmc::{
    self, DynamicRecord, DynamicReport, DynamicRun, DynamicSpec, Estimate, Gpu, Phase, WindowCheck,
};
use duello::nbody::{NBodyRun, Stage};
use std::path::{Path, PathBuf};

#[derive(clap::Args)]
pub struct DynamicArgs {
    /// After equilibration, run Dynamic MC on the GPU for self-diffusion
    /// instead of equilibrium production; writes PREFIX.diffusion.csv,
    /// PREFIX.dynamics.json and PREFIX.dynamics.traj
    #[arg(long)]
    dynamic: bool,
    /// Dynamics before observing (ns), so copies of one start decorrelate
    #[arg(long, default_value = "50", requires = "dynamic")]
    burn_in: f64,
    /// Dynamics observed (ns)
    #[arg(long, default_value = "500", requires = "dynamic")]
    dynamic_production: f64,
    /// Time between dynamic frames (ns), rounded to whole sweeps
    #[arg(long, default_value = "0.1", requires = "dynamic")]
    dynamic_frame_interval: f64,
    /// Time step δt (ps) [default: 0.5 Å translation steps, less if
    /// rotation needs it]
    #[arg(long, requires = "dynamic")]
    time_step: Option<f64>,
    /// Solvent viscosity (mPa·s) [default: water at the scan's temperature]
    #[arg(long, requires = "dynamic")]
    viscosity: Option<f64>,
    /// D_t (Å²/ns) and D_r (1/ns) at infinite dilution, instead of
    /// hydrodynamics on the structure
    #[arg(long, value_delimiter = ',', num_args = 2, value_names = ["DT", "DR"], requires = "dynamic")]
    diffusion: Option<Vec<f64>>,
    /// Independent dynamic copies, one GPU workgroup each
    #[arg(long, default_value_t = DynamicSpec::default().copies, requires = "dynamic")]
    dynamic_copies: usize,
    /// PDB or mmCIF for hydrodynamics [default: the session's scanned structure]
    #[arg(long, requires = "dynamic")]
    structure: Option<PathBuf>,
    /// Chains of --structure to keep, comma-separated [default: all]
    #[arg(long, value_delimiter = ',', requires = "structure")]
    chains: Vec<String>,
    /// Refuse dynamics if equilibration hit its sweep cap
    #[arg(long, requires = "dynamic")]
    require_equilibrated: bool,
}

impl DynamicArgs {
    pub fn enabled(&self) -> bool {
        self.dynamic
    }

    /// The CLI's units (ps, mPa·s) to the facade's (ns, Pa·s).
    fn spec(&self, seed: u64, contact: duello::contact::CosoluteContact) -> DynamicSpec {
        DynamicSpec {
            copies: self.dynamic_copies,
            burn_in: self.burn_in,
            production: self.dynamic_production,
            frame_interval: self.dynamic_frame_interval,
            time_step: self.time_step.map(|ps| ps / 1000.0),
            viscosity: self.viscosity.map(|mpa_s| mpa_s / 1000.0),
            diffusion: self.diffusion.as_deref().map(|d| [d[0], d[1]]),
            seed,
            record_trajectory: true,
            contact,
            ..DynamicSpec::default()
        }
    }

    fn structure_flag(&self) -> Result<Option<StructureFile>> {
        let Some(path) = &self.structure else {
            return Ok(None);
        };
        Ok(Some(StructureFile {
            name: path
                .file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into()),
            contents: std::fs::read(path).with_context(|| path.display().to_string())?,
            chains: self.chains.clone(),
        }))
    }
}

/// `--structure` first, else the session's scanned structure with its
/// saved chains, else none (then only `--diffusion` works).
fn structure(flag: Option<StructureFile>, session: &Session) -> Option<StructureFile> {
    flag.or_else(|| {
        let [first, _] = session.scanned?;
        session.structures.get(first).cloned()
    })
}

/// A run at the sweep cap goes on (`log_equilibration` warns), and says so
/// in its results, unless `require` makes it an error.
fn check_equilibrated(equilibrated: bool, require: bool) -> Result<()> {
    if require && !equilibrated {
        bail!("not equilibrated at the sweep cap (--require-equilibrated)");
    }
    Ok(())
}

/// Equilibrates `run`, then runs dynamics from its frames and writes the results.
pub fn run(
    args: &DynamicArgs,
    session: &Session,
    archive: &ScanArchive,
    run: &mut NBodyRun,
    (seed, contact): (u64, duello::contact::CosoluteContact),
    output: &Path,
) -> Result<()> {
    let equilibrated = equilibrate(run)?;
    check_equilibrated(equilibrated, args.require_equilibrated)?;
    let spec = args.spec(seed, contact);
    let file = structure(args.structure_flag()?, session);
    let reference = dmc::reference(archive, file.as_ref(), &spec)?;
    log::info!(
        "D_t = {:.3} Å²/ns, D_r = {:.4} /ns ({}); δt = {:.2} ps",
        reference.d_t,
        reference.d_r,
        reference.model,
        reference.time_step * 1000.0
    );
    let gpu = pollster::block_on(Gpu::request())?;
    let frames = run.frames();
    let start = DynamicRun::start(
        archive,
        reference,
        &frames,
        equilibrated,
        spec.clone(),
        &gpu,
    );
    let mut dynamics = pollster::block_on(start)?;
    drive(&mut dynamics)?;
    if let Some([t, r]) = dynamics.step_clock() {
        // Validation diagnostic: where it departs from the acceptance, the
        // rescaled clock's assumption fails (Stage 6).
        log::info!("Accepted step variance / proposed: translation {t:.4}, rotation {r:.4}");
    }
    let record = DynamicRecord {
        spec,
        report: dynamics.report(),
    };
    write(output, &record, dynamics.trajectory())?;
    summarise(&record);
    Ok(())
}

/// Steps the equilibrium run until production would begin.
fn equilibrate(run: &mut NBodyRun) -> Result<bool> {
    loop {
        if let Stage::Production { equilibrated } = run.step(10)?.stage {
            super::log_equilibration(equilibrated, run.stats().steps);
            return Ok(equilibrated);
        }
    }
}

/// Sweeps per `step`: enough to keep the GPU's queue full.
const STEP_SWEEPS: u64 = 1000;

/// Steps, then blocks until the queued dispatches have run; each is under
/// 0.1 s, so the GPU idles only briefly while the next ones are queued.
fn drive(run: &mut DynamicRun) -> Result<()> {
    let mut phase = Phase::BurnIn;
    loop {
        let progress = run.step(STEP_SWEEPS)?;
        if progress.phase != phase {
            phase = progress.phase;
            log::info!("{phase:?} at {:.1} ns", progress.time);
        }
        if phase == Phase::Done {
            return Ok(());
        }
        run.wait()?;
    }
}

fn write(output: &Path, record: &DynamicRecord, trajectory: Option<&[u8]>) -> Result<()> {
    std::fs::write(
        super::with_suffix(output, ".diffusion.csv"),
        record.report.to_csv(),
    )?;
    let json = serde_json::to_vec_pretty(record)?;
    std::fs::write(super::with_suffix(output, ".dynamics.json"), json)?;
    if let Some(bytes) = trajectory {
        std::fs::write(super::with_suffix(output, ".dynamics.traj"), bytes)?;
    }
    if record.report.trajectory_truncated {
        log::warn!("Dynamic trajectory reached its size cap; later frames are not recorded");
    }
    Ok(())
}

/// D/D₀ and τ/τ⁰ on the proposal clock; the acceptance-rescaled clock on
/// its own, labelled line.
fn summarise(record: &DynamicRecord) {
    let report = &record.report;
    let view = &report.experimental;
    let shown = |e: Option<Estimate>| e.map_or("n/a".into(), |e| show(e, 1.0));
    let tau1_ratio = report.tau[0].map(|t| show(t, 2.0 * report.reference.d_r));
    println!("Dynamic MC, proposal clock:");
    println!("  D_t/D₀   = {}", shown(view.d_self_ratio));
    println!("  τ₁/τ₁⁰  = {}", tau1_ratio.unwrap_or("n/a".into()));
    println!("  τ₂/τ₂⁰  = {}", shown(view.tau_c_ratio));
    if let Some(a) = report.acceptance {
        println!("  acceptance = {a:.3}");
    }
    window(report);
    if let Some(r) = &report.rescaled {
        let ratio = |e: Option<Estimate>, unit: f64| e.map_or("n/a".into(), |e| show(e, unit));
        println!(
            "Sensitivity check, heuristic acceptance-rescaled clock (Δt = A·δt): D_t/D₀ = {}, τ₂/τ₂⁰ = {}",
            ratio(r.d_t, 1.0 / report.reference.d_t),
            ratio(r.tau[1], 6.0 * report.reference.d_r)
        );
    }
}

/// The Einstein window, and a warning unless doubling its start confirmed it.
fn window(report: &DynamicReport) {
    let (Some([from, to]), Some(check)) = (report.fit_window, report.window_check) else {
        return;
    };
    println!("  fit window = {from:.3}–{to:.3} ns ({check})");
    if let Some(d) = report.window_start_doubled {
        println!(
            "  D_t/D₀ from twice its start = {}",
            show(d, 1.0 / report.reference.d_t)
        );
    }
    match check {
        WindowCheck::Confirmed => {}
        WindowCheck::Unconfirmed => log::warn!(
            "D_t moves when the fit window's start doubles, or too few lags or copies to tell; run longer"
        ),
        WindowCheck::NoPlateau => log::warn!(
            "D_eff is not flat over two doublings of the fitted lags, so D_t may not be long-time; run longer"
        ),
    }
}

/// `e` times `unit`, with its interval when there is one.
fn show(e: Estimate, unit: f64) -> String {
    match e.ci95 {
        Some([lo, hi]) => format!("{:.3} [{:.3}, {:.3}]", e.value * unit, lo * unit, hi * unit),
        None => format!("{:.3}", e.value * unit),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(name: &str, chains: &[&str]) -> StructureFile {
        StructureFile {
            name: name.into(),
            contents: name.as_bytes().to_vec(),
            chains: chains.iter().map(|c| c.to_string()).collect(),
        }
    }

    /// Scanned as the pair (1, 0): the first body is structure 1, chain B.
    fn session() -> Session {
        Session {
            structures: vec![file("other.pdb", &[]), file("scanned.cif", &["B"])],
            scanned: Some([1, 0]),
            ..Session::default()
        }
    }

    #[test]
    fn the_structure_flag_beats_the_session() {
        let flag = file("given.pdb", &["A"]);
        assert_eq!(structure(Some(flag.clone()), &session()), Some(flag));
    }

    #[test]
    fn the_session_gives_its_scanned_structure_with_its_chains() {
        assert_eq!(
            structure(None, &session()),
            Some(file("scanned.cif", &["B"]))
        );
    }

    #[test]
    fn without_flag_or_session_structure_there_is_none() {
        assert_eq!(structure(None, &Session::default()), None);
    }

    /// A run that hit the sweep cap proceeds unless told not to.
    #[test]
    fn capped_equilibration_warns_or_refuses() {
        assert!(check_equilibrated(true, true).is_ok());
        assert!(check_equilibrated(false, false).is_ok());
        let error = check_equilibrated(false, true).unwrap_err().to_string();
        assert!(error.contains("not equilibrated"), "{error}");
    }
}
