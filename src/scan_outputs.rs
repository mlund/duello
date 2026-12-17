//! Runs `duello scan` and writes its files, most valuable first; also the
//! scan writers `export` shares.

use anyhow::Result;
use duello::archive::{ScanArchive, Session};
use duello::pair_scan::{Engine, PairScan, ScanOutput, ScanProgress};
use duello::Table6DAdaptive;
use indicatif::ProgressBar;
use std::cell::OnceCell;
use std::ops::ControlFlow;
use std::path::Path;

/// Where each output goes; `None` skips it.
pub struct Paths<'a> {
    pub pmf: &'a Path,
    pub table: Option<&'a Path>,
    pub session: Option<&'a Path>,
    pub trajectory: Option<&'a Path>,
}

/// The table and PMF are written before the contact pass, so a GPU failure
/// there doesn't lose a long energy scan.
pub fn run(scan: &PairScan, engine: Engine, paths: &Paths) -> Result<()> {
    let energies = scan.run_energies(engine, None)?;
    write_energies(energies.output(), paths)?;
    let output = with_contact_bar(|progress| energies.complete(Some(progress)))?;
    if let Some(path) = paths.session {
        save_scan(&output.archive, &Default::default(), path)?;
    }
    // Last: the trajectory can run to tens of GB, and losing the primary
    // results to a full disk would waste the whole scan.
    if let Some(path) = paths.trajectory {
        output.write_trajectory(path)?;
    }
    Ok(())
}

/// The energy pass draws its own bar; the contact pass, if any, gets this one.
fn with_contact_bar<T>(f: impl FnOnce(&dyn Fn(ScanProgress) -> ControlFlow<()>) -> T) -> T {
    let bar = OnceCell::new();
    let progress = |p| {
        if let ScanProgress::Contacts { done, total } = p {
            let bar = bar.get_or_init(|| ProgressBar::new(0).with_message("contact areas"));
            bar.set_length(total as u64);
            bar.set_position(done as u64);
        }
        ControlFlow::Continue(())
    };
    let result = f(&progress);
    if let Some(bar) = bar.get() {
        bar.finish_and_clear();
    }
    result
}

fn write_energies(scan: &ScanOutput, paths: &Paths) -> Result<()> {
    let archive = &scan.archive;
    if let Some(path) = paths.table {
        save_table(&archive.table, path)?;
    }
    let [a, b] = &scan.bodies;
    let settings = &archive.settings;
    duello::report::report_pmf(
        &scan.samples,
        [a, b],
        settings.homo_dimer,
        settings.temperature,
        paths.pmf,
    )
}

/// A plain table, as Faunus and `diffusion` read it.
pub fn save_table(table: &Table6DAdaptive<f32>, path: &Path) -> Result<()> {
    info!("Saving adaptive 6D table to {}", path.display());
    table.save(path)
}

/// `scan` with `session`'s inputs and no many-body results.
pub fn save_scan(scan: &ScanArchive, session: &Session, path: &Path) -> Result<()> {
    info!("Saving scan session to {}", path.display());
    let bundle = duello::bundle::BundleRef {
        session,
        scan: Some(scan),
        run: None,
        trajectory: None,
        dynamics: None,
        dynamic_trajectory: None,
    };
    std::fs::write(path, bundle.to_zip(&Default::default())?)?;
    Ok(())
}
