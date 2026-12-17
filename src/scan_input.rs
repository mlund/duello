//! Reads a saved two-body scan, for commands that need only the scan and
//! the inputs that made it.

use crate::contact_args::ContactArgs;
use anyhow::{ensure, Context, Result};
use duello::archive::{ScanArchive, Session};
use duello::bundle::Bundle;
use duello::Table6DAdaptive;
use std::borrow::Cow;
use std::path::Path;

/// The scan and its session, streamed from the file: many-body results
/// and trajectories are skipped, not read.
pub fn load_scan(path: &Path) -> Result<(ScanArchive, Session)> {
    let file =
        std::fs::File::open(path).with_context(|| format!("Could not open {}", path.display()))?;
    let (session, scan) = Bundle::scan_from(std::io::BufReader::new(file))?;
    let scan = scan.with_context(|| format!("{} holds no two-body scan", path.display()))?;
    Ok((scan, session))
}

/// A 6D table and the temperature (K) to analyse it at: from a `.zip`
/// session the scan's, with the flags' term or else the session's; from
/// a plain `.bin`/`.bin.gz`, `temperature` or 298.15 K.
///
/// # Errors
/// If `temperature` differs from a scan's, whose table and term were made
/// at that T; or a term is given for a plain table, which has no contact areas.
pub fn load_table(
    path: &Path,
    temperature: Option<f64>,
    contact: &ContactArgs,
) -> Result<(Table6DAdaptive<f32>, f64)> {
    info!("Loading table from {}", path.display());
    if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("zip"))
    {
        return scan_table(path, temperature, contact);
    }
    ensure!(
        contact.given()?.is_none(),
        "the contact term needs a session (.duello.zip) with a scan --contact; {} is a plain table",
        path.display()
    );
    let table = Table6DAdaptive::<f32>::load(path)?;
    Ok((table, temperature.unwrap_or(298.15)))
}

fn scan_table(
    path: &Path,
    temperature: Option<f64>,
    contact: &ContactArgs,
) -> Result<(Table6DAdaptive<f32>, f64)> {
    let (scan, session) = load_scan(path)?;
    let scan_t = scan.settings.temperature;
    ensure!(
        temperature.is_none_or(|t| (t - scan_t).abs() <= 1e-9 * scan_t),
        "temperature {} K differs from the scan's {scan_t} K; omit -T to use it",
        temperature.unwrap_or_default()
    );
    let cosolute = contact.resolve(&scan, session.contact)?;
    // Without a term, move the stored table rather than copy it.
    let merged = match scan.table_with(cosolute)? {
        Cow::Owned(table) => Some(table),
        Cow::Borrowed(_) => None,
    };
    Ok((merged.unwrap_or(scan.table), scan_t))
}
