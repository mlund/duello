//! Reads a saved two-body scan, for commands that need only the scan and
//! the inputs that made it.

use anyhow::{Context, Result};
use duello::archive::{ScanArchive, Session};
use duello::bundle::Bundle;
use std::path::Path;

/// The scan and its session; any many-body results are left out.
pub fn load_scan(path: &Path) -> Result<(ScanArchive, Session)> {
    let bytes =
        std::fs::read(path).with_context(|| format!("Could not open {}", path.display()))?;
    let bundle = Bundle::from_zip(&bytes)?;
    let scan = bundle
        .scan
        .with_context(|| format!("{} holds no two-body scan", path.display()))?;
    Ok((scan, bundle.session))
}
