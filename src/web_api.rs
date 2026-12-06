//! High-level API for running scans from in-memory PDB data.
//!
//! Hides faunus internals so that external crates (duello-web) don't need
//! to depend on faunus types directly.

pub use crate::archive::{CgBody, ScanArchive, ScanBackend, ScanSettings};
pub use crate::backend::grid::GridSpec;
pub use crate::backend::AsyncEnergyBackend;
pub use crate::icoscan::{OnProgress, ScanProgress};
/// A finished energy scan, and its contact pass if requested.
pub use crate::pair_scan::ContactSteps as WebScan;
use crate::pair_scan::{self, Engine, PairScan, PairScanRequest};
pub use crate::report::PmfPoint;
use crate::system::Source;
use std::ops::ControlFlow;

/// Parameters for a web-initiated scan (no file paths). The settings are the
/// same type the archive records, so nothing needs copying field by field.
pub struct WebScanRequest {
    pub mol1_pdb: Vec<u8>,
    pub mol2_pdb: Vec<u8>,
    /// Chain IDs each molecule keeps; empty keeps all.
    pub chains: [Vec<String>; 2],
    /// `Some` scans with the grid backend (faster; B₂ within a few percent);
    /// `None` with the exact GPU pair kernel.
    pub grid: Option<GridSpec>,
    pub settings: ScanSettings,
    /// `Some` adds a second pass tabulating cosolute contact areas.
    pub contact: Option<crate::contact::ContactSettings>,
}

impl WebScanRequest {
    /// All chains, and the grid at its default spacing, as `duello scan` uses.
    pub fn new(mol1_pdb: Vec<u8>, mol2_pdb: Vec<u8>, settings: ScanSettings) -> Self {
        Self {
            mol1_pdb,
            mol2_pdb,
            chains: Default::default(),
            grid: Some(GridSpec::default()),
            settings,
            contact: None,
        }
    }

    const fn engine(&self) -> Engine {
        match self.grid {
            Some(spec) => Engine::Auto(spec),
            None => Engine::Gpu,
        }
    }
}

/// A web scan's result is the exportable archive itself, so what the UI shows
/// and what it exports can't drift apart.
pub type WebScanResult = ScanArchive;

/// Run the complete scan pipeline asynchronously (required for WASM).
pub async fn run_scan_async(
    req: WebScanRequest,
    progress: OnProgress<'_>,
) -> anyhow::Result<WebScan> {
    let engine = req.engine();
    let WebScanRequest {
        mol1_pdb,
        mol2_pdb,
        chains,
        settings,
        contact,
        ..
    } = req;
    let scan = PairScan::prepare(PairScanRequest {
        molecules: [Source::PdbBytes(&mol1_pdb), Source::PdbBytes(&mol2_pdb)],
        chains: chains.each_ref().map(Vec::as_slice),
        settings,
        extras: Default::default(),
        contact,
    })?;
    let energies = |p| match (p, progress) {
        (pair_scan::ScanProgress::Energies(p), Some(report)) => report(p),
        _ => ControlFlow::Continue(()),
    };
    scan.run_async(engine, Some(&energies)).await
}

/// Run the complete scan pipeline from PDB bytes to PMF results.
///
/// This is the primary entry point for the native desktop UI.
#[cfg(not(target_arch = "wasm32"))]
pub fn run_scan(req: WebScanRequest, progress: OnProgress) -> anyhow::Result<WebScan> {
    pollster::block_on(run_scan_async(req, progress))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The web app gets the CLI's default, the grid, and the exact kernel
    /// when it turns the grid off.
    #[test]
    fn the_grid_choice_maps_to_an_engine() {
        let req = WebScanRequest::new(vec![], vec![], crate::pair_scan::tests::settings());
        assert_eq!(req.engine(), Engine::Auto(GridSpec::default()));
        assert!(req.chains.iter().all(Vec::is_empty));
        let exact = WebScanRequest { grid: None, ..req };
        assert_eq!(exact.engine(), Engine::Gpu);
    }

    /// Progress reaches the web callback per bin, and Stop works through it.
    #[test]
    fn run_scan_reports_progress_and_stops() {
        let peptide = crate::test_support::pdb(&["LYS", "GLU"]);
        let settings = crate::pair_scan::tests::settings;
        let req = || WebScanRequest::new(peptide.clone(), peptide.clone(), settings());
        let bins = std::cell::Cell::new(0);
        let count = |p: ScanProgress| {
            bins.set(p.done);
            ControlFlow::Continue(())
        };
        let archive = run_scan(req(), Some(&count)).unwrap().finish().unwrap();
        assert_eq!(bins.get(), archive.table.n_r);
        let stop = |_| ControlFlow::Break(());
        let Err(err) = run_scan(req(), Some(&stop)) else {
            panic!("Stop should cancel");
        };
        assert_eq!(err.to_string(), "Scan cancelled");
    }
}
