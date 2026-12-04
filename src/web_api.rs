//! High-level API for running scans from in-memory PDB data.
//!
//! Hides faunus internals so that external crates (duello-web) don't need
//! to depend on faunus types directly.

pub use crate::archive::{CgBody, ScanArchive, ScanBackend, ScanSettings};
use crate::backend::grid::GridBackend;
pub use crate::backend::grid::GridSpec;
pub use crate::backend::AsyncEnergyBackend;
use crate::backend::GpuBackend;
use crate::energy::SplinedPotentials;
use crate::icoscan::{compute_scan_async, ScanParams, ScanResult};
pub use crate::icoscan::{OnProgress, ScanProgress};
pub use crate::report::PmfPoint;
use crate::system::{CgOptions, PairSpec, PairSystem, Source};
use faunus::interatomic::coulomb::{DebyeLength as _, Medium, Salt};
use faunus::interatomic::twobody::SplineConfig;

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
}

/// A web scan's result is the exportable archive itself, so what the UI shows
/// and what it exports can't drift apart.
pub type WebScanResult = ScanArchive;

/// A finished energy scan, and its contact pass if requested. The caller
/// paces the pass with [`step`](Self::step), so a browser stays responsive
/// and Stop works throughout.
pub struct WebScan {
    archive: WebScanResult,
    contact: Option<crate::contact::ContactPass>,
}

impl WebScan {
    /// Tabulates more contact poses: poses done and in all, or None once
    /// there are none left. Awaiting a GPU step yields to the browser.
    ///
    /// # Errors
    /// If the GPU fails.
    pub async fn step(&mut self) -> anyhow::Result<Option<(usize, usize)>> {
        let Some(pass) = &mut self.contact else {
            return Ok(None);
        };
        Ok(pass.step().await?.then(|| pass.progress()))
    }

    /// The archive, with the contact table once [`step`](Self::step) is done.
    ///
    /// # Errors
    /// If the contact pass is unfinished.
    pub fn finish(self) -> anyhow::Result<WebScanResult> {
        let mut archive = self.archive;
        if let Some(pass) = self.contact {
            archive.finish_contact(pass)?;
        }
        Ok(archive)
    }
}

struct PreparedScan {
    sr_splines: SplinedPotentials,
    system: PairSystem,
    medium: Medium,
    /// The request's, with R_min settled: an auto one needs the bodies.
    settings: ScanSettings,
    contact: Option<(
        crate::contact::ContactSurface,
        crate::contact::ContactSettings,
    )>,
}

fn prepare_scan(req: &WebScanRequest) -> anyhow::Result<PreparedScan> {
    let settings = &req.settings;
    if settings.homo_dimer {
        log::info!("Homo-dimer: reusing molecule 1 coarse-graining for molecule 2");
    }
    log::info!("Coarse-graining...");
    let medium = Medium::salt_water(
        settings.temperature,
        Salt::SodiumChloride,
        settings.ionic_strength,
    );
    let mut system = PairSystem::load(PairSpec {
        a: Source::PdbBytes(&req.mol1_pdb),
        b: (!settings.homo_dimer).then_some(Source::PdbBytes(&req.mol2_pdb)),
        top: None,
        chains: req.chains.each_ref().map(Vec::as_slice),
        cg: CgOptions {
            ph: settings.ph,
            model: settings.model.clone(),
            single_bead: settings.single_bead,
            ..Default::default()
        },
        medium: &medium,
    })?;
    // Applied here so every backend either honours the cutoff or refuses it.
    system.pair_matrix = system
        .pair_matrix
        .with_coulomb_cutoff(settings.coulomb_cutoff)?;

    let spline_config = SplineConfig {
        n_points: settings.grid_size,
        grid_type: faunus::interatomic::twobody::GridType::PowerLaw2,
        ..Default::default()
    };
    let sr_splines = system.pair_matrix.create_sr_splines(spline_config)?;

    let rmin = crate::steric::resolve_rmin(
        (!settings.rmin_auto).then_some(settings.rmin),
        [&system.ref_a, &system.ref_b],
        settings.dr,
        settings.rmax,
    )?;
    // The contact pass runs after the scan, so its inputs are checked now.
    let contact = (req.contact.as_ref())
        .map(|settings| {
            let kinds = system.topology.atomkinds();
            let surface =
                crate::contact::ContactSurface::new(&system.ref_a, &system.ref_b, kinds, settings);
            anyhow::Ok((surface?, settings.clone()))
        })
        .transpose()?;
    Ok(PreparedScan {
        sr_splines,
        system,
        medium,
        settings: ScanSettings {
            rmin,
            ..settings.clone()
        },
        contact,
    })
}

fn build_scan_params(prep: &PreparedScan) -> ScanParams {
    let settings = &prep.settings;
    ScanParams {
        rmin: settings.rmin,
        rmax: settings.rmax,
        dr: settings.dr,
        temperature: settings.temperature,
        charges: [
            prep.system.ref_a.net_charge(),
            prep.system.ref_b.net_charge(),
        ],
        dipole_moments: [
            prep.system.ref_a.dipole_moment().norm(),
            prep.system.ref_b.dipole_moment().norm(),
        ],
        kappa: prep.medium.debye_length().map(|dl| 1.0 / dl),
        permittivity: prep.medium.permittivity(),
        max_n_div: settings.max_ndiv,
        gradient_threshold: settings.gradient_threshold,
        subdivision: settings.subdivision,
        homo_dimer: settings.homo_dimer,
        reach: prep
            .system
            .pair_matrix
            .reach(&prep.system.ref_a, &prep.system.ref_b),
    }
}

async fn build_result(
    prep: &PreparedScan,
    params: &ScanParams,
    scan: ScanResult,
) -> anyhow::Result<WebScan> {
    let system = &prep.system;
    let topology_yaml = system.generated.as_ref().map(|cg| cg.topology.clone());
    let archive = ScanArchive::from_scan(
        prep.settings.clone(),
        params,
        scan,
        [&system.ref_a, &system.ref_b],
        system.multipoles.clone(),
        system.topology.atomkinds(),
        topology_yaml.unwrap_or_default(),
    )?;
    let contact = match prep.contact.clone() {
        Some((surface, settings)) => Some(archive.contact_pass(surface, settings).await),
        None => None,
    };
    Ok(WebScan { archive, contact })
}

/// Run the complete scan pipeline asynchronously (required for WASM).
pub async fn run_scan_async(
    req: WebScanRequest,
    progress: OnProgress<'_>,
) -> anyhow::Result<WebScan> {
    let prep = prepare_scan(&req)?;
    let (a, b) = (prep.system.ref_a.clone(), prep.system.ref_b.clone());
    let coulomb = prep.system.pair_matrix.coulomb_params();
    if let Some(spec) = req.grid {
        log::info!("Initializing grid backend...");
        let grid =
            GridBackend::try_new_async(a.clone(), b.clone(), &prep.sr_splines, coulomb, spec);
        if let Some(backend) = grid.await {
            return scan_async(&prep, &backend, progress).await;
        }
    }
    log::info!("Initializing GPU backend...");
    let backend = GpuBackend::new_async(a, b, &prep.sr_splines, coulomb).await?;
    scan_async(&prep, &backend, progress).await
}

async fn scan_async(
    prep: &PreparedScan,
    backend: &impl AsyncEnergyBackend,
    progress: OnProgress<'_>,
) -> anyhow::Result<WebScan> {
    let scan_params = build_scan_params(prep);
    log::info!("Running 6D scan (async)...");
    let scan_result = compute_scan_async(&scan_params, backend, progress).await?;
    build_result(prep, &scan_params, scan_result).await
}

/// Run the complete scan pipeline from PDB bytes to PMF results.
///
/// This is the primary entry point for the native desktop UI.
#[cfg(not(target_arch = "wasm32"))]
pub fn run_scan(req: WebScanRequest, progress: OnProgress) -> anyhow::Result<WebScan> {
    // Both GPU backends batch, so the async path does the same work; sharing
    // it keeps backend selection in one place.
    pollster::block_on(run_scan_async(req, progress))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::backend::EnergyBackend;
    use crate::icoscan::compute_scan;
    use crate::Subdivision;

    /// Synchronous scan with any backend, so CPU tests need no GPU.
    fn scan_sync(
        prep: &PreparedScan,
        backend: &(impl EnergyBackend + Sync),
        progress: OnProgress,
    ) -> anyhow::Result<WebScan> {
        let scan_params = build_scan_params(prep);
        let scan_result = compute_scan(&scan_params, backend, progress)?;
        pollster::block_on(build_result(prep, &scan_params, scan_result))
    }

    /// One chain A; see [`pdb_chains`].
    fn pdb(residues: &[&str]) -> Vec<u8> {
        pdb_chains(&[("A", residues)])
    }

    /// Chain A: ALA GLY SER; chain B: ALA GLY.
    pub(crate) fn two_chains() -> Vec<u8> {
        pdb_chains(&[("A", &["ALA", "GLY", "SER"]), ("B", &["ALA", "GLY"])])
    }

    /// Fixed-column PDB with backbone + CB per residue; residues are spaced along x,
    /// chains along z so they don't overlap.
    fn pdb_chains(chains: &[(&str, &[&str])]) -> Vec<u8> {
        let atoms = [
            ("N", -1.2),
            ("CA", 0.0),
            ("C", 1.2),
            ("O", 1.8),
            ("CB", 0.4),
        ];
        let mut out = String::new();
        let mut serial = 1;
        for (c, (chain, residues)) in chains.iter().enumerate() {
            for (i, res) in residues.iter().enumerate() {
                for (name, dx) in atoms {
                    let (x, y) = (3.8 * i as f64 + dx, if name == "CB" { 1.5 } else { 0.0 });
                    let element = &name[..1];
                    out += &format!(
                        "ATOM  {serial:>5}  {name:<3} {res:>3} {chain}{seq:>4}    {x:>8.3}{y:>8.3}{z:>8.3}  1.00  0.00          {element:>2}\n",
                        seq = i + 1,
                        z = 10.0 * c as f64,
                    );
                    serial += 1;
                }
            }
        }
        out.into_bytes()
    }

    fn request(mol1: &[&str], mol2: &[&str]) -> WebScanRequest {
        WebScanRequest {
            mol1_pdb: pdb(mol1),
            mol2_pdb: pdb(mol2),
            chains: Default::default(),
            grid: None,
            settings: ScanSettings {
                ph: 7.0,
                model: "calvados3".into(),
                single_bead: true,
                rmin: 20.0,
                rmin_auto: false,
                rmax: 24.0,
                dr: 2.0,
                ionic_strength: 0.05,
                temperature: 298.15,
                max_ndiv: 0,
                gradient_threshold: 0.5,
                grid_size: 200,
                homo_dimer: mol1 == mol2,
                subdivision: Subdivision::default(),
                coulomb_cutoff: None,
            },
            contact: None,
        }
    }

    /// Through a saved session, as the web app would reopen it.
    fn reloaded(archive: &ScanArchive) -> ScanArchive {
        let bundle = crate::bundle::Bundle {
            scan: Some(archive.clone()),
            ..Default::default()
        };
        let bytes = bundle.to_zip(&Default::default()).unwrap();
        crate::bundle::Bundle::from_zip(&bytes)
            .unwrap()
            .scan
            .unwrap()
    }

    /// Runs the scan on the CPU so tests need no GPU adapter.
    fn cpu_scan(req: &WebScanRequest) -> ScanArchive {
        let prep = prepare_scan(req).unwrap();
        let energy = prepare_scan(req).unwrap().system;
        let backend =
            crate::backend::cpu::CpuBackend::new(energy.ref_a, energy.ref_b, energy.pair_matrix);
        scan_sync(&prep, &backend, None).unwrap().finish().unwrap()
    }

    // A homodimer's contact pass steps to its end, and the HalfTurn table it
    // fills survives a save.
    #[test]
    fn contact_pass_reports_progress_and_is_saved() {
        let peptide = ["LEU", "LYS", "LEU"];
        let req = WebScanRequest {
            contact: Some(crate::contact::ContactSettings {
                selection: "all".into(),
                ..Default::default()
            }),
            ..request(&peptide, &peptide)
        };
        // Into contact: these short peptides stop touching before 20 Å.
        let req = WebScanRequest {
            settings: ScanSettings {
                rmin_auto: true,
                rmax: 20.0,
                ..req.settings.clone()
            },
            ..req
        };
        let prep = prepare_scan(&req).unwrap();
        let energy = prepare_scan(&req).unwrap().system;
        let backend =
            crate::backend::cpu::CpuBackend::new(energy.ref_a, energy.ref_b, energy.pair_matrix);
        let mut scan = scan_sync(&prep, &backend, None).unwrap();
        let mut last = None;
        while let Some(progress) = pollster::block_on(scan.step()).unwrap() {
            last = Some(progress);
        }
        assert!(last.is_some_and(|(done, total)| done == total), "{last:?}");
        let archive = scan.finish().unwrap();
        let reloaded = reloaded(&archive);
        let cosolute = crate::contact::CosoluteContact::new(0.05, 1.0).unwrap();
        let (_, shifted) = reloaded.thermodynamics(cosolute).unwrap();
        assert!(shifted.b2() < archive.virial.b2(), "contacts must attract");
    }

    /// The web app gets the CLI's default: the grid at 1.0 Å, all chains.
    #[test]
    fn new_request_defaults_to_the_grid() {
        let base = request(&["LYS"], &["LYS"]);
        let req = WebScanRequest::new(base.mol1_pdb, base.mol2_pdb, base.settings);
        assert_eq!(req.grid, Some(GridSpec::default()));
        assert!(req.chains.iter().all(Vec::is_empty));
    }

    /// The web app can ask for the grid backend.
    #[test]
    fn grid_can_be_requested() {
        if crate::backend::test_support::no_gpu() {
            return;
        }
        let peptide = ["LYS", "LYS", "LYS"];
        let spec = GridSpec::default();
        let req = WebScanRequest {
            grid: Some(spec),
            ..request(&peptide, &peptide)
        };
        let archive = run_scan(req, None).unwrap().finish().unwrap(); // wraps run_scan_async
        assert_eq!(archive.backend, ScanBackend::Grid(spec));
    }

    /// The cutoff reaches the backend: the archive records it, no tail is fitted.
    #[test]
    fn a_coulomb_cutoff_scan_is_complete() {
        let peptide = ["LYS", "LYS", "LYS"];
        let mut req = request(&peptide, &peptide);
        req.settings.coulomb_cutoff = Some(10.0);
        req.settings.rmax = 60.0;
        let archive = reloaded(&cpu_scan(&req));
        assert_eq!(archive.settings.coulomb_cutoff, Some(10.0));
        assert!(archive.table.metadata.unwrap().tail_terms.is_empty());
    }

    /// Grid scans carry a small bias, so a session must say what filled it.
    #[test]
    fn archive_records_the_backend() {
        let peptide = ["LYS", "LYS", "LYS"];
        let archive = cpu_scan(&request(&peptide, &peptide));
        assert_eq!(archive.backend, ScanBackend::Reference);
        assert_eq!(reloaded(&archive).backend, ScanBackend::Reference);
    }

    /// A sweep reads each point's moments from its archive.
    #[test]
    fn a_saved_scan_keeps_each_bodys_multipole() {
        let req = request(&["LYS", "LYS", "GLU"], &["ASP", "LYS"]);
        let archive = reloaded(&cpu_scan(&req));
        let [a, b] = archive
            .bodies
            .each_ref()
            .map(|body| body.multipole.clone().unwrap());
        assert_ne!(a, b);
        assert!((a.charge - archive.bodies[0].net_charge()).abs() < 0.01);
    }

    #[test]
    fn scan_result_is_a_self_contained_archive() {
        let peptide = ["LYS", "LYS", "LYS"];
        let mut req = request(&peptide, &peptide);
        req.settings.rmax = 40.0; // the tail fit needs at least five R bins
        let archive = cpu_scan(&req);

        assert!(archive.settings.homo_dimer);
        assert_eq!(archive.settings.ph, 7.0);
        // Single-bead CG adds separate terminal beads (N, O).
        assert_eq!(archive.bodies[0].kinds, ["LYS", "N", "LYS", "LYS", "O"]);
        assert_eq!(archive.bodies[0].positions.len(), 5);

        let meta = archive.table.metadata.as_ref().expect("tail metadata");
        assert_eq!(meta.temperature, Some(298.15));
        let yukawa = &meta.tail_terms[0];
        let z = archive.net_charges().0;
        approx::assert_relative_eq!(yukawa.coefficient, z * z, max_relative = 1e-9);
        // Debye length at 50 mM NaCl, 298.15 K is about 13.6 Å.
        approx::assert_relative_eq!(yukawa.kappa, 1.0 / 13.6, max_relative = 0.02);

        let restored = reloaded(&archive);
        assert_eq!(restored.bodies, archive.bodies);
    }

    #[test]
    fn scan_uses_and_records_the_requested_subdivision() {
        let peptide = ["LYS", "LYS", "LYS"];
        let mut req = request(&peptide, &peptide);
        req.settings.rmax = 40.0;
        let geodesic = cpu_scan(&req);
        assert_eq!(
            geodesic.table.levels[0].subdivision(),
            Subdivision::Geodesic
        );
        req.settings.subdivision = Subdivision::Lattice;
        let archive = cpu_scan(&req);
        let restored = reloaded(&archive);
        assert_eq!(restored.settings.subdivision, Subdivision::Lattice);
        // The table must really be built on the lattice, not just labelled so.
        let level = &restored.table.levels[0];
        assert_eq!(level.subdivision(), Subdivision::Lattice);
    }

    #[test]
    fn homo_dimer_reuses_molecule_1() {
        let peptide = ["LEU", "PHE", "LYS", "GLU"];
        let prep = prepare_scan(&request(&peptide, &peptide)).unwrap();
        assert_eq!(prep.system.ref_b.atom_ids, prep.system.ref_a.atom_ids);
        assert_eq!(prep.system.ref_b.pos, prep.system.ref_a.pos);
    }

    /// Molecule 2 has ALA, absent from molecule 1; both must index one kind table
    /// with B's beads resolving to their own kinds (gh #39).
    #[test]
    fn hetero_dimer_shares_kind_table() {
        let prep = prepare_scan(&request(&["LEU", "LYS"], &["ALA", "LYS"])).unwrap();
        let kinds = prep.system.topology.atomkinds();
        let names: Vec<_> = prep
            .system
            .ref_b
            .atom_ids
            .iter()
            .map(|&id| kinds[id].name())
            .collect();
        assert!(names.contains(&"ALA"), "{names:?}");
        assert!(!names.contains(&"LEU"), "{names:?}");
    }

    /// The built-in bounded models scan, and their splines stop at the model's range.
    #[test]
    fn built_in_models_spline_to_their_range() {
        use cgkitten::forcefield::MODEL_RANGE;
        use faunus::interatomic::twobody::IsotropicTwobodyEnergy;
        use faunus::topology::FindByName;
        for model in ["kimhummer", "pasquier"] {
            let mut req = request(&["LEU", "LYS"], &["ALA", "LYS"]);
            req.settings.model = model.into();
            let prep = prepare_scan(&req).unwrap_or_else(|e| panic!("{model}: {e:#}"));
            let kinds = prep.system.topology.atomkinds();
            let id = |name| kinds.find_name(name).unwrap().id();
            let u = prep.sr_splines.get(id("LEU"), id("ALA"));
            assert_ne!(u.isotropic_twobody_energy(36.0), 0.0, "{model}");
            let beyond = (MODEL_RANGE + 0.1).powi(2);
            assert_eq!(u.isotropic_twobody_energy(beyond), 0.0, "{model}");
        }
    }

    /// Kim-Hummer lists pairs explicitly, so a kind only B has (ALA) must still meet
    /// A's kinds in the pair table, or that contact would cost nothing.
    #[test]
    fn hetero_dimer_cross_pairs_interact() {
        use faunus::interatomic::twobody::IsotropicTwobodyEnergy;
        use faunus::topology::FindByName;
        let mut req = request(&["LEU", "LYS"], &["ALA", "LYS"]);
        req.settings.model = "kimhummer".into();
        let prep = prepare_scan(&req).unwrap();
        let kinds = prep.system.topology.atomkinds();
        let id = |name| kinds.find_name(name).unwrap().id();
        let u = prep.sr_splines.get(id("LEU"), id("ALA"));
        assert!(u.isotropic_twobody_energy(36.0) != 0.0);
    }
}
