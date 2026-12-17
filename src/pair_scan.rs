//! The two-body scan from inputs to archive, for every front end.
//!
//! [`PairScan::prepare`] loads and checks everything, so a dry run is just
//! `prepare`; [`PairScan::run`] / [`PairScan::run_async`] then scan with any
//! [`Engine`], as often as wanted.

use crate::archive::{ScanArchive, ScanSettings};
use crate::backend::cpu::CpuBackend;
use crate::backend::grid::{GridBackend, GridSpec};
use crate::backend::{
    AsyncEnergyBackend, EnergyBackend, GpuBackend, PoseParams, ScanBackend, SimdBackend,
};
use crate::contact::{ContactPass, ContactSettings, ContactSurface};
use crate::energy::{CoulombParams, SplinedPotentials};
use crate::icoscan::{self, ScanParams, ScanResult};
use crate::structure::Structure;
use crate::system::{CgOptions, PairSpec, PairSystem, Source};
use crate::{Sample, Vector3};
use cgkitten::forcefield::HydrophobicScaling;
use cgkitten::residue::PkaOverrides;
use faunus::interatomic::coulomb::permittivity::Permittivity;
use faunus::interatomic::coulomb::{DebyeLength as _, Medium, Salt};
use faunus::interatomic::twobody::{GridTrim, GridType, SplineConfig};
use faunus::topology::AtomKind;
use std::ops::ControlFlow;
use std::path::Path;

/// What the archive records as the model when a topology file, not
/// coarse-graining, defined the system.
const CUSTOM_TOPOLOGY: &str = "custom topology";

/// Everything a two-body scan needs.
pub struct PairScanRequest<'a> {
    pub molecules: [Source<'a>; 2],
    /// Chain IDs each molecule keeps; empty keeps all.
    pub chains: [&'a [String]; 2],
    /// The archive's record of the scan. `homo_dimer`, `rmin` (if
    /// `rmin_auto`) and `model` (with a topology file) are resolved by
    /// [`PairScan::prepare`].
    pub settings: ScanSettings,
    pub extras: ScanExtras<'a>,
    /// `Some` adds a second pass tabulating cosolute contact areas.
    pub contact: Option<ContactSettings>,
}

/// Inputs the archive doesn't record; the default is what the web app uses.
#[derive(Default)]
pub struct ScanExtras<'a> {
    /// Topology for XYZ input.
    pub topology: Option<&'a Path>,
    /// Relative permittivity instead of salt water's.
    pub fixed_dielectric: Option<f64>,
    pub scale_hydrophobic: HydrophobicScaling,
    pub pka: PkaOverrides,
    pub splines: SplineOptions,
}

/// How short-range pair potentials are splined for the GPU and SIMD engines.
#[derive(Clone, Copy, Debug)]
pub struct SplineOptions {
    pub grid_type: GridType,
    /// If set, cap |U(r_min)| to reduce f32 precision loss; tables then start
    /// where |U| = cap, and pairs inside count as overlaps.
    pub energy_cap: Option<f64>,
}

impl Default for SplineOptions {
    fn default() -> Self {
        Self {
            grid_type: GridType::PowerLaw2,
            energy_cap: None,
        }
    }
}

/// Which energy backend fills the table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Engine {
    /// The grid (if given) on a GPU, else the GPU pair kernel; natively SIMD
    /// without a GPU. Promises a scan where a slower backend works.
    Auto(Option<GridSpec>),
    /// Short-range maps on a GPU: fastest, B₂ within a few percent.
    Grid(GridSpec),
    /// Splined pairs on a GPU.
    Gpu,
    /// Splined pairs on the CPU.
    Simd,
    /// Exact pair potentials on the CPU: slow, for checking the others.
    Reference,
}

/// Progress of [`PairScan::run`]: all energy bins, then the contact pass.
pub enum ScanProgress {
    Energies(icoscan::ScanProgress),
    Contacts { done: usize, total: usize },
}

/// Returning `Break` cancels the scan with the error "Scan cancelled".
pub type OnProgress<'a> = Option<&'a dyn Fn(ScanProgress) -> ControlFlow<()>>;

/// A finished scan: the archive, plus what the CLI writes beside it.
pub struct ScanOutput {
    pub archive: ScanArchive,
    /// Each R and its angular average, for the PMF report.
    pub samples: Vec<(Vector3, Sample)>,
    pub bodies: [Structure; 2],
    pub atom_kinds: Vec<AtomKind>,
}

#[cfg(feature = "cli")]
impl ScanOutput {
    /// Every table pose as an XTC trajectory, with energy and topology sidecars.
    ///
    /// The gzip stream is finished even if writing fails; an unfinished one
    /// leaves the energy sidecar unreadable.
    pub fn write_trajectory(&self, path: &Path) -> anyhow::Result<()> {
        use crate::trajectory::{write_table_poses, write_topology};
        use crate::trajectory::{FileTrajectoryWriter, TrajectoryPaths};
        let (table, settings) = (&self.archive.table, &self.archive.settings);
        let paths = TrajectoryPaths::derive(path);
        let omega_step = icoscan::omega_step(settings.subdivision, settings.max_ndiv);
        let [a, b] = &self.bodies;
        write_topology(&paths, table, omega_step, a, b, &self.atom_kinds)?;
        let mut writer = FileTrajectoryWriter::create(&paths)?;
        let written = write_table_poses(&mut writer, table, omega_step, a, b);
        written.and(writer.finish())
    }
}

/// A loaded, checked scan, ready to run.
pub struct PairScan {
    system: PairSystem,
    medium: Medium,
    settings: ScanSettings,
    /// Built here, not per run: a dry run then catches spline errors too.
    splines: SplinedPotentials,
    topology_yaml: String,
    contact: Option<(ContactSurface, ContactSettings)>,
}

impl PairScan {
    /// Loads both molecules and checks every input, scanning nothing.
    ///
    /// # Errors
    /// Any input error, the R range first: it needs no coarse-graining.
    pub fn prepare(req: PairScanRequest) -> anyhow::Result<Self> {
        let PairScanRequest {
            molecules,
            chains,
            mut settings,
            extras,
            contact,
        } = req;
        // An explicit range fails before coarse-graining, so a dry run is cheap.
        if !settings.rmin_auto {
            crate::steric::ensure_range(settings.rmin, settings.rmax)?;
        }
        settings.homo_dimer = same_molecule(&molecules, chains);
        let medium = medium(&settings, extras.fixed_dielectric);
        let system = load(molecules, chains, &extras, &settings, &medium)?;
        let topology_yaml = topology_yaml(&system, extras.topology)?;
        resolve(&mut settings, &system)?;
        let config = spline_config(settings.grid_size, extras.splines);
        let splines = system.pair_matrix.create_sr_splines(config)?;
        // The contact pass runs after the scan, so its inputs are checked now.
        let contact = contact.map(|c| contact_surface(&system, c)).transpose()?;
        let scan = Self {
            system,
            medium,
            settings,
            splines,
            topology_yaml,
            contact,
        };
        icoscan::validate(&scan.params())?;
        scan.log_summary();
        Ok(scan)
    }

    /// The settings the archive will record, resolved.
    pub const fn settings(&self) -> &ScanSettings {
        &self.settings
    }

    /// Coarse-graining output, for callers that keep it.
    pub const fn generated(&self) -> Option<&cgkitten::CgSystem> {
        self.system.generated.as_ref()
    }

    /// Scans, then runs the contact pass if requested.
    ///
    /// # Errors
    /// If `engine` is unavailable, `on_progress` cancels, or a backend fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn run(&self, engine: Engine, on_progress: OnProgress) -> anyhow::Result<ScanOutput> {
        self.run_energies(engine, on_progress)?
            .complete(on_progress)
    }

    /// The energy pass alone, so its results can be saved before the contact
    /// pass, which can fail on the GPU.
    ///
    /// # Errors
    /// If `engine` is unavailable, `on_progress` cancels, or a backend fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn run_energies(
        &self,
        engine: Engine,
        on_progress: OnProgress,
    ) -> anyhow::Result<ContactSteps> {
        let backend = pollster::block_on(self.backend(engine))?;
        let params = self.params();
        let energies = |p| report(on_progress, ScanProgress::Energies(p));
        let start = std::time::Instant::now();
        let scan = icoscan::compute_scan(&params, &backend, Some(&energies))?;
        let seconds = start.elapsed().as_secs_f64();
        log::info!("Finished computing energies in {seconds:.2}s");
        pollster::block_on(self.contact_steps(&params, scan))
    }

    /// Scans; the caller steps the contact pass, so a browser can yield.
    ///
    /// # Errors
    /// If `engine` is unavailable, `on_progress` cancels, or a backend fails.
    pub async fn run_async(
        &self,
        engine: Engine,
        on_progress: OnProgress<'_>,
    ) -> anyhow::Result<ContactSteps> {
        let backend = self.backend(engine).await?;
        let params = self.params();
        let energies = |p| report(on_progress, ScanProgress::Energies(p));
        let scan = icoscan::compute_scan_async(&params, &backend, Some(&energies)).await?;
        self.contact_steps(&params, scan).await
    }

    fn params(&self) -> ScanParams {
        let (settings, system) = (&self.settings, &self.system);
        let [a, b] = [&system.ref_a, &system.ref_b];
        ScanParams {
            rmin: settings.rmin,
            rmax: settings.rmax,
            dr: settings.dr,
            temperature: settings.temperature,
            charges: [a.net_charge(), b.net_charge()],
            dipole_moments: [a.dipole_moment().norm(), b.dipole_moment().norm()],
            kappa: self.medium.debye_length().map(|dl| 1.0 / dl),
            permittivity: self.medium.permittivity(),
            max_n_div: settings.max_ndiv,
            gradient_threshold: settings.gradient_threshold,
            subdivision: settings.subdivision,
            homo_dimer: settings.homo_dimer,
            reach: system.pair_matrix.reach(a, b),
        }
    }

    async fn contact_steps(
        &self,
        params: &ScanParams,
        scan: ScanResult,
    ) -> anyhow::Result<ContactSteps> {
        let system = &self.system;
        let samples = scan.samples.clone();
        let archive = ScanArchive::from_scan(
            self.settings.clone(),
            params,
            scan,
            [&system.ref_a, &system.ref_b],
            system.multipoles.clone(),
            system.topology.atomkinds(),
            self.topology_yaml.clone(),
        )?;
        let contact = match self.contact.clone() {
            Some((surface, settings)) => Some(archive.contact_pass(surface, settings).await),
            None => None,
        };
        let output = ScanOutput {
            archive,
            samples,
            bodies: [system.ref_a.clone(), system.ref_b.clone()],
            atom_kinds: system.topology.atomkinds().to_vec(),
        };
        Ok(ContactSteps { output, contact })
    }

    async fn backend(&self, engine: Engine) -> anyhow::Result<AnyBackend> {
        let (a, b) = (self.system.ref_a.clone(), self.system.ref_b.clone());
        let pairs = &self.system.pair_matrix;
        let (splines, coulomb) = (&self.splines, pairs.coulomb_params());
        Ok(match engine {
            Engine::Reference => AnyBackend::Reference(CpuBackend::new(a, b, pairs.clone())),
            Engine::Simd => AnyBackend::Simd(SimdBackend::new(a, b, splines, coulomb)),
            Engine::Gpu => AnyBackend::Gpu(GpuBackend::new_async(a, b, splines, coulomb).await?),
            Engine::Grid(spec) => {
                AnyBackend::Grid(GridBackend::new_async(a, b, splines, coulomb, spec).await?)
            }
            Engine::Auto(spec) => auto_backend(a, b, splines, coulomb, spec).await?,
        })
    }

    fn log_summary(&self) {
        const ELECTRON_ANGSTROM_TO_DEBYE: f64 = 4.803_204_25;
        let [a, b] = [&self.system.ref_a, &self.system.ref_b];
        let debye = |s: &Structure| s.dipole_moment().norm() * ELECTRON_ANGSTROM_TO_DEBYE;
        let s = &self.settings;
        log::info!("{}", self.medium);
        log::info!(
            "Molecular net-charges:    [{:.2}e, {:.2}e]",
            a.net_charge(),
            b.net_charge()
        );
        log::info!(
            "Molecular dipole moments: [{:.2} D, {:.2} D]",
            debye(a),
            debye(b)
        );
        log::info!(
            "Molecular masses (g/mol): [{:.2}, {:.2}]",
            a.total_mass(),
            b.total_mass()
        );
        log::info!(
            "COM range: [{:.1}, {:.1}) in {:.1} Å steps 🐾",
            s.rmin,
            s.rmax,
            s.dr
        );
    }
}

/// Safe to cap: Coulomb is evaluated analytically, outside the splines.
fn spline_config(n_points: usize, options: SplineOptions) -> SplineConfig {
    let trim = |cap| GridTrim::RepulsiveDecay { energy_cap: cap };
    SplineConfig {
        n_points,
        grid_type: options.grid_type,
        grid_trim: options.energy_cap.map_or(GridTrim::NoTrim, trim),
        ..Default::default()
    }
}

/// What only the loaded system can settle: the model of a topology file,
/// and an automatic R_min.
fn resolve(settings: &mut ScanSettings, system: &PairSystem) -> anyhow::Result<()> {
    if system.generated.is_none() {
        settings.model = CUSTOM_TOPOLOGY.into();
    }
    settings.rmin = crate::steric::resolve_rmin(
        (!settings.rmin_auto).then_some(settings.rmin),
        [&system.ref_a, &system.ref_b],
        settings.dr,
        settings.rmax,
    )?;
    Ok(())
}

fn contact_surface(
    system: &PairSystem,
    settings: ContactSettings,
) -> anyhow::Result<(ContactSurface, ContactSettings)> {
    let kinds = system.topology.atomkinds();
    let surface = ContactSurface::new(&system.ref_a, &system.ref_b, kinds, &settings)?;
    Ok((surface, settings))
}

/// Same input and chains: B then reuses A's coarse-graining, and the table
/// gets the homodimer's symmetry. Canonical paths, so `x.cif` and `./x.cif`
/// count as one molecule. Public so a front end can tell before scanning.
pub fn same_molecule([a, b]: &[Source; 2], [chains_a, chains_b]: [&[String]; 2]) -> bool {
    let canonical = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    let same = match (a, b) {
        (Source::File(a), Source::File(b)) => canonical(a) == canonical(b),
        (Source::PdbBytes(a), Source::PdbBytes(b)) => a == b,
        _ => false,
    };
    same && chains_a == chains_b
}

/// Salt water, or a fixed permittivity with the same salt screening.
fn medium(settings: &ScanSettings, fixed_dielectric: Option<f64>) -> Medium {
    let (temperature, salt) = (settings.temperature, Salt::SodiumChloride);
    match fixed_dielectric {
        None => Medium::salt_water(temperature, salt, settings.ionic_strength),
        Some(eps) => Medium::new(
            temperature,
            Permittivity::Fixed(eps),
            Some((salt, settings.ionic_strength)),
        ),
    }
}

fn load(
    [a, b]: [Source; 2],
    chains: [&[String]; 2],
    extras: &ScanExtras,
    settings: &ScanSettings,
    medium: &Medium,
) -> anyhow::Result<PairSystem> {
    if settings.homo_dimer {
        log::info!("Homo-dimer: reusing molecule 1 coarse-graining for molecule 2");
    }
    let cg = CgOptions {
        ph: settings.ph,
        model: settings.model.clone(),
        single_bead: settings.single_bead,
        scale_hydrophobic: extras.scale_hydrophobic,
        pka: extras.pka.clone(),
    };
    let mut system = PairSystem::load(PairSpec {
        a,
        b: (!settings.homo_dimer).then_some(b),
        top: extras.topology,
        chains,
        cg,
        medium,
    })?;
    // Applied here so every backend either honours the cutoff or refuses it.
    system.pair_matrix = system
        .pair_matrix
        .with_coulomb_cutoff(settings.coulomb_cutoff)?;
    Ok(system)
}

/// A topology file replaces coarse-graining, so it is the topology to keep.
fn topology_yaml(system: &PairSystem, file: Option<&Path>) -> anyhow::Result<String> {
    Ok(match (&system.generated, file) {
        (Some(cg), _) => crate::system::topology_yaml(cg)?,
        (None, Some(file)) => std::fs::read_to_string(file)?,
        (None, None) => String::new(),
    })
}

fn report(on_progress: OnProgress, progress: ScanProgress) -> ControlFlow<()> {
    on_progress.map_or(ControlFlow::Continue(()), |report| report(progress))
}

/// The grid on a GPU, the GPU pair kernel if its maps don't fit; natively
/// SIMD without a GPU.
async fn auto_backend(
    a: Structure,
    b: Structure,
    splines: &SplinedPotentials,
    coulomb: &CoulombParams,
    spec: Option<GridSpec>,
) -> anyhow::Result<AnyBackend> {
    #[cfg(not(target_arch = "wasm32"))]
    if !crate::backend::gpu_context::GpuContext::is_available_async().await {
        log::info!("No GPU available, using SIMD backend");
        return Ok(AnyBackend::Simd(SimdBackend::new(a, b, splines, coulomb)));
    }
    if let Some(spec) = spec {
        let grid = GridBackend::try_new_async(a.clone(), b.clone(), splines, coulomb, spec);
        if let Some(grid) = grid.await {
            log::info!("GPU found; using the grid backend");
            return Ok(AnyBackend::Grid(grid));
        }
    }
    Ok(AnyBackend::Gpu(
        GpuBackend::new_async(a, b, splines, coulomb).await?,
    ))
}

/// One scan path for every backend; the async trait can't be a trait object.
enum AnyBackend {
    Reference(CpuBackend),
    Simd(SimdBackend),
    Gpu(GpuBackend),
    Grid(GridBackend),
}

impl AnyBackend {
    fn inner(&self) -> &dyn EnergyBackend {
        match self {
            Self::Reference(b) => b,
            Self::Simd(b) => b,
            Self::Gpu(b) => b,
            Self::Grid(b) => b,
        }
    }
}

impl EnergyBackend for AnyBackend {
    fn compute_energy(&self, pose: &PoseParams) -> f64 {
        self.inner().compute_energy(pose)
    }
    fn compute_energies(&self, poses: &[PoseParams]) -> Vec<f64> {
        self.inner().compute_energies(poses)
    }
    fn prefers_batch(&self) -> bool {
        self.inner().prefers_batch()
    }
    fn kind(&self) -> ScanBackend {
        self.inner().kind()
    }
    fn ref_a(&self) -> &Structure {
        self.inner().ref_a()
    }
    fn ref_b(&self) -> &Structure {
        self.inner().ref_b()
    }
}

impl AsyncEnergyBackend for AnyBackend {
    async fn compute_energies_async(&self, poses: &[PoseParams]) -> Vec<f64> {
        match self {
            Self::Gpu(b) => b.compute_energies_async(poses).await,
            Self::Grid(b) => b.compute_energies_async(poses).await,
            cpu => cpu.compute_energies(poses),
        }
    }
}

/// A finished energy scan, and its contact pass if requested. The caller
/// paces the pass with [`step`](Self::step), so a browser stays responsive
/// and Stop works throughout.
pub struct ContactSteps {
    output: ScanOutput,
    contact: Option<ContactPass>,
}

impl ContactSteps {
    /// The scan so far: its archive has no contact areas until finished.
    pub const fn output(&self) -> &ScanOutput {
        &self.output
    }

    /// Tabulates and reports more contact poses; false once none are left.
    /// Awaiting a GPU step yields to the browser.
    ///
    /// # Errors
    /// If `on_progress` cancels, or the GPU fails.
    pub async fn step(&mut self, on_progress: OnProgress<'_>) -> anyhow::Result<bool> {
        let Some(pass) = &mut self.contact else {
            return Ok(false);
        };
        let contacts = |done, total| report(on_progress, ScanProgress::Contacts { done, total });
        pass.step_reporting(Some(&contacts)).await
    }

    /// Runs the contact pass to the end, reporting each step.
    ///
    /// # Errors
    /// If `on_progress` cancels, or the GPU fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn complete(mut self, on_progress: OnProgress) -> anyhow::Result<ScanOutput> {
        pollster::block_on(async {
            while self.step(on_progress).await? {}
            anyhow::Ok(())
        })?;
        self.into_output()
    }

    /// The archive, with the contact table once [`step`](Self::step) is done.
    ///
    /// # Errors
    /// If the contact pass is unfinished.
    pub fn finish(self) -> anyhow::Result<ScanArchive> {
        Ok(self.into_output()?.archive)
    }

    fn into_output(self) -> anyhow::Result<ScanOutput> {
        let mut output = self.output;
        if let Some(pass) = self.contact {
            output.archive.finish_contact(pass)?;
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::archive::ScanSettings;
    use crate::system::Source;
    use crate::test_support::{pdb, two_chains};
    use crate::Subdivision;

    /// Short peptides scanned coarsely, so a test takes a fraction of a second.
    fn settings() -> ScanSettings {
        ScanSettings {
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
            homo_dimer: false,
            subdivision: Subdivision::default(),
            coulomb_cutoff: None,
        }
    }

    fn request<'a>(pdbs: [&'a [u8]; 2]) -> PairScanRequest<'a> {
        PairScanRequest {
            molecules: pdbs.map(Source::PdbBytes),
            chains: [&[], &[]],
            settings: settings(),
            extras: ScanExtras::default(),
            contact: None,
        }
    }

    fn reference(req: PairScanRequest) -> ScanArchive {
        let scan = PairScan::prepare(req).unwrap();
        scan.run(Engine::Reference, None).unwrap().archive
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

    fn homo_dimer(req: PairScanRequest) -> bool {
        PairScan::prepare(req).unwrap().settings().homo_dimer
    }

    #[test]
    fn same_bytes_and_chains_make_a_homo_dimer() {
        let pdb = two_chains();
        assert!(homo_dimer(request([&pdb, &pdb])));
        let (a, b) = (["A".to_string()], ["B".to_string()]);
        let other_chains = PairScanRequest {
            chains: [&a, &b],
            ..request([&pdb, &pdb])
        };
        assert!(!homo_dimer(other_chains));
    }

    /// B₂ (Å³) of a cation (`PP`) and an anion (`NP`) under a topology whose atom
    /// lines are `atoms`, scanned by `engine`.
    fn ion_pair_b2(tag: &str, atoms: &str, engine: Engine) -> f64 {
        let dir = std::env::temp_dir().join(format!("ion_b2_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let top = dir.join("topology.yaml");
        let ah = "!AshbaughHatch {mixing: arithmetic, cutoff: 20.0}";
        let nonbonded = format!("system:\n  energy:\n    - !Nonbonded\n      default: [{ah}]\n");
        std::fs::write(&top, format!("atoms:\n{atoms}{nonbonded}")).unwrap();
        let ions = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/soft-ions");
        let (pp, np) = (ions.join("PP.xyz"), ions.join("NP.xyz"));
        let mut req = PairScanRequest {
            molecules: [Source::File(&pp), Source::File(&np)],
            extras: ScanExtras {
                topology: Some(&top),
                ..Default::default()
            },
            ..request([&[], &[]])
        };
        (req.settings.rmin, req.settings.rmax, req.settings.dr) = (4.0, 30.0, 0.25);
        let b2 = PairScan::prepare(req)
            .and_then(|scan| scan.run(engine, None))
            .map(|out| out.archive.virial.b2());
        std::fs::remove_dir_all(&dir).unwrap();
        b2.unwrap()
    }

    /// Issue #100: α adds ion–induced dipole attraction on top of Coulomb,
    /// rather than switching Coulomb off.
    #[test]
    fn polarizability_keeps_coulomb_and_lowers_b2() {
        let atoms = |q: f64, extra: &str| {
            format!(
                "  - {{name: PP, mass: 1.0, charge: {q}, sigma: 4.0, epsilon: 0.5, \
                 hydrophobicity: !Lambda 0.0{extra}}}\n  \
                 - {{name: NP, mass: 1.0, charge: {}, sigma: 4.0, epsilon: 0.5, \
                 hydrophobicity: !Lambda 0.0}}\n",
                -q
            )
        };
        let polar = atoms(1.0, ", custom: {alpha: 40.0}");
        let b2 = |tag, atoms: &str| ion_pair_b2(tag, atoms, Engine::Reference);
        let (plain, with_alpha) = (b2("plain", &atoms(1.0, "")), b2("alpha", &polar));
        let neutral = b2("neutral", &atoms(0.0, ", custom: {alpha: 40.0}"));
        assert!(with_alpha < plain, "α = 40: {with_alpha}, α = 0: {plain}");
        // Coulomb still dominates: far from the charges-off value.
        assert!((with_alpha - neutral).abs() > 0.5 * (plain - neutral).abs());
        approx::assert_relative_eq!(
            ion_pair_b2("simd", &polar, Engine::Simd),
            with_alpha,
            max_relative = 1e-3
        );
    }

    /// The caller's flag is overwritten: a wrong one would mis-symmetrise the table.
    #[test]
    fn a_claimed_homo_dimer_is_checked() {
        let (a, b) = (pdb(&["LEU", "LYS"]), pdb(&["ALA", "LYS"]));
        let mut req = request([&a, &b]);
        req.settings.homo_dimer = true;
        assert!(!homo_dimer(req));
    }

    #[test]
    fn one_file_by_two_paths_is_a_homo_dimer() {
        let dir = std::env::temp_dir().join(format!("pair_scan_{}", std::process::id()));
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        let file = dir.join("x.pdb");
        std::fs::write(&file, pdb(&["LYS", "GLU"])).unwrap();
        let detour = dir.join("sub/../x.pdb");
        let req = PairScanRequest {
            molecules: [Source::File(&file), Source::File(&detour)],
            ..request([&[], &[]])
        };
        let scan = PairScan::prepare(req);
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(scan.unwrap().settings().homo_dimer);
    }

    fn prepare_error(req: PairScanRequest) -> String {
        let Err(err) = PairScan::prepare(req) else {
            panic!("prepare should fail");
        };
        format!("{err:#}")
    }

    /// The range is checked before loading: the file doesn't even exist.
    #[test]
    fn an_empty_range_fails_before_loading() {
        let missing = Path::new("no/such/molecule.pdb");
        let mut req = PairScanRequest {
            molecules: [Source::File(missing), Source::File(missing)],
            ..request([&[], &[]])
        };
        req.settings.rmin = req.settings.rmax;
        assert!(prepare_error(req).contains("must be below R_max"));
    }

    /// The contact pass runs last, so a bad selection must fail up front.
    #[test]
    fn a_contact_selection_picking_nothing_fails() {
        let peptide = pdb(&["LYS", "GLU"]);
        let req = PairScanRequest {
            contact: Some(ContactSettings::default()), // hydrophobic beads only
            ..request([&peptide, &peptide])
        };
        assert!(prepare_error(req).contains("picks no bead"));
    }

    /// A truncated pair interacts out to a finite reach, which the table must cover.
    #[test]
    fn a_range_short_of_the_reach_fails() {
        let peptide = pdb(&["LYS", "GLU"]);
        let mut req = request([&peptide, &peptide]);
        req.settings.coulomb_cutoff = Some(50.0);
        assert!(prepare_error(req).contains("use at least --rmax"));
    }

    #[test]
    fn an_auto_rmin_is_resolved_on_the_loaded_bodies() {
        let peptide = pdb(&["LEU", "LYS", "LEU"]);
        let mut req = request([&peptide, &peptide]);
        req.settings.rmin_auto = true;
        let scan = PairScan::prepare(req).unwrap();
        let (system, s) = (&scan.system, scan.settings());
        let bodies = [&system.ref_a, &system.ref_b];
        let expected = crate::steric::resolve_rmin(None, bodies, s.dr, s.rmax).unwrap();
        assert_eq!(s.rmin, expected);
        assert!(s.rmin_auto);
    }

    /// The cutoff reaches the backend: the archive records it, no tail is fitted.
    #[test]
    fn a_coulomb_cutoff_scan_is_complete() {
        let peptide = pdb(&["LYS", "LYS", "LYS"]);
        let mut req = request([&peptide, &peptide]);
        req.settings.coulomb_cutoff = Some(10.0);
        req.settings.rmax = 60.0;
        let archive = reloaded(&reference(req));
        assert_eq!(archive.settings.coulomb_cutoff, Some(10.0));
        assert!(archive.table.metadata.unwrap().tail_terms.is_empty());
    }

    /// Invariant: a coarse-grained archive's topology rebuilds the kinds it scanned,
    /// with pair potentials faunus can read back.
    #[test]
    fn a_generated_archive_topology_parses() {
        use faunus::topology::Topology;
        // Titrated, so charges have more digits than a 4-decimal print keeps.
        let cif = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/calvados3/2CDS.cif");
        let req = PairScanRequest {
            molecules: [Source::File(&cif), Source::File(&cif)],
            ..request([&[], &[]])
        };
        let scan = PairScan::prepare(req).unwrap();
        let yaml = &scan.topology_yaml;
        let mut parsed = Topology::from_str_partial(yaml).unwrap();
        parsed.finalize_atoms().unwrap();
        faunus::topology::set_missing_epsilon(parsed.atomkinds_mut(), 2.479);
        faunus::energy::NonbondedMatrix::from_str(yaml, &parsed, None).unwrap();
        let summary = |t: &Topology| -> Vec<_> {
            t.atomkinds()
                .iter()
                .map(|k| (k.name().to_owned(), k.charge(), k.sigma(), k.epsilon()))
                .collect()
        };
        assert_eq!(summary(&parsed), summary(&scan.system.topology));
    }

    /// Without coarse-graining the file defined the system, so the archive keeps it.
    #[test]
    fn a_topology_file_is_the_recorded_model() {
        let example = |file| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("examples/soft-ions")
                .join(file)
        };
        let (pp, np, top) = (
            example("PP.xyz"),
            example("NP.xyz"),
            example("topology.yaml"),
        );
        let mut req = PairScanRequest {
            molecules: [Source::File(&pp), Source::File(&np)],
            extras: ScanExtras {
                topology: Some(&top),
                ..Default::default()
            },
            ..request([&[], &[]])
        };
        (req.settings.rmin, req.settings.rmax) = (4.0, 10.0);
        let scan = PairScan::prepare(req).unwrap();
        assert_eq!(scan.settings().model, "custom topology");
        let archive = scan.run(Engine::Reference, None).unwrap().archive;
        assert_eq!(archive.settings.model, "custom topology");
        assert_eq!(
            archive.topology_yaml,
            std::fs::read_to_string(&top).unwrap()
        );
    }

    /// Auto promises a scan; an engine asked for by name runs or fails.
    #[test]
    fn engines_fall_back_only_under_auto() {
        let peptide = pdb(&["LYS", "GLU"]);
        let scan = PairScan::prepare(request([&peptide, &peptide])).unwrap();
        let ran = |engine| scan.run(engine, None).map(|out| out.archive.backend);
        let spec = GridSpec::default();
        assert_eq!(ran(Engine::Simd).unwrap(), ScanBackend::Simd);
        if crate::backend::test_support::no_gpu() {
            assert_eq!(ran(Engine::Auto(Some(spec))).unwrap(), ScanBackend::Simd);
            assert_eq!(ran(Engine::Auto(None)).unwrap(), ScanBackend::Simd);
            assert!(ran(Engine::Grid(spec)).is_err());
            assert!(ran(Engine::Gpu).is_err());
        } else {
            assert_eq!(
                ran(Engine::Auto(Some(spec))).unwrap(),
                ScanBackend::Grid(spec)
            );
            assert_eq!(ran(Engine::Auto(None)).unwrap(), ScanBackend::Gpu);
            assert_eq!(ran(Engine::Grid(spec)).unwrap(), ScanBackend::Grid(spec));
            assert_eq!(ran(Engine::Gpu).unwrap(), ScanBackend::Gpu);
        }
    }

    /// Same potentials, splined or exact: B₂ agrees to the spline error,
    /// ~0.1 % of each pose energy.
    #[test]
    fn simd_agrees_with_the_reference() {
        let peptide = pdb(&["LEU", "LYS", "LEU"]);
        let mut req = request([&peptide, &peptide]);
        req.settings.rmin_auto = true; // into contact, where splines matter
        let scan = PairScan::prepare(req).unwrap();
        let b2 = |engine| scan.run(engine, None).unwrap().archive.virial.b2();
        approx::assert_relative_eq!(b2(Engine::Simd), b2(Engine::Reference), max_relative = 1e-3);
    }

    /// A homodimer peptide in contact, with the contact pass on every bead.
    fn contact_request(peptide: &[u8]) -> PairScanRequest<'_> {
        let mut req = PairScanRequest {
            contact: Some(ContactSettings {
                selection: "all".into(),
                ..Default::default()
            }),
            ..request([peptide, peptide])
        };
        // These short peptides stop touching before 20 Å.
        (req.settings.rmin_auto, req.settings.rmax) = (true, 20.0);
        req
    }

    /// Phase (0 = energies, 1 = contacts), done and total of each report.
    fn progress_log(scan: &PairScan) -> (Vec<(u8, usize, usize)>, ScanArchive) {
        let log = std::cell::RefCell::new(Vec::new());
        let record = |p: ScanProgress| {
            log.borrow_mut().push(match p {
                ScanProgress::Energies(e) => (0, e.done, e.total),
                ScanProgress::Contacts { done, total } => (1, done, total),
            });
            ControlFlow::Continue(())
        };
        let out = scan.run(Engine::Reference, Some(&record)).unwrap();
        (log.into_inner(), out.archive)
    }

    /// The pass reports after the energies, steps to its end, and its
    /// table survives a save.
    #[test]
    fn the_contact_pass_reports_progress_and_is_saved() {
        let peptide = pdb(&["LEU", "LYS", "LEU"]);
        let scan = PairScan::prepare(contact_request(&peptide)).unwrap();
        let (log, archive) = progress_log(&scan);
        assert!(log.is_sorted(), "energies first, done rising: {log:?}");
        let last = |phase| log.iter().rfind(|p| p.0 == phase).unwrap();
        for phase in [0, 1] {
            let (_, done, total) = last(phase);
            assert_eq!(done, total, "phase {phase} unfinished: {log:?}");
        }
        let reloaded = reloaded(&archive);
        let cosolute = crate::contact::CosoluteContact::new(0.05, 1.0).unwrap();
        let (_, shifted) = reloaded.thermodynamics(cosolute).unwrap();
        assert!(shifted.b2() < archive.virial.b2(), "contacts must attract");
    }

    #[test]
    fn breaking_from_progress_cancels_the_scan() {
        let peptide = pdb(&["LEU", "LYS", "LEU"]);
        let scan = PairScan::prepare(contact_request(&peptide)).unwrap();
        for phase in [0, 1] {
            let stop = |p: ScanProgress| match (phase, p) {
                (0, ScanProgress::Energies(_)) | (1, ScanProgress::Contacts { .. }) => {
                    ControlFlow::Break(())
                }
                _ => ControlFlow::Continue(()),
            };
            let Err(err) = scan.run(Engine::Reference, Some(&stop)) else {
                panic!("phase {phase} should cancel");
            };
            assert_eq!(err.to_string(), "Scan cancelled");
        }
    }

    /// The browser's path reports every R-bin, and Stop works through it.
    #[test]
    fn the_async_energy_pass_reports_and_can_be_stopped() {
        let peptide = pdb(&["LYS", "GLU"]);
        let scan = PairScan::prepare(request([&peptide, &peptide])).unwrap();
        let run = |on: &dyn Fn(ScanProgress) -> ControlFlow<()>| {
            pollster::block_on(scan.run_async(Engine::Reference, Some(on)))
        };
        let bins = std::cell::Cell::new(0);
        let count = |p| {
            if let ScanProgress::Energies(e) = p {
                bins.set(e.done);
            }
            ControlFlow::Continue(())
        };
        let archive = run(&count).unwrap().finish().unwrap();
        assert_eq!(bins.get(), archive.table.n_r);
        let Err(err) = run(&|_| ControlFlow::Break(())) else {
            panic!("Stop should cancel");
        };
        assert_eq!(err.to_string(), "Scan cancelled");
    }

    #[test]
    fn the_energy_pass_is_complete_before_the_contact_pass() {
        let peptide = pdb(&["LEU", "LYS", "LEU"]);
        let scan = PairScan::prepare(contact_request(&peptide)).unwrap();
        let energies = scan.run_energies(Engine::Reference, None).unwrap();
        let before = energies.output();
        assert!(before.archive.contact.areas().is_none());
        let table = before.archive.table.to_bytes().unwrap();
        let samples = before.samples.len();
        let after = energies.complete(None).unwrap();
        assert!(after.archive.contact.areas().is_some());
        assert_eq!(after.archive.table.to_bytes().unwrap(), table);
        assert_eq!(after.samples.len(), samples);
    }

    /// The browser's path: same archive, contact table included.
    #[test]
    fn async_matches_sync() {
        let peptide = pdb(&["LEU", "LYS", "LEU"]);
        let scan = PairScan::prepare(contact_request(&peptide)).unwrap();
        let sync = scan.run(Engine::Reference, None).unwrap().archive;
        let mut steps = pollster::block_on(scan.run_async(Engine::Reference, None)).unwrap();
        while pollster::block_on(steps.step(None)).unwrap() {}
        let not_sync = steps.finish().unwrap();
        assert!(not_sync.contact.areas().is_some());
        let bytes = crate::bundle::scan_bytes;
        assert!(bytes(&not_sync) == bytes(&sync), "archives differ");
    }

    /// A sweep reads each point's moments from its archive.
    #[test]
    fn a_saved_scan_keeps_each_bodys_multipole() {
        let (a, b) = (pdb(&["LYS", "LYS", "GLU"]), pdb(&["ASP", "LYS"]));
        let archive = reloaded(&reference(request([&a, &b])));
        let [a, b] = archive
            .bodies
            .each_ref()
            .map(|body| body.multipole.clone().unwrap());
        assert_ne!(a, b);
        assert!((a.charge - archive.bodies[0].net_charge()).abs() < 0.01);
    }

    /// A LYS₃ homodimer out to 40 Å: the tail fit needs at least five R bins.
    fn lys3(subdivision: Subdivision) -> ScanArchive {
        let peptide = pdb(&["LYS", "LYS", "LYS"]);
        let mut req = request([&peptide, &peptide]);
        (req.settings.rmax, req.settings.subdivision) = (40.0, subdivision);
        reference(req)
    }

    #[test]
    fn scan_result_is_a_self_contained_archive() {
        let archive = lys3(Subdivision::Geodesic);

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
        // Grid scans carry a small bias, so a session must say what filled it.
        assert_eq!(restored.backend, ScanBackend::Reference);
    }

    #[test]
    fn scan_uses_and_records_the_requested_subdivision() {
        let geodesic = lys3(Subdivision::Geodesic);
        assert_eq!(
            geodesic.table.levels[0].subdivision(),
            Subdivision::Geodesic
        );
        let restored = reloaded(&lys3(Subdivision::Lattice));
        assert_eq!(restored.settings.subdivision, Subdivision::Lattice);
        // The table must really be built on the lattice, not just labelled so.
        let level = &restored.table.levels[0];
        assert_eq!(level.subdivision(), Subdivision::Lattice);
    }

    #[test]
    fn homo_dimer_reuses_molecule_1() {
        let peptide = pdb(&["LEU", "PHE", "LYS", "GLU"]);
        let scan = PairScan::prepare(request([&peptide, &peptide])).unwrap();
        assert_eq!(scan.system.ref_b.atom_ids, scan.system.ref_a.atom_ids);
        assert_eq!(scan.system.ref_b.pos, scan.system.ref_a.pos);
    }

    /// Molecule 2 has ALA, absent from molecule 1; both must index one kind table
    /// with B's beads resolving to their own kinds (gh #39).
    #[test]
    fn hetero_dimer_shares_kind_table() {
        let (a, b) = (pdb(&["LEU", "LYS"]), pdb(&["ALA", "LYS"]));
        let scan = PairScan::prepare(request([&a, &b])).unwrap();
        let kinds = scan.system.topology.atomkinds();
        let names: Vec<_> = (scan.system.ref_b.atom_ids.iter())
            .map(|&id| kinds[id].name())
            .collect();
        assert!(names.contains(&"ALA"), "{names:?}");
        assert!(!names.contains(&"LEU"), "{names:?}");
    }

    /// Short-range energy of LEU–ALA at `r` (Å) under `model`, as splined.
    fn leu_ala(model: &str, r: f64) -> f64 {
        use faunus::interatomic::twobody::IsotropicTwobodyEnergy;
        use faunus::topology::FindByName;
        let (a, b) = (pdb(&["LEU", "LYS"]), pdb(&["ALA", "LYS"]));
        let mut req = request([&a, &b]);
        req.settings.model = model.into();
        let scan = PairScan::prepare(req).unwrap_or_else(|e| panic!("{model}: {e:#}"));
        let kinds = scan.system.topology.atomkinds();
        let id = |name| kinds.find_name(name).unwrap().id();
        scan.splines
            .get(id("LEU"), id("ALA"))
            .isotropic_twobody_energy(r * r)
    }

    /// The built-in bounded models scan, and their splines stop at the model's range.
    /// Kim-Hummer lists pairs explicitly, so a kind only B has (ALA) must still
    /// meet A's kinds in the pair table, or that contact would cost nothing.
    #[test]
    fn built_in_models_spline_to_their_range() {
        use cgkitten::forcefield::MODEL_RANGE;
        for model in ["kimhummer", "pasquier"] {
            assert_ne!(leu_ala(model, 6.0), 0.0, "{model}");
            assert_eq!(leu_ala(model, MODEL_RANGE + 0.1), 0.0, "{model}");
        }
    }
}
