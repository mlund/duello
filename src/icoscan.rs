// Copyright 2024 Mikael Lund
//
// Licensed under the Apache license, version 2.0 (the "license");
// you may not use this file except in compliance with the license.
// You may obtain a copy of the license at
//
//     http://www.apache.org/licenses/license-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the license is distributed on an "as is" basis,
// without warranties or conditions of any kind, either express or implied.
// See the license for the specific language governing permissions and
// limitations under the license.

#[cfg(any(feature = "cli", test))]
use crate::structure::Structure;
use crate::{
    backend::{EnergyBackend, PoseParams},
    report::PmfPoint,
    Sample, Vector3,
};
use icotable::{AdaptiveBuilder, Subdivision, Table6DAdaptive};
use icotable::{TableMetadata, TailCorrectionTerm};
use std::ops::ControlFlow;

#[cfg(feature = "cli")]
use std::path::PathBuf;

/// Configuration for a 6D icoscan (I/O-free parameters only)
pub struct ScanParams {
    pub rmin: f64,
    pub rmax: f64,
    pub dr: f64,
    pub temperature: f64,
    /// Net charges of the two molecules in elementary charges.
    pub charges: [f64; 2],
    /// Dipole moment magnitudes in e·Å.
    pub dipole_moments: [f64; 2],
    /// Debye screening parameter (1/Å), if known.
    pub kappa: Option<f64>,
    /// Relative permittivity of the medium.
    pub permittivity: f64,
    /// Maximum icosphere subdivision level (0=12 vertices, 3=162 vertices).
    pub max_n_div: usize,
    /// Angular gradient threshold for adaptive resolution reduction.
    pub gradient_threshold: f64,
    /// Subdivision scheme for the angular meshes (geodesic search vs. lattice).
    pub subdivision: Subdivision,
    /// True when mol1 and mol2 are identical (homo-dimer).
    pub homo_dimer: bool,
    /// Separation (Å) beyond which the pair doesn't interact, from
    /// [`crate::energy::PairMatrix::reach`]. Finite: the table must reach it and
    /// needs no tail. ∞: a tail is fitted to extend it.
    pub reach: f64,
}

impl ScanParams {
    /// Convention the scan's table is generated in. Homodimers use HalfTurn:
    /// exchange then only swaps the directions, so slabs are symmetric, half
    /// the poses suffice, and a lookup needs one table read instead of two.
    pub fn twist(&self) -> icotable::Twist {
        self.point_group().twist()
    }

    /// Point group the table is stored with; carries [`Self::twist`].
    pub fn point_group(&self) -> icotable::PointGroup {
        if self.homo_dimer {
            icotable::PointGroup::ExchangeHalfTurn
        } else {
            icotable::PointGroup::Asymmetric
        }
    }
}

/// CLI-specific scan configuration extending ScanParams with file paths.
#[cfg(feature = "cli")]
pub struct ScanConfig {
    pub params: ScanParams,
    pub pmf_file: PathBuf,
    /// Save binary 6D table for Faunus lookup (.gz suffix enables gzip compression)
    pub save_table: Option<PathBuf>,
    /// Write every pose to an XTC trajectory with an energy CSV sidecar.
    pub trajectory: Option<PathBuf>,
    /// Atom names for the trajectory's topology file; XTC stores none.
    pub atom_kinds: Vec<faunus::topology::AtomKind>,
    /// Save a self-contained scan archive, e.g. for the web tool.
    pub save_scan: Option<SaveScan>,
}

/// What an archive records beyond the scan itself.
#[cfg(feature = "cli")]
pub struct SaveScan {
    pub path: PathBuf,
    pub settings: crate::archive::ScanSettings,
    pub topology_yaml: String,
    /// Titration moments of A and B, kept beside their bodies.
    pub multipoles: [Option<crate::archive::Multipole>; 2],
    /// Tabulate contact areas in a second pass over the finished table.
    pub contact: Option<crate::contact::ContactSettings>,
}

/// Progress of a running scan, reported after each R-bin.
pub struct ScanProgress {
    /// R-bins finished, including this one.
    pub done: usize,
    pub total: usize,
    /// The finished bin's PMF point, already final; `None` if not finite.
    pub point: Option<PmfPoint>,
}

/// Called after each R-bin, so callers can show the PMF as it grows. Returning
/// `Break` cancels the scan, which is the one cancellation path for sync and async.
pub type OnProgress<'a> = Option<&'a dyn Fn(ScanProgress) -> ControlFlow<()>>;

fn report_bin(
    on_progress: OnProgress,
    ri: usize,
    total: usize,
    r: f64,
    sample: &Sample,
) -> anyhow::Result<()> {
    let Some(cb) = on_progress else {
        return Ok(());
    };
    let progress = ScanProgress {
        done: ri + 1,
        total,
        point: PmfPoint::new(r, sample),
    };
    match cb(progress) {
        ControlFlow::Continue(()) => Ok(()),
        ControlFlow::Break(()) => anyhow::bail!("Scan cancelled"),
    }
}

/// Results from a completed scan (no I/O).
pub struct ScanResult {
    pub samples: Vec<(Vector3, Sample)>,
    pub distances: Vec<f64>,
    pub table: Table6DAdaptive<f32>,
    /// The backend that filled `table`, for the session to record.
    pub backend: crate::backend::ScanBackend,
}

/// Identifies one row of a trajectory's energy sidecar.
#[derive(Debug, Clone, Copy)]
pub struct Pose {
    pub r: f64,
    pub omega: f64,
    pub vi: usize,
    pub vj: usize,
    /// Subdivision level the vertex indices refer to. Adaptive coarsening varies
    /// it with R, so `vi` alone does not identify a direction.
    pub n_div: usize,
    /// True when the slab is stored isotropically, i.e. this energy is shared by
    /// every vertex pair at this (R, ω).
    pub isotropic: bool,
}

/// Dihedral angle bin width for `params`.
///
/// Derived from the finest icosphere mesh so that the ω resolution matches the
/// angular vertex spacing. The generated table keeps only the resulting bin
/// count, so after-analysis has to rederive the step from here.
pub(crate) fn omega_step(subdivision: Subdivision, max_n_div: usize) -> f64 {
    subdivision.angular_resolution(max_n_div)
}

/// Build the adaptive 6D table builder for `params` and log its resolution.
/// Shared by the sync ([`compute_scan`]) and async ([`compute_scan_async`])
/// entry points so the scheme-aware ω/vertex derivation and the reach check
/// stay single-sourced.
fn make_6d_builder(params: &ScanParams) -> anyhow::Result<AdaptiveBuilder> {
    let beta = 1.0 / crate::thermal_energy(params.temperature); // 1/(kJ/mol)
    let builder = AdaptiveBuilder::with_subdivision(
        params.subdivision,
        params.rmin,
        params.rmax,
        params.dr,
        omega_step(params.subdivision, params.max_n_div),
        params.max_n_div,
        params.gradient_threshold,
        beta,
    );
    ensure_complete(params, &builder)?;
    info!(
        "Adaptive 6D table ({:?}): {} R-bins x {} omega-bins, max {} vertices (n_div={})",
        params.subdivision,
        builder.n_r(),
        builder.n_omega(),
        params.subdivision.n_vertices(params.max_n_div),
        params.max_n_div,
    );
    Ok(builder)
}

/// Fails, before any work, where [`compute_scan`] would refuse `params`.
/// Builds only the angular meshes; slabs stay empty.
pub fn validate(params: &ScanParams) -> anyhow::Result<()> {
    make_6d_builder(params).map(drop)
}

/// A finite reach drops the tail, so a table stopping short of it would lose energy.
fn ensure_complete(params: &ScanParams, builder: &AdaptiveBuilder) -> anyhow::Result<()> {
    use anyhow::Context;
    let last = (builder.n_r().checked_sub(1).map(|ri| builder.r_value(ri)))
        .context("the R range holds no bin; widen --rmin..--rmax")?;
    if params.reach.is_infinite() || last >= params.reach {
        return Ok(());
    }
    // The last bin is one dr below rmax, rounded onto the dr grid.
    let bins = ((params.reach - params.rmin) / params.dr).ceil();
    anyhow::bail!(
        "the pair interacts out to {:.1} Å but the last bin is at {last:.1} Å; \
         use at least --rmax {:.2}",
        params.reach,
        params.rmin + (bins + 1.0) * params.dr,
    )
}

/// Run the 6D scan computation, returning raw results without I/O.
pub fn compute_scan<B: EnergyBackend + Sync>(
    params: &ScanParams,
    backend: &B,
    on_progress: OnProgress,
) -> anyhow::Result<ScanResult> {
    let mut builder = make_6d_builder(params)?;
    let n_r = builder.n_r();

    let mut partition_samples: Vec<Sample> = Vec::with_capacity(n_r);

    #[cfg(feature = "cli")]
    let r_iter = {
        use indicatif::ProgressIterator;
        (0..n_r).progress_count(n_r as u64)
    };
    #[cfg(not(feature = "cli"))]
    let r_iter = 0..n_r;

    for ri in r_iter {
        let (grid, r) = (SlabGrid::new(params, &builder), builder.r_value(ri));
        let slab_data: Vec<Vec<f64>> = if backend.prefers_batch() {
            grid.slabs(&backend.compute_energies(&grid.poses(r)))
                .collect()
        } else {
            let omegas = (0..grid.n_omega()).collect();
            crate::par_map(omegas, |oi| grid.slab(r, oi, |p| backend.compute_energy(p)))
        };

        let sample = record_slice(&mut builder, params, ri, &slab_data, on_progress)?;
        partition_samples.push(sample);
    }
    Ok(finish_scan(
        params,
        builder,
        partition_samples,
        backend.kind(),
    ))
}

/// Store one R-slice's slabs, let the builder coarsen the angular mesh, and
/// report the bin. Shared by the sync and async scans so they can't drift.
fn record_slice(
    builder: &mut AdaptiveBuilder,
    params: &ScanParams,
    ri: usize,
    slab_data: &[Vec<f64>],
    on_progress: OnProgress,
) -> anyhow::Result<Sample> {
    let r = builder.r_value(ri);
    let n_v = builder.current_n_vertices();
    let weights = builder.vertex_weights(builder.current_level());
    let r_sample = accumulate_r_sample(slab_data, weights, n_v, params.temperature);
    for (oi, data) in slab_data.iter().enumerate() {
        builder.set_slab(ri, oi, data);
    }
    let n_div_before = builder.current_n_div();
    let max_grad = builder.finish_r_slice(ri);
    let n_div_after = builder.current_n_div();
    if n_div_after < n_div_before {
        log::debug!(
            "R={r:.1} Å: resolution reduced n_div {n_div_before} → {n_div_after} ({} vertices)",
            builder.current_n_vertices()
        );
    }
    log::debug!(
        "r={r:.1} (n_div={n_div_after}, max_grad={max_grad:.2e}): free_energy={:.4e}",
        r_sample.free_energy()
    );
    report_bin(on_progress, ri, builder.n_r(), r, &r_sample)?;
    Ok(r_sample)
}

/// Build the table and pair each R with its angular average.
/// The table carries its metadata from the start: its point group says which
/// twist its entries were computed in, and every reader, a trajectory
/// written without saving included, must place poses by it.
fn finish_scan(
    params: &ScanParams,
    builder: AdaptiveBuilder,
    partition_samples: Vec<Sample>,
    backend: crate::backend::ScanBackend,
) -> ScanResult {
    let distances: Vec<f64> = (0..builder.n_r()).map(|ri| builder.r_value(ri)).collect();
    let samples: Vec<(Vector3, Sample)> = distances
        .iter()
        .zip(partition_samples)
        .map(|(r, s)| (Vector3::new(0.0, 0.0, *r), s))
        .collect();
    let table = builder.build();
    log_resolution_summary(&table);
    let mut result = ScanResult {
        samples,
        distances,
        table,
        backend,
    };
    result.table.metadata = Some(table_metadata(params, &result));
    result
}

/// Async version of compute_scan for WASM where GPU readback must be async.
///
pub async fn compute_scan_async(
    params: &ScanParams,
    backend: &impl crate::backend::AsyncEnergyBackend,
    on_progress: OnProgress<'_>,
) -> anyhow::Result<ScanResult> {
    let mut builder = make_6d_builder(params)?;
    let n_r = builder.n_r();

    let mut partition_samples: Vec<Sample> = Vec::with_capacity(n_r);

    for ri in 0..n_r {
        let grid = SlabGrid::new(params, &builder);
        let poses = grid.poses(builder.r_value(ri));
        let energies = backend.compute_energies_async(&poses).await;
        let slab_data: Vec<Vec<f64>> = grid.slabs(&energies).collect();

        let sample = record_slice(&mut builder, params, ri, &slab_data, on_progress)?;
        partition_samples.push(sample);
    }
    Ok(finish_scan(
        params,
        builder,
        partition_samples,
        backend.kind(),
    ))
}

/// The (ω, vᵢ, vⱼ) points of one R-bin at the builder's current level: which
/// are computed, their poses, and how energies become full slabs.
///
/// A homodimer table is HalfTurn, whose slabs are symmetric, E(ω, a, b) =
/// E(ω, b, a): only the triangle vᵢ ≤ vⱼ is computed and the rest mirrored
/// bit for bit, so the stored f32 slabs stay exactly symmetric.
pub(crate) struct SlabGrid<'a> {
    point_group: icotable::PointGroup,
    omegas: Vec<f64>,
    verts: &'a [[f64; 3]],
}

impl<'a> SlabGrid<'a> {
    pub(crate) fn new(params: &ScanParams, builder: &'a AdaptiveBuilder) -> Self {
        let point_group = params.point_group();
        // Only HalfTurn slabs are symmetric; a legacy exchange triangle would be wrong.
        debug_assert!(
            !point_group.is_exchange() || point_group.twist() == icotable::Twist::HalfTurn
        );
        Self {
            point_group,
            omegas: (0..builder.n_omega())
                .map(|oi| builder.omega_value(oi))
                .collect(),
            verts: builder.vertex_directions(builder.current_level()),
        }
    }

    pub(crate) fn n_omega(&self) -> usize {
        self.omegas.len()
    }

    /// Vertex pairs computed per ω, in pose order: vᵢ ≤ vⱼ for a homodimer.
    fn pairs(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let n_v = self.verts.len();
        let triangle = self.point_group.is_exchange();
        (0..n_v).flat_map(move |vi| (if triangle { vi } else { 0 }..n_v).map(move |vj| (vi, vj)))
    }

    fn pose(&self, r: f64, oi: usize, (vi, vj): (usize, usize)) -> PoseParams {
        let dir = |v: usize| Vector3::from(self.verts[v]);
        PoseParams::new(
            self.point_group.twist(),
            r,
            self.omegas[oi],
            &dir(vi),
            &dir(vj),
        )
    }

    /// Full n_v² slab from energies in [`Self::pairs`] order.
    fn fill(&self, energies: impl Iterator<Item = f64>) -> Vec<f64> {
        let n_v = self.verts.len();
        let mut slab = vec![0.0; n_v * n_v];
        for ((vi, vj), u) in self.pairs().zip(energies) {
            slab[vi * n_v + vj] = u;
        }
        if self.point_group.is_exchange() {
            mirror_upper(&mut slab, n_v);
        }
        slab
    }

    /// Poses to compute at `r` for a batch: ω outermost, then [`Self::pairs`].
    pub(crate) fn poses(&self, r: f64) -> Vec<PoseParams> {
        (0..self.n_omega())
            .flat_map(|oi| self.pairs().map(move |vv| self.pose(r, oi, vv)))
            .collect()
    }

    /// One slab per ω from the energies of [`Self::poses`].
    ///
    /// # Panics
    /// If `energies` doesn't hold one value per pose.
    pub(crate) fn slabs<'e>(&'e self, energies: &'e [f64]) -> impl Iterator<Item = Vec<f64>> + 'e {
        let per_omega = self.pairs().count();
        assert_eq!(
            energies.len(),
            per_omega * self.n_omega(),
            "one energy per pose"
        );
        energies
            .chunks_exact(per_omega)
            .map(|chunk| self.fill(chunk.iter().copied()))
    }

    /// The slab at ω-bin `oi`, scoring poses one at a time without buffering them.
    pub(crate) fn slab(&self, r: f64, oi: usize, energy: impl Fn(&PoseParams) -> f64) -> Vec<f64> {
        self.fill(self.pairs().map(|vv| energy(&self.pose(r, oi, vv))))
    }
}

/// Copies the upper triangle of an n_v × n_v slab onto the lower, bit for bit,
/// so a HalfTurn slab is exactly symmetric however its energies were computed.
pub(crate) fn mirror_upper(slab: &mut [f64], n_v: usize) {
    for vi in 0..n_v {
        for vj in 0..vi {
            slab[vi * n_v + vj] = slab[vj * n_v + vi];
        }
    }
}

/// Coordinates of both molecules in ångström, A at the origin and B placed by
/// `q_b`/`separation` from the table's [`icotable::Twist::orient`].
///
/// Avoids cloning either structure, which matters at millions of poses.
#[cfg(feature = "cli")]
pub(crate) fn oriented_positions<'a>(
    q_b: crate::UnitQuaternion,
    separation: Vector3,
    ref_a: &'a Structure,
    ref_b: &'a Structure,
) -> impl Iterator<Item = Vector3> + 'a {
    ref_a.pos.iter().copied().chain(
        ref_b
            .pos
            .iter()
            .map(move |&p| q_b.transform_vector(&p) + separation),
    )
}

/// Accumulate partition function sample from slab data using Voronoi quadrature weights.
fn accumulate_r_sample(
    slab_data: &[Vec<f64>],
    weights: &[f64],
    n_v: usize,
    temperature: f64,
) -> Sample {
    let mut r_sample = Sample::default();
    for data in slab_data {
        for vi in 0..n_v {
            for vj in 0..n_v {
                let degeneracy = weights[vi] * weights[vj];
                r_sample += Sample::new(data[vi * n_v + vj], temperature, degeneracy);
            }
        }
    }
    r_sample
}

/// Tail fit and generation conditions, so table users can extend energies
/// beyond `rmax` and check the temperature the table was made at.
fn table_metadata(params: &ScanParams, result: &ScanResult) -> TableMetadata {
    let free_energies: Vec<f64> = result
        .samples
        .iter()
        .map(|(_, s)| s.free_energy())
        .collect();
    let electric_prefactor = faunus::interatomic::ELECTRIC_PREFACTOR / params.permittivity;
    let tail_terms = if params.reach.is_finite() {
        vec![] // the table covers every interacting separation
    } else {
        fit_tail_correction(
            &result.distances,
            &free_energies,
            params.charges,
            params.dipole_moments,
            params.kappa,
            electric_prefactor,
        )
    };
    let point_group = params.point_group();
    TableMetadata {
        tail_terms,
        charges: Some(params.charges),
        dipole_moments: Some(params.dipole_moments),
        temperature: Some(params.temperature),
        electric_prefactor: Some(electric_prefactor),
        point_group,
    }
}

/// CLI wrapper: runs compute_scan + file I/O + reporting.
#[cfg(feature = "cli")]
pub fn do_icoscan<B: EnergyBackend + Sync>(config: &ScanConfig, backend: &B) -> anyhow::Result<()> {
    let start_time = std::time::Instant::now();
    let result = compute_scan(&config.params, backend, None)?;

    let elapsed = start_time.elapsed();
    info!(
        "Finished computing energies in {:.2}s",
        elapsed.as_secs_f64()
    );

    if let Some(path) = &config.save_table {
        log::info!("Saving adaptive 6D table to {}", path.display());
        result.table.save(path)?;
    }

    let bodies = [backend.ref_a(), backend.ref_b()];
    crate::report::report_pmf(
        &result.samples,
        bodies,
        config.params.homo_dimer,
        config.params.temperature,
        &config.pmf_file,
    )?;

    // The archive consumes the result, so the trajectory reads its table.
    let table = match &config.save_scan {
        Some(save) => save_archive(save, config, result, backend)?.table,
        None => result.table,
    };
    // Last: the trajectory can run to tens of GB, and losing the primary
    // results to a full disk would waste the whole scan.
    if let Some(path) = &config.trajectory {
        write_trajectory(path, &table, config, backend)?;
    }
    Ok(())
}

#[cfg(feature = "cli")]
fn save_archive<B: EnergyBackend>(
    save: &SaveScan,
    config: &ScanConfig,
    result: ScanResult,
    backend: &B,
) -> anyhow::Result<crate::archive::ScanArchive> {
    let mut archive = crate::archive::ScanArchive::from_scan(
        save.settings.clone(),
        &config.params,
        result,
        [backend.ref_a(), backend.ref_b()],
        save.multipoles.clone(),
        &config.atom_kinds,
        save.topology_yaml.clone(),
    )?;
    if let Some(settings) = &save.contact {
        let bar = indicatif::ProgressBar::new(0).with_message("contact areas");
        let progress = |done, total| {
            bar.set_length(total as u64);
            bar.set_position(done as u64);
            std::ops::ControlFlow::Continue(())
        };
        let bodies = [backend.ref_a(), backend.ref_b()];
        archive.tabulate_contact(settings, bodies, &config.atom_kinds, Some(&progress))?;
        bar.finish_and_clear();
    }
    log::info!("Saving scan session to {}", save.path.display());
    let bundle = crate::bundle::BundleRef {
        session: &Default::default(),
        scan: Some(&archive),
        run: None,
        trajectory: None,
        dynamics: None,
        dynamic_trajectory: None,
    };
    std::fs::write(&save.path, bundle.to_zip(&Default::default())?)?;
    Ok(archive)
}

/// Write the pose trajectory and its two sidecars.
///
/// The gzip stream is finished even if writing fails; an unfinished one leaves
/// the energy sidecar unreadable.
#[cfg(feature = "cli")]
fn write_trajectory<B: EnergyBackend>(
    path: &std::path::Path,
    table: &Table6DAdaptive<f32>,
    config: &ScanConfig,
    backend: &B,
) -> anyhow::Result<()> {
    use crate::trajectory::{write_table_poses, write_topology, TrajectoryPaths};
    let paths = TrajectoryPaths::derive(path);
    let omega_step = omega_step(config.params.subdivision, config.params.max_n_div);
    let (ref_a, ref_b) = (backend.ref_a(), backend.ref_b());

    write_topology(&paths, table, omega_step, ref_a, ref_b, &config.atom_kinds)?;
    let mut writer = crate::trajectory::FileTrajectoryWriter::create(&paths)?;
    let written = write_table_poses(&mut writer, table, omega_step, ref_a, ref_b);
    written.and(writer.finish())
}

/// Build tail correction from the angularly averaged free energy at outer radial bins.
///
/// The ion-ion (Yukawa) coefficient is the charge product `z₁·z₂`; the Coulomb
/// prefactor `e²/(4��ε₀εᵣ)` is stored separately in [`TableMetadata::electric_prefactor`].
/// Higher-order terms are fitted from the residual using log-space linear regression.
fn fit_tail_correction(
    distances: &[f64],
    free_energies: &[f64],
    charges: [f64; 2],
    dipole_moments: [f64; 2],
    kappa_hint: Option<f64>,
    electric_prefactor: f64,
) -> Vec<TailCorrectionTerm> {
    let mut terms = Vec::new();
    let n = distances.len();
    if n < 5 {
        return terms;
    }
    let start = n.saturating_sub(5);
    let epsilon = 1e-10;

    let mut residuals: Vec<f64> = free_energies.to_vec();

    // Ion-ion (Yukawa): coefficient = z₁·z₂ (charge product only)
    let has_charges = charges[0].abs() > epsilon && charges[1].abs() > epsilon;
    if has_charges {
        if let Some(kappa) = kappa_hint {
            let coefficient = charges[0] * charges[1];
            for (res, r) in residuals.iter_mut().zip(distances) {
                *res -= electric_prefactor * coefficient * (-kappa * r).exp() / r;
            }
            info!(
                "Tail charge product = {:.4} e², κ = {:.4} 1/Å",
                coefficient, kappa
            );
            terms.push(TailCorrectionTerm {
                coefficient,
                kappa,
                power: 1,
            });
        }
    }

    // Ion-dipole: fit residual with R⁴ denominator
    let has_dipole_coupling = (charges[0].abs() > epsilon && dipole_moments[1] > epsilon)
        || (charges[1].abs() > epsilon && dipole_moments[0] > epsilon);

    if has_dipole_coupling {
        if let Some(mut term) = fit_screened_term(distances, &residuals, start, 4, kappa_hint) {
            // Fitted coefficient is in absolute units; divide by prefactor
            // so that tail_energy() (which multiplies all terms by prefactor) is correct
            term.coefficient /= electric_prefactor;
            info!(
                "Tail fit ion-dipole: C={:.4e}, κ={:.4} 1/Å",
                term.coefficient, term.kappa
            );
            terms.push(term);
        }
    }
    terms
}

/// Fit a single `C·exp(-κR)/R^power` term via log-space linear regression.
///
/// Linearizes `ln|u(R)·R^power| = ln|C| - κ·R` and fits slope/intercept.
/// Only uses bins with the majority sign to avoid fitting across zero crossings.
fn fit_screened_term(
    distances: &[f64],
    energies: &[f64],
    start: usize,
    power: u32,
    kappa_hint: Option<f64>,
) -> Option<TailCorrectionTerm> {
    let epsilon = 1e-10;

    // Exclude minority-sign bins to avoid log-space fitting across zero crossings
    let sign_sum: i64 = energies[start..]
        .iter()
        .filter(|u| u.abs() > epsilon)
        .map(|u| if *u > 0.0 { 1i64 } else { -1 })
        .sum();
    let majority_positive = sign_sum >= 0;

    let (xs, ys): (Vec<f64>, Vec<f64>) = distances[start..]
        .iter()
        .zip(&energies[start..])
        .filter(|(_, u)| u.abs() >= epsilon && (u.is_sign_positive() == majority_positive))
        .map(|(r, u)| (*r, (u.abs() * r.powi(power as i32)).ln()))
        .unzip();
    if xs.len() < 2 {
        return None;
    }

    // Linear regression: y = a + b*x → b = -κ, a = ln|C|
    let n = xs.len() as f64;
    let sx: f64 = xs.iter().sum();
    let sy: f64 = ys.iter().sum();
    let sxx: f64 = xs.iter().map(|x| x * x).sum();
    let sxy: f64 = xs.iter().zip(&ys).map(|(x, y)| x * y).sum();
    let denom = n * sxx - sx * sx;
    if denom.abs() < epsilon {
        return None;
    }
    let slope = (n * sxy - sx * sy) / denom;
    let intercept = (sy - slope * sx) / n;

    // Accept fitted κ if close to hint; otherwise force hint κ and refit intercept,
    // because too few bins can give a wildly wrong slope
    let (kappa, ln_c) = if let Some(hint) = kappa_hint {
        let fitted = -slope;
        if fitted > 0.0 && (fitted - hint).abs() / hint < 1.0 {
            (fitted, intercept)
        } else {
            let ln_c = xs.iter().zip(&ys).map(|(r, y)| y + hint * r).sum::<f64>() / n;
            (hint, ln_c)
        }
    } else {
        let fitted = -slope;
        if fitted > 0.0 {
            (fitted, intercept)
        } else {
            return None;
        }
    };

    let sign = if majority_positive { 1.0 } else { -1.0 };
    let coefficient = sign * ln_c.exp();

    Some(TailCorrectionTerm {
        coefficient,
        kappa,
        power,
    })
}

/// Log a per-R summary of slab resolution tiers.
fn log_resolution_summary(table: &icotable::Table6DAdaptive<f32>) {
    use icotable::SlabResolution;
    log::debug!("Slab resolution summary (per R-slice across all ω bins):");
    log::debug!(
        "{:>8} {:>10} {:>8} {:>8} {:>8} {:>6}",
        "R (Å)",
        "repulsive",
        "scalar",
        "nearest",
        "interp",
        "n_div"
    );
    let mut tot = [0u32; 4]; // [repulsive, scalar, nearest, interp]
    for ri in 0..table.n_r {
        let r = table.rmin + ri as f64 * table.dr;
        let slabs = &table.slab_res[ri * table.n_omega..(ri + 1) * table.n_omega];
        let mut row = [0u32; 4];
        let mut level = None;
        for s in slabs {
            match s {
                SlabResolution::Repulsive => row[0] += 1,
                SlabResolution::Scalar(_) => row[1] += 1,
                SlabResolution::Mesh {
                    level: l,
                    interpolate: false,
                } => {
                    row[2] += 1;
                    level = Some(*l);
                }
                SlabResolution::Mesh {
                    level: l,
                    interpolate: true,
                } => {
                    row[3] += 1;
                    level = Some(*l);
                }
            }
        }
        for i in 0..4 {
            tot[i] += row[i];
        }
        let n_div_str = level.map_or("-".to_string(), |l| {
            table.levels[l as usize].n_div.to_string()
        });
        log::debug!(
            "{:>8.1} {:>10} {:>8} {:>8} {:>8} {:>6}",
            r,
            row[0],
            row[1],
            row[2],
            row[3],
            n_div_str
        );
    }
    let total: u32 = tot.iter().sum();
    info!(
        "Total slabs: {} (repulsive: {}, scalar: {}, nearest: {}, interp: {})",
        total, tot[0], tot[1], tot[2], tot[3]
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn params(max_n_div: usize) -> ScanParams {
        ScanParams {
            rmin: 20.0,
            rmax: 30.0,
            dr: 0.5,
            temperature: 298.15,
            charges: [0.0, 0.0],
            dipole_moments: [0.0, 0.0],
            kappa: None,
            permittivity: 80.0,
            max_n_div,
            gradient_threshold: 0.5,
            subdivision: Subdivision::Geodesic,
            homo_dimer: false,
            reach: f64::INFINITY,
        }
    }

    /// The table stores ω only as a bin count, so a trajectory written after the
    /// scan must rederive the step and land on the grid the scan actually used.
    #[test]
    fn rederived_omega_matches_builder() {
        for max_n_div in 0..=3 {
            let params = params(max_n_div);
            let builder = make_6d_builder(&params).unwrap();
            for oi in 0..builder.n_omega() {
                assert_relative_eq!(
                    oi as f64 * omega_step(params.subdivision, params.max_n_div),
                    builder.omega_value(oi),
                    epsilon = 1e-12
                );
            }
        }
    }

    /// Orientation- and ω-dependent, finite, and exchange-symmetric like a real
    /// homodimer; counts the poses it scores.
    struct StubBackend {
        body: Structure,
        batch: bool,
        calls: std::sync::atomic::AtomicUsize,
    }

    impl StubBackend {
        fn new() -> Self {
            Self {
                body: Structure {
                    pos: vec![Vector3::zeros()],
                    masses: vec![1.0],
                    charges: vec![0.0],
                    radii: vec![1.0],
                    atom_ids: vec![0],
                },
                batch: false,
                calls: Default::default(),
            }
        }

        fn batched() -> Self {
            Self {
                batch: true,
                ..Self::new()
            }
        }

        fn calls(&self) -> usize {
            self.calls.load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    /// Exchange-symmetric: depends on each body's own direction to its partner
    /// (symmetrically) and on the angle of the relative rotation, which
    /// exchange inverts.
    fn stub_energy(r: f64, q_b: &crate::UnitQuaternion, sep: &Vector3) -> f64 {
        let g = |v: Vector3| v.x + 2.0 * v.y + 3.0 * v.z;
        let d_a = sep / r;
        let d_b = q_b.inverse_transform_vector(&-sep) / r;
        -500.0 / r * (1.0 + 0.3 * (g(d_a) + g(d_b)) + 0.2 * q_b.angle().cos())
    }

    impl EnergyBackend for StubBackend {
        fn compute_energy(&self, pose: &PoseParams) -> f64 {
            self.calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            stub_energy(pose.r(), pose.q_b(), pose.separation())
        }
        fn prefers_batch(&self) -> bool {
            self.batch
        }
        fn ref_a(&self) -> &Structure {
            &self.body
        }
        fn ref_b(&self) -> &Structure {
            &self.body
        }
        fn kind(&self) -> crate::backend::ScanBackend {
            crate::backend::ScanBackend::Reference
        }
    }

    fn homo(max_n_div: usize) -> ScanParams {
        ScanParams {
            homo_dimer: true,
            ..params(max_n_div)
        }
    }

    // Invariant D2: the homodimer triangle is mirrored bit for bit.
    #[test]
    fn slab_grid_triangle_mirrors_bitwise() {
        let params = homo(1);
        let builder = make_6d_builder(&params).unwrap();
        let grid = SlabGrid::new(&params, &builder);
        let n_v = builder.current_n_vertices();
        let energies: Vec<f64> = (0..grid.poses(25.0).len())
            .map(|i| (i as f64).sqrt())
            .collect();
        let slabs: Vec<_> = grid.slabs(&energies).collect();
        assert_eq!(slabs.len(), builder.n_omega());
        let mut seen = std::collections::HashSet::new();
        for slab in &slabs {
            for vi in 0..n_v {
                for vj in 0..n_v {
                    assert_eq!(slab[vi * n_v + vj].to_bits(), slab[vj * n_v + vi].to_bits());
                    seen.insert(slab[vi * n_v + vj].to_bits());
                }
            }
        }
        // Every computed energy lands somewhere.
        assert_eq!(seen.len(), energies.len());
    }

    // Invariant D1: a heterodimer computes every point, in Legacy, in order.
    #[test]
    fn slab_grid_hetero_is_full_and_legacy() {
        let params = params(1);
        let builder = make_6d_builder(&params).unwrap();
        let grid = SlabGrid::new(&params, &builder);
        let (n_v, r) = (builder.current_n_vertices(), 25.0);
        let verts = builder.vertex_directions(builder.current_level());
        let poses = grid.poses(r);
        let energies: Vec<f64> = (0..poses.len()).map(|i| i as f64).collect();
        for (oi, slab) in grid.slabs(&energies).enumerate() {
            let omega = builder.omega_value(oi);
            for vi in 0..n_v {
                for vj in 0..n_v {
                    let i = (oi * n_v + vi) * n_v + vj;
                    assert_eq!(slab[vi * n_v + vj], i as f64);
                    let (a, b) = (Vector3::from(verts[vi]), Vector3::from(verts[vj]));
                    let want = PoseParams::new(icotable::Twist::Legacy, r, omega, &a, &b);
                    assert_eq!(poses[i].separation(), want.separation());
                    assert_eq!(poses[i].q_b(), want.q_b());
                }
            }
        }
    }

    // The CPU path scores one ω slab at a time, the batch path all at once;
    // both must store the same bits.
    #[test]
    fn slab_grid_serial_and_batch_slabs_agree() {
        for params in [homo(1), params(1)] {
            let builder = make_6d_builder(&params).unwrap();
            let grid = SlabGrid::new(&params, &builder);
            let energy = |p: &PoseParams| stub_energy(p.r(), p.q_b(), p.separation());
            let energies: Vec<f64> = grid.poses(25.0).iter().map(energy).collect();
            for (oi, batch) in grid.slabs(&energies).enumerate() {
                assert_eq!(batch, grid.slab(25.0, oi, energy));
            }
        }
    }

    #[test]
    fn slab_grid_pose_count() {
        for max_n_div in 0..=2 {
            let builder = make_6d_builder(&params(max_n_div)).unwrap();
            let (n_v, n_omega) = (builder.current_n_vertices(), builder.n_omega());
            let full = SlabGrid::new(&params(max_n_div), &builder)
                .poses(25.0)
                .len();
            let half = SlabGrid::new(&homo(max_n_div), &builder).poses(25.0).len();
            assert_eq!(full, n_omega * n_v * n_v);
            assert_eq!(half, n_omega * n_v * (n_v + 1) / 2);
        }
    }

    #[test]
    fn homodimer_scan_is_exchange_half_turn() {
        let params = homo(1);
        let result = compute_scan(&params, &StubBackend::new(), None).unwrap();
        let meta = table_metadata(&params, &result);
        assert_eq!(meta.point_group, icotable::PointGroup::ExchangeHalfTurn);
        assert_eq!(params.twist(), icotable::Twist::HalfTurn);
        // Saving checks slab symmetry (icotable invariant I6).
        let mut table = result.table;
        table.metadata = Some(meta);
        table
            .to_bytes()
            .expect("symmetric HalfTurn slabs serialize");
    }

    /// Poses the builder visits: n_omega × the vertex pairs of each R's level.
    fn expected_calls(params: &ScanParams, table: &Table6DAdaptive<f32>, triangle: bool) -> usize {
        let builder = make_6d_builder(params).unwrap();
        (0..table.n_r)
            .map(|ri| {
                let n_v = table
                    .mesh_level_at_r(ri)
                    .map_or(builder.current_n_vertices(), |l| l.n_vertices);
                let pairs = if triangle {
                    n_v * (n_v + 1) / 2
                } else {
                    n_v * n_v
                };
                table.n_omega * pairs
            })
            .sum()
    }

    // Invariant D2: a homodimer scan computes one triangle per slab, on both paths.
    #[test]
    fn homodimer_scan_computes_one_triangle() {
        let params = homo(1);
        for backend in [StubBackend::new(), StubBackend::batched()] {
            let result = compute_scan(&params, &backend, None).unwrap();
            let want = expected_calls(&params, &result.table, true);
            assert_eq!(backend.calls(), want, "batch: {}", backend.batch);
        }
    }

    // Invariant D3: every stored entry, mirrored ones included, is the energy
    // at that entry's HalfTurn pose.
    #[test]
    fn homodimer_entries_match_mock_at_half_turn_orient() {
        let params = homo(1);
        let table = compute_scan(&params, &StubBackend::new(), None)
            .unwrap()
            .table;
        let step = omega_step(params.subdivision, params.max_n_div);
        let mut checked = 0;
        for ri in 0..table.n_r {
            let Some((energies, level)) = table.energies_at_r(ri) else {
                continue;
            };
            let r = params.rmin + ri as f64 * params.dr;
            let n_v = level.n_vertices;
            for vi in 0..n_v {
                for vj in 0..n_v {
                    for oi in 0..table.n_omega {
                        let (a, b) = (
                            Vector3::from(level.vertices[vi]),
                            Vector3::from(level.vertices[vj]),
                        );
                        let (_, q_b, sep) =
                            icotable::Twist::HalfTurn.orient(r, oi as f64 * step, &a, &b);
                        let want = stub_energy(r, &q_b, &sep);
                        let got = energies[(vi * n_v + vj) * table.n_omega + oi];
                        assert_relative_eq!(got, want, max_relative = 1e-6);
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 0);
    }

    // Invariant D3: the scan's own table says its twist, so a trajectory
    // written without saving anything places poses as they were computed.
    #[test]
    fn scan_table_carries_its_twist() {
        use icotable::lookup::Lookup6D;
        for (params, twist) in [
            (homo(0), icotable::Twist::HalfTurn),
            (params(0), icotable::Twist::Legacy),
        ] {
            let table = compute_scan(&params, &StubBackend::new(), None)
                .unwrap()
                .table;
            assert_eq!(table.twist(), twist);
        }
    }

    #[test]
    fn heterodimer_scan_stays_legacy() {
        let params = params(1);
        for backend in [StubBackend::new(), StubBackend::batched()] {
            let result = compute_scan(&params, &backend, None).unwrap();
            assert_eq!(
                backend.calls(),
                expected_calls(&params, &result.table, false)
            );
            let meta = table_metadata(&params, &result);
            assert_eq!(meta.point_group, icotable::PointGroup::Asymmetric);
            assert_eq!(meta.point_group.twist(), icotable::Twist::Legacy);
        }
    }

    /// A finite reach needs the last bin (29.5 Å here) at or beyond it, then
    /// the table is complete and has no tail.
    #[test]
    fn finite_reach_must_fit_in_the_table_and_drops_the_tail() {
        let backend = StubBackend::new();
        let short = ScanParams {
            reach: 29.6,
            ..params(0)
        };
        let err = compute_scan(&short, &backend, None).err().unwrap();
        // 30.1 would still end at 29.5: bins round to the dr grid.
        assert!(format!("{err:#}").contains("--rmax 30.50"), "{err:#}");

        let fits = ScanParams {
            reach: 29.5,
            ..params(0)
        };
        let result = compute_scan(&fits, &backend, None).unwrap();
        let meta = table_metadata(&fits, &result);
        assert!(meta.tail_terms.is_empty());
        assert_eq!(meta.tail_energy(40.0), 0.0);
    }

    #[test]
    fn a_range_without_bins_is_refused() {
        let empty = ScanParams {
            rmin: 29.8,
            ..params(0)
        };
        assert!(compute_scan(&empty, &StubBackend::new(), None).is_err());
    }

    /// The web app plots streamed points during the scan, then replaces them with the
    /// final curve; the two must agree.
    #[test]
    fn streamed_bins_match_final_pmf() {
        let backend = StubBackend::new();
        let streamed = std::cell::RefCell::new(Vec::new());
        let on_progress = |p: ScanProgress| {
            streamed.borrow_mut().push((p.done, p.total, p.point));
            ControlFlow::Continue(())
        };
        let result = compute_scan(&params(1), &backend, Some(&on_progress)).unwrap();
        let pmf =
            crate::report::compute_pmf(&result.samples, [backend.ref_a(), backend.ref_b()], false)
                .unwrap();

        let streamed = streamed.into_inner();
        let n = result.samples.len();
        assert_eq!(streamed.len(), n);
        for (i, (done, total, _)) in streamed.iter().enumerate() {
            assert_eq!((*done, *total), (i + 1, n));
        }
        let points: Vec<_> = streamed.iter().map(|(_, _, p)| p.unwrap()).collect();
        let key = |p: &PmfPoint| (p.r, p.free_energy, p.mean_energy);
        assert_eq!(
            points.iter().map(key).collect::<Vec<_>>(),
            pmf.points.iter().map(key).collect::<Vec<_>>()
        );
    }

    /// Stub beads are radius 1, so the steric reference is two touching unit
    /// spheres, 2π·2³/3, far below the hard sphere at σ = R_min = 20 Å.
    #[test]
    fn a_saved_scan_carries_the_steric_reference() {
        let backend = StubBackend::new();
        let result = compute_scan(&params(1), &backend, None).unwrap();
        let scan = crate::archive::ScanArchive::from_scan(
            crate::archive::tests::archive().settings,
            &params(1),
            result,
            [backend.ref_a(), backend.ref_b()],
            [None, None],
            &[Default::default()],
            String::new(),
        )
        .unwrap();
        let b2_ref = 2.0 * std::f64::consts::PI * 8.0 / 3.0;
        assert_relative_eq!(scan.virial.reference(), b2_ref, max_relative = 1e-6);
        assert_relative_eq!(scan.virial.sigma_eff(), 2.0, max_relative = 1e-6);
    }

    /// `Break` from the callback stops the scan after that bin.
    #[test]
    fn break_cancels_scan() {
        let backend = StubBackend::new();
        let calls = std::cell::Cell::new(0);
        let on_progress = |_: ScanProgress| {
            calls.set(calls.get() + 1);
            ControlFlow::Break(())
        };
        let result = compute_scan(&params(1), &backend, Some(&on_progress));
        assert!(result.is_err_and(|e| e.to_string().contains("cancelled")));
        assert_eq!(calls.get(), 1);
    }
}
