// SPDX-License-Identifier: Apache-2.0

//! Cosolute contact term: a free energy −ε·C₃·A per pose, where A is the
//! inter-body contact area between selected beads, ε a transfer free energy
//! per area and C₃ the cosolute molarity.
//!
//! A depends only on geometry, so it is tabulated once on the scan table's own
//! layout and scaled later; the energies must be summed per pose before any
//! Boltzmann average, which a shared layout makes possible.
//!
//! Poses more than [`ContactSettings::skip_above`] kT above zero carry no
//! Boltzmann weight, so they get no tessellation: a contact term of a few kT
//! can't revive them, and a larger one is warned about.

use crate::archive::ScanArchive;
use crate::backend::gpu_context::{GpuContext, Limits};
use crate::backend::PoseParams;
use crate::report::PmfPoint;
use crate::structure::Structure;
use crate::{Sample, Table6DAdaptive, Vector3, VirialCoeff};
use anyhow::{Context, Result};
use faunus::topology::AtomKind;
use faunus::Selection;
use icotable::adaptive::SlabResolution;
use icotable::companion::{CompanionPass, CompanionSpec};
use icotable::lookup::Lookup6D;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::ops::ControlFlow;
use voronota_ltr::{Ball, GpuTwoBody, RigidPose, TwoBody};

/// Which beads carry the contact term and how their surface is probed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct ContactSettings {
    /// Kind-only selection, e.g. `hydrophobic` or `atomtype LEU ILE`.
    pub selection: String,
    /// Probe radius (Å) added to every bead radius.
    #[serde(rename = "probe_radius/Å", alias = "probe_radius")]
    pub probe_radius: f64,
    /// Finest icosphere subdivision the areas are evaluated on; finer scan
    /// meshes interpolate from it. Each step up costs about 16× more.
    pub max_ndiv: usize,
    /// Poses whose scan energy exceeds this (kT) get no contact area.
    #[serde(rename = "skip_above/kT", alias = "skip_above")]
    pub skip_above: f64,
    /// How each selected pair's area is weighted. Uniform is left out of the
    /// JSON, so unweighted settings read as they always have.
    #[serde(skip_serializing_if = "ContactWeight::is_uniform")]
    pub weight: ContactWeight,
}

/// Per-pair weight of a contact area.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "cli", derive(clap::ValueEnum))]
#[serde(rename_all = "lowercase")]
pub enum ContactWeight {
    /// Every selected pair counts by its area alone.
    #[default]
    Uniform,
    /// A pair of beads i, j counts as (λ_i + λ_j)/2 times its area, with λ
    /// the kind's `hydrophobicity: !Lambda`. Computed on the CPU only.
    Lambda,
}

impl ContactWeight {
    pub(crate) fn is_uniform(&self) -> bool {
        *self == Self::Uniform
    }
}

impl Default for ContactSettings {
    fn default() -> Self {
        Self {
            selection: "hydrophobic".into(),
            probe_radius: 1.4,
            max_ndiv: 2,
            skip_above: 20.0,
            weight: ContactWeight::Uniform,
        }
    }
}

/// Contact-pass progress: slabs tabulated so far, of all. Returning `Break`
/// cancels the pass.
pub type OnContactProgress<'a> = Option<&'a dyn Fn(usize, usize) -> ControlFlow<()>>;

/// Contact area between two rigid bodies at any pose.
#[derive(Clone, Debug)]
pub struct ContactSurface {
    /// A and B probe-inflated, with which beads count; unselected beads still
    /// trim their neighbours' faces.
    body: TwoBody,
    /// Beyond this mass-centre separation (Å) no two beads can touch.
    r_cutoff: f64,
}

impl ContactSurface {
    /// # Errors
    /// If the selection does not parse, needs more than the atom kind, or
    /// picks no bead of one body; or the probe radius or `skip_above` is not
    /// positive.
    pub fn new(
        ref_a: &Structure,
        ref_b: &Structure,
        kinds: &[AtomKind],
        settings: &ContactSettings,
    ) -> Result<Self> {
        anyhow::ensure!(
            settings.probe_radius.is_finite() && settings.probe_radius > 0.0,
            "contact probe radius must be positive"
        );
        anyhow::ensure!(
            settings.skip_above > 0.0,
            "contact skip threshold must be positive"
        );
        let selection = || format!("contact selection '{}'", settings.selection);
        let selected = Selection::parse(&settings.selection)
            .and_then(|s| s.kind_mask(kinds))
            .map_err(|e| anyhow::anyhow!("{e}"))
            .with_context(selection)?;
        // Else every area is zero and ε changes nothing, without a word.
        for (n, body) in [ref_a, ref_b].iter().enumerate() {
            let picked = body.atom_ids.iter().any(|&kind| selected[kind]);
            anyhow::ensure!(
                picked,
                "{} picks no bead of molecule {}",
                selection(),
                n + 1
            );
        }
        let balls = |s: &Structure| -> Vec<Ball> {
            s.pos
                .iter()
                .zip(&s.radii)
                .map(|(p, &r)| Ball::new(p.x, p.y, p.z, r))
                .collect()
        };
        let mask =
            |s: &Structure| -> Vec<bool> { s.atom_ids.iter().map(|&k| selected[k]).collect() };
        let mut body = TwoBody::new(
            &balls(ref_a),
            &balls(ref_b),
            &mask(ref_a),
            &mask(ref_b),
            settings.probe_radius,
        )?;
        if settings.weight == ContactWeight::Lambda {
            body = with_lambda(body, kinds, &selected, [ref_a, ref_b])?;
        }
        let max_radius = ref_a
            .radii
            .iter()
            .chain(&ref_b.radii)
            .copied()
            .fold(0.0, f64::max);
        // 2·(largest bead radius + probe): no bead farther than this from the
        // other body can touch it.
        let reach = 2.0 * (max_radius + settings.probe_radius);
        Ok(Self {
            body,
            r_cutoff: ref_a.radius() + ref_b.radius() + reach,
        })
    }

    /// Beyond this mass-centre separation (Å) no two beads can touch, so the
    /// area is exactly zero.
    pub fn r_cutoff(&self) -> f64 {
        self.r_cutoff
    }

    /// Contact area (Å²) between selected beads of A and B at `pose`.
    pub fn area(&self, pose: &PoseParams) -> f64 {
        self.body.areas(&[rigid_pose(pose)])[0]
    }
}

/// `body` with each selected pair weighted by its beads' mean λ.
///
/// # Errors
/// If a selected kind present has no λ, or every selected λ is zero, which
/// would make every area zero.
fn with_lambda(
    body: TwoBody,
    kinds: &[AtomKind],
    selected: &[bool],
    [ref_a, ref_b]: [&Structure; 2],
) -> Result<TwoBody> {
    let (wa, wb) = (
        lambda_weights(kinds, selected, ref_a)?,
        lambda_weights(kinds, selected, ref_b)?,
    );
    anyhow::ensure!(
        wa.iter().chain(&wb).any(|&w| w > 0.0),
        "every selected bead has λ = 0, so every contact area would be zero"
    );
    Ok(body.with_weights(&wa, &wb)?)
}

/// Each bead's λ, or 0 where unselected: the mask already drops those.
///
/// # Errors
/// If a selected kind has no λ, or a negative or non-finite one.
fn lambda_weights(kinds: &[AtomKind], selected: &[bool], body: &Structure) -> Result<Vec<f64>> {
    let lambda = |k: usize| {
        if !selected[k] {
            return Ok(0.0);
        }
        match kinds[k].lambda() {
            Some(l) if l.is_finite() && l >= 0.0 => Ok(l),
            Some(l) => anyhow::bail!(
                "atom kind {} has hydrophobicity λ = {l}; a contact weight must be >= 0",
                kinds[k].name()
            ),
            None => anyhow::bail!(
                "atom kind {} has no hydrophobicity λ to weight its contact area",
                kinds[k].name()
            ),
        }
    };
    body.atom_ids.iter().map(|&k| lambda(k)).collect()
}

/// `areas`, if each fits the table's f32 storage; a larger one would turn
/// the term infinite without a word.
///
/// # Errors
/// If an area is not finite as f32.
fn storable(areas: Vec<f64>) -> Result<Vec<f64>> {
    if let Some(a) = areas.iter().find(|&&a| !(a as f32).is_finite()) {
        anyhow::bail!(
            "contact area {a:e} Å² exceeds the table's f32 range; lower the contact weights"
        );
    }
    Ok(areas)
}

/// `pose` as voronota-ltr's B-into-A placement: q_b·p + separation.
fn rigid_pose(pose: &PoseParams) -> RigidPose {
    let q = pose.q_b().quaternion();
    let t = pose.separation();
    // A `PoseParams` holds a unit quaternion and a finite separation.
    RigidPose::new([q.w, q.i, q.j, q.k], [t.x, t.y, t.z]).expect("valid pose")
}

/// Where contact areas are computed: the CPU, or a GPU when one exists.
enum AreaEvaluator {
    Cpu(TwoBody),
    Gpu(GpuTwoBody),
    /// Any function of the pose; lets tests skip tessellation.
    #[cfg(test)]
    Fixed(Box<dyn Fn(PoseParams) -> f64 + Send + Sync>),
}

impl AreaEvaluator {
    /// The GPU if an adapter exists, else the CPU.
    async fn new(surface: ContactSurface) -> Self {
        let gpu = async {
            let ctx = GpuContext::new_async(Limits::Default).await?;
            Ok::<_, anyhow::Error>(GpuTwoBody::new(
                &ctx.device,
                &ctx.queue,
                surface.body.clone(),
            )?)
        };
        match gpu.await {
            Ok(gpu) => Self::Gpu(gpu),
            Err(e) => {
                log::info!("Contact areas on the CPU: no usable GPU ({e:#})");
                Self::Cpu(surface.body)
            }
        }
    }

    /// Poses per [`ContactPass::step`]: a fraction of a second either way.
    fn poses_per_step(&self) -> usize {
        match self {
            Self::Gpu(_) => GPU_POSES_PER_STEP,
            _ => POSES_PER_STEP,
        }
    }

    async fn areas(&self, poses: &[PoseParams]) -> Result<Vec<f64>> {
        match self {
            Self::Cpu(body) => Ok(body.areas(&poses.iter().map(rigid_pose).collect::<Vec<_>>())),
            Self::Gpu(gpu) => {
                let poses: Vec<RigidPose> = poses.iter().map(rigid_pose).collect();
                Ok(gpu.areas(&poses).await?)
            }
            #[cfg(test)]
            Self::Fixed(area) => Ok(poses.iter().map(|&p| area(p)).collect()),
        }
    }
}

/// A cosolute's contact free energy, −ε·C₃ per Å² of contact area.
///
/// Off by default (ε = 0), which leaves every result as if no contact table
/// existed. C₃ defaults to 1 M, so setting ε alone turns the term on.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "CosoluteFields", into = "CosoluteFields")]
pub struct CosoluteContact {
    epsilon: f64,
    molarity: f64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CosoluteFields {
    #[serde(rename = "epsilon/kJ·mol⁻¹·Å⁻²·M⁻¹", alias = "ε/kJ·mol⁻¹·Å⁻²·M⁻¹")]
    epsilon: f64,
    #[serde(rename = "molarity/M", default = "one_molar")]
    molarity: f64,
}

fn one_molar() -> f64 {
    CosoluteContact::default().molarity
}

impl TryFrom<CosoluteFields> for CosoluteContact {
    type Error = anyhow::Error;
    fn try_from(f: CosoluteFields) -> Result<Self> {
        Self::new(f.epsilon, f.molarity)
    }
}

impl From<CosoluteContact> for CosoluteFields {
    fn from(c: CosoluteContact) -> Self {
        Self {
            epsilon: c.epsilon,
            molarity: c.molarity,
        }
    }
}

impl Default for CosoluteContact {
    fn default() -> Self {
        Self {
            epsilon: 0.0,
            molarity: 1.0,
        }
    }
}

impl CosoluteContact {
    /// `epsilon`: transfer free energy per area and molarity (kJ·mol⁻¹·Å⁻²·M⁻¹);
    /// `molarity`: cosolute concentration C₃ (M).
    ///
    /// # Errors
    /// If ε is not finite or C₃ is negative or not finite.
    pub fn new(epsilon: f64, molarity: f64) -> Result<Self> {
        anyhow::ensure!(epsilon.is_finite(), "ε must be finite");
        anyhow::ensure!(
            molarity.is_finite() && molarity >= 0.0,
            "cosolute molarity must be finite and non-negative"
        );
        Ok(Self { epsilon, molarity })
    }

    pub const fn epsilon(&self) -> f64 {
        self.epsilon
    }

    pub const fn molarity(&self) -> f64 {
        self.molarity
    }

    /// Energy per contact area (kJ·mol⁻¹·Å⁻²). Negative for ε > 0: burying
    /// surface removes its cosolute cost, so an excluded cosolute attracts.
    pub fn energy_per_area(&self) -> f64 {
        -self.epsilon * self.molarity
    }

    pub fn is_active(&self) -> bool {
        self.energy_per_area() != 0.0
    }
}

impl std::fmt::Display for CosoluteContact {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (epsilon, molarity) = (self.epsilon, self.molarity);
        write!(f, "ε = {epsilon} kJ·mol⁻¹·Å⁻²·M⁻¹, C₃ = {molarity} M")
    }
}

/// What a scan holds of the cosolute contact term. One enum, so a scan can
/// never carry areas for a term it already includes.
#[derive(Clone, Debug, Default)]
pub enum ScanContact {
    #[default]
    None,
    /// Areas on the scan's own table, for any (ε, C₃) at run time.
    Areas(Box<ContactTable>),
    /// Already in table, PMF and B₂₂; a further term would count twice.
    /// `weight` keeps the areas' weighting, which gives ε its meaning.
    Applied {
        cosolute: CosoluteContact,
        weight: ContactWeight,
    },
}

impl ScanContact {
    pub fn areas(&self) -> Option<&ContactTable> {
        match self {
            Self::Areas(table) => Some(table),
            _ => None,
        }
    }

    /// Whether its areas, or those of an applied term, are weighted per bead
    /// pair.
    pub fn is_weighted(&self) -> bool {
        !self.weight().is_uniform()
    }

    /// The weighting of its areas or applied term; uniform if it has neither.
    pub fn weight(&self) -> ContactWeight {
        match self {
            Self::None => ContactWeight::Uniform,
            Self::Areas(table) => table.settings().weight,
            Self::Applied { weight, .. } => *weight,
        }
    }

    pub fn applied(&self) -> Option<CosoluteContact> {
        match self {
            Self::Applied { cosolute, .. } => Some(*cosolute),
            _ => None,
        }
    }
}

/// Contact areas (Å²) tabulated on a scan table's own layout, up to the
/// distance where bodies can no longer touch.
#[derive(Clone, Debug)]
pub struct ContactTable {
    settings: ContactSettings,
    areas: Table6DAdaptive<f32>,
    /// Separation (Å) beyond which no two beads can touch.
    reach: f64,
    /// Largest tabulated area (Å²), to bound the contact energy.
    max_area: f64,
}

/// Poses per [`ContactPass::step`] on the CPU: a fraction of a second even
/// unthreaded.
const POSES_PER_STEP: usize = 64;
/// Poses per step on a GPU, a fraction of a second for a protein dimer; a
/// browser regains control between steps.
const GPU_POSES_PER_STEP: usize = 1 << 14;

/// The second scan pass, a few poses at a time, so a caller can stay
/// responsive. It owns its geometry; [`ScanArchive::finish_contact`] takes
/// it back. Dropping it cancels.
pub struct ContactPass {
    evaluator: AreaEvaluator,
    settings: ContactSettings,
    reach: f64,
    twist: icotable::Twist,
    pass: CompanionPass,
    /// Areas of the current slab so far.
    slab: Vec<f64>,
}

impl ContactPass {
    /// One tessellation per pose of `base` below `skip_above` and within
    /// reach, on the coarser of each slab's mesh and `max_ndiv`; on a GPU
    /// if there is one.
    async fn new(
        base: &Table6DAdaptive<f32>,
        surface: ContactSurface,
        settings: ContactSettings,
        temperature: f64,
    ) -> Self {
        let reach = surface.r_cutoff();
        let n_r = ((reach - base.rmin) / base.dr).floor().max(0.0) as usize + 1;
        let spec = CompanionSpec {
            n_r,
            max_n_div: settings.max_ndiv,
            max_energy: settings.skip_above * crate::thermal_energy(temperature),
        };
        let evaluator = AreaEvaluator::new(surface).await;
        Self::with_evaluator(base, spec, reach, settings, evaluator)
    }

    /// `evaluator` run on `base`'s poses as `spec` asks; `reach` is where
    /// areas vanish.
    fn with_evaluator(
        base: &Table6DAdaptive<f32>,
        spec: CompanionSpec,
        reach: f64,
        settings: ContactSettings,
        evaluator: AreaEvaluator,
    ) -> Self {
        Self {
            evaluator,
            settings,
            reach,
            twist: base.twist(),
            pass: base.companion_pass(spec),
            slab: Vec::new(),
        }
    }

    /// Tabulates the next poses; false once none is left.
    ///
    /// # Errors
    /// If the GPU fails; never on the CPU for a pass made here.
    pub async fn step(&mut self) -> Result<bool> {
        let Some(req) = self.pass.next() else {
            return Ok(false);
        };
        let start = self.slab.len();
        let end = req.pairs.len().min(start + self.evaluator.poses_per_step());
        let (twist, r, omega) = (self.twist, req.r, req.omega);
        let dir = |v: usize| Vector3::from(req.vertices[v]);
        let poses: Vec<PoseParams> = req.pairs[start..end]
            .iter()
            .map(|&[i, j]| PoseParams::new(twist, r, omega, &dir(i), &dir(j)))
            .collect();
        let values = self.evaluator.areas(&poses).await?;
        self.slab.extend(storable(values)?);
        if self.slab.len() == req.pairs.len() {
            self.pass.submit(&self.slab)?;
            self.slab.clear();
        }
        Ok(true)
    }

    /// Poses tabulated so far, and in all.
    pub fn progress(&self) -> (usize, usize) {
        let (done, total) = self.pass.progress();
        (done + self.slab.len(), total)
    }

    /// [`step`](Self::step), then reports it; false once none are left.
    ///
    /// # Errors
    /// If `on_progress` cancels, or the GPU fails.
    pub(crate) async fn step_reporting(
        &mut self,
        on_progress: OnContactProgress<'_>,
    ) -> Result<bool> {
        if !self.step().await? {
            return Ok(false);
        }
        if let Some(report) = on_progress {
            let (done, total) = self.progress();
            anyhow::ensure!(report(done, total).is_continue(), "Scan cancelled");
        }
        Ok(true)
    }

    /// Steps to the end, reporting each step.
    ///
    /// # Errors
    /// If `on_progress` cancels, or the GPU fails.
    #[cfg(not(target_arch = "wasm32"))]
    async fn run(&mut self, on_progress: OnContactProgress<'_>) -> Result<()> {
        while self.step_reporting(on_progress).await? {}
        Ok(())
    }

    /// The finished table, on `base`, the table the pass came from.
    fn finish(self, base: &Table6DAdaptive<f32>) -> Result<ContactTable> {
        let areas = self.pass.finish(base)?;
        Ok(ContactTable::new(self.settings, areas, self.reach))
    }
}

impl ContactTable {
    fn new(settings: ContactSettings, areas: Table6DAdaptive<f32>, reach: f64) -> Self {
        let max_area = areas.data.iter().copied().fold(0.0, f32::max).into();
        Self {
            settings,
            areas,
            reach,
            max_area,
        }
    }

    /// `area` on `base`'s poses as `spec` asks, in one go.
    #[cfg(test)]
    pub(crate) fn tabulate(
        base: &Table6DAdaptive<f32>,
        spec: CompanionSpec,
        reach: f64,
        settings: ContactSettings,
        on_progress: OnContactProgress,
        area: impl Fn(PoseParams) -> f64 + Send + Sync + 'static,
    ) -> Result<Self> {
        let evaluator = AreaEvaluator::Fixed(Box::new(area));
        let mut pass = ContactPass::with_evaluator(base, spec, reach, settings, evaluator);
        pollster::block_on(pass.run(on_progress))?;
        pass.finish(base)
    }

    /// Inverse of [`areas_bytes`](Self::areas_bytes), checked against the
    /// table it must have been tabulated on.
    ///
    /// # Errors
    /// If the bytes are corrupt or the layout differs from `base`'s.
    pub fn restore(
        settings: ContactSettings,
        reach: f64,
        bytes: &[u8],
        base: &Table6DAdaptive<f32>,
    ) -> Result<Self> {
        anyhow::ensure!(reach.is_finite() && reach >= 0.0, "invalid contact reach");
        let areas = Table6DAdaptive::from_bytes(bytes)?;
        base.check_companion(&areas).context("contact table")?;
        Ok(Self::new(settings, areas, reach))
    }

    /// Separation (Å) beyond which no two beads can touch.
    pub fn reach(&self) -> f64 {
        self.reach
    }

    /// Gzipped bincode of the area table.
    ///
    /// # Errors
    /// If serialization fails.
    pub fn areas_bytes(&self) -> Result<Vec<u8>> {
        self.areas.to_bytes()
    }

    pub fn settings(&self) -> &ContactSettings {
        &self.settings
    }

    /// Lowest and highest contact energy (kJ/mol) `cosolute` gives over the
    /// tabulated areas, to show how large the term is.
    fn energy_range(&self, cosolute: CosoluteContact) -> (f64, f64) {
        let min_area = self
            .areas
            .data
            .iter()
            .copied()
            .fold(f32::INFINITY, f32::min);
        let [a, b] =
            [f64::from(min_area), self.max_area].map(|area| cosolute.energy_per_area() * area);
        (a.min(b), a.max(b))
    }

    /// `base` with the cosolute's contact energy added per pose. Scalar slabs
    /// take the Boltzmann average at `temperature` (K), as the contact area
    /// within one need not be as flat as the energy.
    ///
    /// # Errors
    /// If this table was not tabulated on `base`.
    pub fn merged(
        &self,
        base: &Table6DAdaptive<f32>,
        cosolute: CosoluteContact,
        temperature: f64,
    ) -> Result<Table6DAdaptive<f32>> {
        let beta = 1.0 / crate::thermal_energy(temperature);
        base.add_scaled(&self.areas, cosolute.energy_per_area() as f32, beta)
    }
}

impl ScanArchive {
    /// The second scan pass in one go: tabulate contact areas on this
    /// scan's table.
    ///
    /// # Errors
    /// If the settings are invalid for these bodies' atom kinds, or
    /// `on_progress` cancels the pass, or the scan has its term already applied.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn tabulate_contact(
        &mut self,
        settings: &ContactSettings,
        bodies: [&Structure; 2],
        kinds: &[AtomKind],
        on_progress: OnContactProgress,
    ) -> Result<()> {
        self.refuse_applied()?;
        let [a, b] = bodies;
        let surface = ContactSurface::new(a, b, kinds, settings)?;
        let mut pass = pollster::block_on(self.contact_pass(surface, settings.clone()));
        pollster::block_on(pass.run(on_progress))?;
        self.finish_contact(pass)
    }

    /// The second scan pass of `surface`, made with `settings`, to step and
    /// hand back to [`finish_contact`](Self::finish_contact).
    pub(crate) async fn contact_pass(
        &self,
        surface: ContactSurface,
        settings: ContactSettings,
    ) -> ContactPass {
        let temperature = self.settings.temperature;
        ContactPass::new(&self.table, surface, settings, temperature).await
    }

    /// Keeps a finished `pass` as this scan's contact table.
    ///
    /// # Errors
    /// If `pass` is unfinished or came from another scan, or the scan has
    /// its term already applied.
    pub(crate) fn finish_contact(&mut self, pass: ContactPass) -> Result<()> {
        self.refuse_applied()?;
        let table = pass.finish(&self.table)?;
        log::info!("Tabulated contact areas up to R = {:.1} Å", table.reach);
        self.contact = ScanContact::Areas(Box::new(table));
        if let Some(warning) = self.contact_warning() {
            log::warn!("{warning}");
        }
        Ok(())
    }

    /// The scan table with `cosolute`'s contact energy added per pose; the
    /// table itself when the cosolute is off. Quiet, as results such as
    /// binding modes are derived again on every session save; the CLI
    /// reports the term once, in `ContactArgs::resolve`.
    ///
    /// # Errors
    /// If the cosolute is on but the scan has no contact table.
    pub fn table_with(&self, cosolute: CosoluteContact) -> Result<Cow<'_, Table6DAdaptive<f32>>> {
        let Some(contact) = self.contact_for(cosolute)? else {
            return Ok(Cow::Borrowed(&self.table));
        };
        let temperature = self.settings.temperature;
        Ok(Cow::Owned(contact.merged(
            &self.table,
            cosolute,
            temperature,
        )?))
    }

    /// This scan with `cosolute` baked into table, PMF and B₂₂, for loaders
    /// that cannot add the term themselves; identity when the cosolute is off.
    ///
    /// # Errors
    /// If the cosolute is on but the scan has no contact areas, or B₂₂
    /// cannot be integrated.
    pub fn with_contact(&self, cosolute: CosoluteContact) -> Result<ScanArchive> {
        let Some(areas) = self.contact_for(cosolute)? else {
            return Ok(self.clone());
        };
        let kt = crate::thermal_energy(self.settings.temperature);
        let (lo, hi) = areas.energy_range(cosolute);
        log::debug!(
            "Contact energy −ε·C₃·A spans {lo:.2} to {hi:.2} kJ/mol ({:.2} to {:.2} kT)",
            lo / kt,
            hi / kt
        );
        // Through the runtime paths, so a baked scan cannot drift from them.
        let (points, virial) = self.thermodynamics(cosolute)?;
        // Every field named, so a new one needs a decision here.
        Ok(ScanArchive {
            settings: self.settings.clone(),
            backend: self.backend,
            table: self.table_with(cosolute)?.into_owned(),
            bodies: self.bodies.clone(),
            points,
            virial,
            topology_yaml: self.topology_yaml.clone(),
            contact: ScanContact::Applied {
                cosolute,
                weight: areas.settings().weight,
            },
        })
    }

    /// The caveats of `cosolute` on this scan: [`contact_warning`](Self::contact_warning)
    /// and [`cosolute_warning`](Self::cosolute_warning).
    pub fn contact_warnings(&self, cosolute: CosoluteContact) -> Vec<String> {
        [self.contact_warning(), self.cosolute_warning(cosolute)]
            .into_iter()
            .flatten()
            .collect()
    }

    /// The contact table an active `cosolute` needs, or `None` when it is off.
    /// The one place a term is added, so it can never be added twice.
    fn contact_for(&self, cosolute: CosoluteContact) -> Result<Option<&ContactTable>> {
        if !cosolute.is_active() {
            return Ok(None);
        }
        match &self.contact {
            ScanContact::Areas(table) => Ok(Some(table)),
            ScanContact::Applied { cosolute, .. } => Err(already_applied(*cosolute)),
            ScanContact::None => {
                anyhow::bail!("a cosolute contact term needs a scan made with --contact")
            }
        }
    }

    /// Fails if the term is already in the table, PMF and B₂₂, which neither
    /// a second term nor new areas may then touch.
    fn refuse_applied(&self) -> Result<()> {
        self.contact
            .applied()
            .map_or(Ok(()), |c| Err(already_applied(c)))
    }

    /// Set if bodies can still touch beyond `rmax`, where the tail fit takes
    /// over without a contact term.
    fn contact_warning(&self) -> Option<String> {
        let reach = self.contact.areas()?.reach;
        (reach > self.table.rmax).then(|| {
            format!(
                "Contacts can occur out to R = {reach:.1} Å, beyond R_max = {:.1} Å; \
                 raise R_max to include them in the cosolute term",
                self.table.rmax
            )
        })
    }

    /// Set if `cosolute` attracts enough to revive poses the contact pass
    /// skipped as too repulsive, which then miss their contact energy: when
    /// the largest tabulated area lowers a pose by over half the threshold.
    fn cosolute_warning(&self, cosolute: CosoluteContact) -> Option<String> {
        let contact = self.contact.areas()?;
        let kt = crate::thermal_energy(self.settings.temperature);
        let deepest = -cosolute.energy_per_area() * contact.max_area / kt;
        let skip = contact.settings.skip_above;
        (deepest > 0.5 * skip).then(|| {
            format!(
                "ε·C₃ lowers contact poses by up to {deepest:.0} kT, but poses above \
                 {skip:.0} kT got no contact area, so attraction is underestimated; \
                 rescan with a higher contact skip threshold"
            )
        })
    }

    /// PMF and B₂₂ with `cosolute`'s contact energy included: the stored
    /// result plus the shift the contact term makes in the tabulated free
    /// energy, so an inactive cosolute returns the stored result exactly.
    ///
    /// # Errors
    /// If the contact table does not match the scan table, or B₂₂ cannot be
    /// integrated.
    pub fn thermodynamics(
        &self,
        cosolute: CosoluteContact,
    ) -> Result<(Vec<PmfPoint>, VirialCoeff)> {
        let Some(contact) = self.contact_for(cosolute)? else {
            return Ok((self.points.clone(), self.virial.clone()));
        };
        let merged = contact.merged(&self.table, cosolute, self.settings.temperature)?;
        let temperature = self.settings.temperature;
        let mut points = self.points.clone();
        for point in &mut points {
            let ri = ((f64::from(point.r) - self.table.rmin) / self.table.dr).round() as usize;
            if ri >= contact.areas.n_r {
                continue;
            }
            let shifted = PmfPoint::new(0.0, &bin_sample(&merged, ri, temperature));
            let unshifted = PmfPoint::new(0.0, &bin_sample(&self.table, ri, temperature));
            if let (Some(a), Some(b)) = (shifted, unshifted) {
                point.free_energy += a.free_energy - b.free_energy;
                point.mean_energy += a.mean_energy - b.mean_energy;
                point.energy_variance += a.energy_variance - b.energy_variance;
            }
        }
        let virial = self.virial.with_pmf(&points)?;
        Ok((points, virial))
    }
}

fn already_applied(applied: CosoluteContact) -> anyhow::Error {
    anyhow::anyhow!("this scan has a cosolute contact term already applied ({applied})")
}

/// Boltzmann sample over one R-bin of a table, solid-angle weighted.
///
/// Repulsive slabs are left out: they are identical in any two tables being
/// compared, so their weight cancels in a difference.
fn bin_sample(table: &Table6DAdaptive<f32>, ri: usize, temperature: f64) -> Sample {
    let mut sample = Sample::default();
    match table.energies_at_r(ri) {
        Some((energies, level)) => {
            let (n_v, n_omega) = (level.n_vertices, table.n_omega);
            for (vi, wi) in level.weights.iter().enumerate() {
                for (vj, wj) in level.weights.iter().enumerate() {
                    for oi in 0..n_omega {
                        let u = energies[(vi * n_v + vj) * n_omega + oi];
                        if u.is_finite() {
                            sample += Sample::new(u, temperature, wi * wj);
                        }
                    }
                }
            }
        }
        // Only Scalar and Repulsive slabs here, so each Scalar slab counts once.
        None => {
            for res in &table.slab_res[ri * table.n_omega..(ri + 1) * table.n_omega] {
                if let SlabResolution::Scalar(u) = res {
                    sample += Sample::new(f64::from(*u), temperature, 1.0);
                }
            }
        }
    }
    sample
}

/// Every pose of the first `n_r` R-bins, on the table's own meshes.
#[cfg(test)]
pub(crate) fn every_pose(n_r: usize) -> CompanionSpec {
    CompanionSpec {
        n_r,
        max_n_div: usize::MAX,
        max_energy: f64::INFINITY,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faunus::topology::Topology;

    /// LEU and ILE carry λ; LYS has none.
    pub(super) fn topology() -> Topology {
        let mut top = Topology::from_str_partial(
            "atoms:
  - {name: LEU, mass: 1.0, sigma: 6.0, hydrophobicity: !Lambda 0.6}
  - {name: ILE, mass: 1.0, sigma: 6.0, hydrophobicity: !Lambda 0.9}
  - {name: ONE, mass: 1.0, sigma: 6.0, hydrophobicity: !Lambda 1.0}
  - {name: ALA, mass: 1.0, sigma: 6.0, hydrophobicity: !Lambda 0.0}
  - {name: LYS, mass: 1.0, sigma: 6.0}
",
        )
        .unwrap();
        top.finalize_atoms().unwrap();
        top
    }

    /// One bead each, at the mass centres.
    fn surface(kind_b: &str, selection: &str) -> Result<ContactSurface> {
        let settings = ContactSettings {
            selection: selection.into(),
            ..Default::default()
        };
        surface_with("LEU", kind_b, &settings)
    }

    fn surface_with(
        kind_a: &str,
        kind_b: &str,
        settings: &ContactSettings,
    ) -> Result<ContactSurface> {
        let top = topology();
        let bead =
            |name: &str| Structure::from_xyz_str(&format!("1\n\n{name} 0 0 0\n"), top.atomkinds());
        ContactSurface::new(&bead(kind_a)?, &bead(kind_b)?, top.atomkinds(), settings)
    }

    fn lambda_settings(selection: &str) -> ContactSettings {
        ContactSettings {
            selection: selection.into(),
            weight: ContactWeight::Lambda,
            ..Default::default()
        }
    }

    // Invariant: uniform weighting, and λ = 1 everywhere, leave the area
    // unchanged.
    #[test]
    fn uniform_and_unit_lambda_match_the_unweighted_area() {
        let plain = surface("LEU", "hydrophobic").unwrap().area(&at(6.0));
        let uniform = ContactSettings {
            weight: ContactWeight::Uniform,
            ..Default::default()
        };
        assert_eq!(
            surface_with("LEU", "LEU", &uniform).unwrap().area(&at(6.0)),
            plain
        );
        let one = surface_with("ONE", "ONE", &lambda_settings("all")).unwrap();
        assert_eq!(one.area(&at(6.0)), plain);
    }

    // Invariant: every selected kind present needs a λ; unselected ones don't.
    #[test]
    fn missing_lambda_is_named_only_when_selected() {
        let refused = surface_with("LEU", "LYS", &lambda_settings("all")).unwrap_err();
        assert!(format!("{refused:#}").contains("LYS"), "{refused:#}");
        let top = topology();
        let leu = Structure::from_xyz_str("1\n\nLEU 0 0 0\n", top.atomkinds()).unwrap();
        let leu_lys =
            Structure::from_xyz_str("2\n\nLEU 0 0 0\nLYS 0 0 8\n", top.atomkinds()).unwrap();
        let settings = lambda_settings("atomtype LEU");
        assert!(ContactSurface::new(&leu, &leu_lys, top.atomkinds(), &settings).is_ok());
    }

    // Invariant: a negative λ is refused naming its kind, like a missing one.
    #[test]
    fn negative_lambda_is_named() {
        let mut top = Topology::from_str_partial(
            "atoms:\n  - {name: NEG, mass: 1.0, sigma: 6.0, hydrophobicity: !Lambda -0.2}\n",
        )
        .unwrap();
        top.finalize_atoms().unwrap();
        let s = Structure::from_xyz_str("1\n\nNEG 0 0 0\n", top.atomkinds()).unwrap();
        let err =
            ContactSurface::new(&s, &s, top.atomkinds(), &lambda_settings("all")).unwrap_err();
        assert!(format!("{err:#}").contains("NEG"), "{err:#}");
    }

    // Invariant: settings without "weight" read as uniform; lambda round-trips.
    #[test]
    fn weight_reads_uniform_when_absent() {
        let old: ContactSettings = serde_json::from_str(r#"{"selection": "all"}"#).unwrap();
        assert_eq!(old.weight, ContactWeight::Uniform);
        let json = serde_json::to_string(&lambda_settings("all")).unwrap();
        let back: ContactSettings = serde_json::from_str(&json).unwrap();
        assert_eq!(back.weight, ContactWeight::Lambda);
    }

    // Invariant: some selected bead has λ > 0, else every area is zero.
    #[test]
    fn all_zero_lambda_is_refused() {
        let refused = surface_with("ALA", "ALA", &lambda_settings("hydrophobic")).unwrap_err();
        assert!(format!("{refused:#}").contains("zero"), "{refused:#}");
    }

    /// LEU (λ 0.6) against ILE (λ 0.9): the pair counts at their mean, 0.75.
    #[test]
    fn lambda_weights_a_pair_by_its_mean() {
        let plain = surface("ILE", "hydrophobic").unwrap().area(&at(6.0));
        let weighted = surface_with("LEU", "ILE", &lambda_settings("hydrophobic")).unwrap();
        assert!((weighted.area(&at(6.0)) - 0.75 * plain).abs() < 1e-12 * plain);
    }

    fn at(r: f64) -> PoseParams {
        let (a, b) = (Vector3::new(0.0, 0.0, 1.0), Vector3::new(0.6, 0.0, 0.8));
        PoseParams::new(icotable::Twist::Legacy, r, 0.3, &a, &b)
    }

    /// Two probe-inflated spheres, R = 3 + 1.4 Å, at d = 6 Å meet on the
    /// radical-plane disc of radius² 4.4² − 3² = 10.36 Å².
    #[test]
    fn two_selected_beads_meet_on_the_radical_disc() {
        let area = surface("LEU", "hydrophobic").unwrap().area(&at(6.0));
        assert!((area - 32.546_899).abs() < 1e-3, "{area}");
    }

    // Hydrophobic picks LEU, not LYS; a body with nothing picked is refused,
    // else ε would silently change nothing.
    #[test]
    fn hydrophobic_default_picks_leu_not_lys() {
        let refused = surface("LYS", "hydrophobic").unwrap_err();
        assert!(format!("{refused:#}").contains("molecule 2"), "{refused:#}");
    }

    // Invariant I1: new areas on a baked scan would hide its applied term,
    // letting a second one in; the marker survives the refusal.
    #[test]
    fn tabulating_contact_on_an_applied_scan_is_refused() {
        use super::thermodynamics_tests::with_area;
        let cosolute = CosoluteContact::new(0.02, 0.5).unwrap();
        let mut scan = with_area(50.0).with_contact(cosolute).unwrap();
        let top = topology();
        let leu = Structure::from_xyz_str("1\n\nLEU 0 0 0\n", top.atomkinds()).unwrap();
        let settings = ContactSettings::default();
        let refused = scan.tabulate_contact(&settings, [&leu, &leu], top.atomkinds(), None);
        let message = format!("{:#}", refused.unwrap_err());
        assert!(message.contains("already applied"), "{message}");
        assert_eq!(scan.contact.applied(), Some(cosolute));
    }

    // Invariant: every stored area is finite in the table's f32, else the
    // term would silently turn infinite downstream.
    #[test]
    fn area_beyond_f32_is_refused() {
        let base = crate::archive::tests::archive().table;
        let tabulate = |a: f64| {
            let settings = ContactSettings::default();
            ContactTable::tabulate(&base, every_pose(1), 0.0, settings, None, move |_| a)
        };
        let refused = tabulate(1e39).unwrap_err();
        assert!(format!("{refused:#}").contains("f32"), "{refused:#}");
        assert!(tabulate(f64::INFINITY).is_err());
        assert!(tabulate(1e38).is_ok());
    }

    /// The cutoff must not drop a touching pair: just inside it the inflated
    /// spheres still overlap.
    #[test]
    fn cutoff_is_conservative() {
        let s = surface("LEU", "hydrophobic").unwrap();
        assert!(s.area(&at(s.r_cutoff() - 0.05)) > 0.0);
        assert_eq!(s.area(&at(s.r_cutoff() + 0.05)), 0.0);
    }
}

#[cfg(test)]
pub(crate) mod thermodynamics_tests {
    use super::*;
    use crate::archive::tests::archive;

    /// The fixture archive with area `a` at every pose of its first R-bin.
    pub(crate) fn with_area(a: f64) -> ScanArchive {
        let mut archive = archive();
        let table = ContactTable::tabulate(
            &archive.table,
            every_pose(1),
            0.0,
            ContactSettings::default(),
            None,
            move |_| a,
        );
        archive.contact = ScanContact::Areas(Box::new(table.unwrap()));
        archive
    }

    // Only an attraction that could revive skipped poses (over half the
    // 20 kT threshold) warns: 0.1·1000 Å² ≈ 40 kT does, 0.4 kT and repulsion
    // don't.
    #[test]
    fn strong_attraction_warns_of_skipped_poses() {
        let archive = with_area(1000.0);
        let warns = |eps| archive.cosolute_warning(CosoluteContact::new(eps, 1.0).unwrap());
        assert!(warns(0.1).is_some_and(|w| w.contains("20 kT")));
        assert!(warns(0.001).is_none());
        assert!(warns(-0.1).is_none());
    }

    // A session may give ε alone; C₃ then is the documented 1 M.
    #[test]
    fn molarity_defaults_to_one_molar_in_input() {
        let c: CosoluteContact =
            serde_json::from_str(r#"{"epsilon/kJ·mol⁻¹·Å⁻²·M⁻¹": 0.02}"#).unwrap();
        assert_eq!((c.epsilon(), c.molarity()), (0.02, 1.0));
    }

    // A cancel from the progress callback ends the pass with an error.
    #[test]
    fn cancelled_pass_is_an_error() {
        let archive = archive();
        let cancel = |_, _| ControlFlow::Break(());
        let table = ContactTable::tabulate(
            &archive.table,
            every_pose(1),
            0.0,
            ContactSettings::default(),
            Some(&cancel),
            |_| 1.0,
        );
        assert!(table.is_err());
    }

    // ε·C₃ = 0 returns the stored result, bit for bit.
    #[test]
    fn zero_epsilon_is_identity() {
        let archive = with_area(50.0);
        let (points, virial) = archive
            .thermodynamics(CosoluteContact::new(0.0, 1.0).unwrap())
            .unwrap();
        assert_eq!(format!("{points:?}"), format!("{:?}", archive.points));
        assert_eq!(virial.b2(), archive.virial.b2());
    }

    // A uniform area shifts w by exactly −ε·C₃·A in that bin only.
    #[test]
    fn uniform_area_shifts_w_by_minus_eps_c_a() {
        let archive = with_area(50.0);
        let cosolute = CosoluteContact::new(0.02, 0.5).unwrap();
        let (points, _) = archive.thermodynamics(cosolute).unwrap();
        let kt = crate::thermal_energy(298.15);
        let expected = archive.points[0].free_energy as f64 - 0.02 * 0.5 * 50.0 / kt;
        assert!(
            (points[0].free_energy as f64 - expected).abs() < 1e-5,
            "{points:?}"
        );
        assert_eq!(points[1].free_energy, archive.points[1].free_energy);
    }

    // An excluded cosolute (ε > 0) attracts.
    #[test]
    fn positive_epsilon_is_attractive() {
        let archive = with_area(50.0);
        let (_, virial) = archive
            .thermodynamics(CosoluteContact::new(0.02, 0.5).unwrap())
            .unwrap();
        assert!(virial.b2() < archive.virial.b2());
    }

    // Invariant I3: at a mesh node the baked table is base + (−ε·C₃)·A.
    #[test]
    fn exported_table_at_mesh_node_is_base_plus_contact() {
        let archive = with_area(50.0);
        let cosolute = CosoluteContact::new(0.02, 0.5).unwrap();
        let exported = archive.with_contact(cosolute).unwrap();
        let (base, _) = archive.table.energies_at_r(0).unwrap();
        let (baked, _) = exported.table.energies_at_r(0).unwrap();
        for (b, e) in base.iter().zip(&baked) {
            assert!((e - (b - 0.02 * 0.5 * 50.0)).abs() < 1e-5, "{b} → {e}");
        }
        let (far, _) = exported.table.energies_at_r(1).unwrap();
        assert_eq!(far, archive.table.energies_at_r(1).unwrap().0);
    }

    // Invariant I4: a baked scan read with the term off equals the runtime
    // merge of the original.
    #[test]
    fn exported_scan_equals_runtime_merge() {
        let archive = with_area(50.0);
        let (on, off) = (
            CosoluteContact::new(0.02, 0.5).unwrap(),
            CosoluteContact::default(),
        );
        let exported = archive.with_contact(on).unwrap();
        let bytes = |t: &Table6DAdaptive<f32>| t.to_bytes().unwrap();
        assert_eq!(
            bytes(&exported.table_with(off).unwrap()),
            bytes(&archive.table_with(on).unwrap())
        );
        let (points, virial) = exported.thermodynamics(off).unwrap();
        let (expected_points, expected_virial) = archive.thermodynamics(on).unwrap();
        assert_eq!(format!("{points:?}"), format!("{expected_points:?}"));
        assert_eq!(virial.b2(), expected_virial.b2());
    }

    // Invariant I1: a baked scan keeps the term, not the areas.
    #[test]
    fn export_drops_areas_and_records_term() {
        let cosolute = CosoluteContact::new(0.02, 0.5).unwrap();
        let exported = with_area(50.0).with_contact(cosolute).unwrap();
        assert!(
            matches!(exported.contact, ScanContact::Applied { cosolute: c, .. } if c == cosolute)
        );
    }

    // Invariant I2: an active term on a baked scan fails on every path; off,
    // the baked results come back.
    #[test]
    fn applying_twice_is_an_error() {
        let cosolute = CosoluteContact::new(0.02, 0.5).unwrap();
        let exported = with_area(50.0).with_contact(cosolute).unwrap();
        let again = CosoluteContact::new(0.01, 1.0).unwrap();
        let errors = [
            exported.with_contact(again).err(),
            exported.table_with(again).err(),
            exported.thermodynamics(again).err(),
        ];
        for error in errors {
            let message = format!("{:#}", error.expect("must fail"));
            assert!(message.contains("already applied"), "{message}");
            assert!(message.contains(&cosolute.to_string()), "{message}");
        }
        let off = CosoluteContact::default();
        assert!(exported.with_contact(off).is_ok());
        assert!(exported.table_with(off).is_ok());
        assert!(exported.thermodynamics(off).is_ok());
    }

    // Invariant I5: an inactive term changes nothing and keeps the areas.
    #[test]
    fn inactive_export_is_identity() {
        let archive = with_area(50.0);
        let exported = archive.with_contact(CosoluteContact::default()).unwrap();
        assert_eq!(
            exported.table.to_bytes().unwrap(),
            archive.table.to_bytes().unwrap()
        );
        assert_eq!(
            format!("{:?}", exported.points),
            format!("{:?}", archive.points)
        );
        assert_eq!(exported.virial.b2(), archive.virial.b2());
        assert!(exported.contact.areas().is_some());
    }

    #[test]
    fn export_without_areas_is_an_error() {
        let error = archive()
            .with_contact(CosoluteContact::new(0.02, 0.5).unwrap())
            .unwrap_err();
        assert!(format!("{error:#}").contains("--contact"), "{error:#}");
    }

    // The logged range spans the tabulated areas, ordered for either sign of ε.
    #[test]
    fn contact_energy_range_spans_tabulated_areas() {
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let alternating = move |_| {
            let n = calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n.is_multiple_of(2) {
                10.0
            } else {
                40.0
            }
        };
        let base = archive().table;
        let spec = every_pose(1);
        let settings = ContactSettings::default();
        let table = ContactTable::tabulate(&base, spec, 0.0, settings, None, alternating).unwrap();
        let close = |eps, (lo_want, hi_want): (f64, f64)| {
            let (lo, hi) = table.energy_range(CosoluteContact::new(eps, 0.5).unwrap());
            assert!(
                (lo - lo_want).abs() < 1e-12 && (hi - hi_want).abs() < 1e-12,
                "{lo} {hi}"
            );
        };
        close(0.02, (-0.4, -0.1));
        close(-0.02, (0.1, 0.4));
    }

    #[test]
    fn negative_molarity_is_refused() {
        assert!(CosoluteContact::new(0.02, -0.1).is_err());
    }
}

#[cfg(test)]
mod scalar_slab_tests {
    use super::*;
    use crate::archive::tests::archive;
    use crate::AdaptiveBuilder;

    /// Base energies `amplitude·(a_x − 2b_y)` kJ/mol: zero makes every slab
    /// Scalar, a tiny non-zero one keeps them Mesh at the same vertices.
    fn base(amplitude: f64) -> Table6DAdaptive<f32> {
        let beta = 1.0 / crate::thermal_energy(298.15);
        let mut builder =
            AdaptiveBuilder::new(5.0, 7.0, 1.0, std::f64::consts::TAU / 4.0, 1, 1e-9, beta);
        for ri in 0..builder.n_r() {
            let verts = builder.vertex_directions(builder.current_level()).to_vec();
            let data: Vec<f64> = verts
                .iter()
                .flat_map(|a| verts.iter().map(move |b| amplitude * (a[0] - 2.0 * b[1])))
                .collect();
            for oi in 0..builder.n_omega() {
                builder.set_slab(ri, oi, &data);
            }
            builder.finish_r_slice(ri);
        }
        builder.build()
    }

    fn shift(table: Table6DAdaptive<f32>) -> f64 {
        let mut archive = archive();
        archive.table = table;
        // Contact only when A faces B along +z: strongly anisotropic, as near contact.
        let table = ContactTable::tabulate(
            &archive.table,
            every_pose(1),
            0.0,
            ContactSettings::default(),
            None,
            |p| 100.0 * (p.separation().z / p.r()).max(0.0).powi(4),
        );
        archive.contact = ScanContact::Areas(Box::new(table.unwrap()));
        let (points, _) = archive
            .thermodynamics(CosoluteContact::new(0.1, 1.0).unwrap())
            .unwrap();
        f64::from(points[0].free_energy - archive.points[0].free_energy)
    }

    // Energies must combine per pose before the Boltzmann average. Whether the
    // *base* energy happened to be isotropic enough to store as Scalar must not
    // change the contact term's shift of w(R).
    #[test]
    fn contact_shift_does_not_depend_on_base_slab_classification() {
        let (scalar, mesh) = (base(0.0), base(1e-4));
        assert!(matches!(scalar.slab_res[0], SlabResolution::Scalar(_)));
        assert!(matches!(mesh.slab_res[0], SlabResolution::Mesh { .. }));
        let (s, m) = (shift(scalar), shift(mesh));
        assert!(
            (s - m).abs() < 0.05,
            "Scalar base: Δw = {s} kT, Mesh base: Δw = {m} kT"
        );
    }
}

#[cfg(test)]
mod truncation_tests {
    use super::*;
    use crate::archive::tests::archive;
    use faunus::topology::Topology;

    // Beyond rmax the tail fit carries no contact term, so a scan whose bodies
    // can still touch there must say so. Lysozyme: r_cutoff ≈ 61.4 Å, rmax 60 Å.
    #[test]
    fn contact_term_is_not_silently_truncated_at_rmax() {
        let mut top =
            Topology::from_str_partial("atoms:\n  - {name: LEU, mass: 1.0, sigma: 6.0}\n").unwrap();
        top.finalize_atoms().unwrap();
        let bead = Structure::from_xyz_str("1\n\nLEU 0 0 0\n", top.atomkinds()).unwrap();
        let mut scan = archive(); // rmax = 7 Å; single beads touch up to 8.8 Å
        scan.tabulate_contact(
            &ContactSettings::default(),
            [&bead, &bead],
            top.atomkinds(),
            None,
        )
        .unwrap();
        let warning = scan.contact_warning();
        assert!(
            warning.as_deref().is_some_and(|w| w.contains("8.8")),
            "{warning:?}"
        );
    }
}

#[cfg(test)]
mod gpu_tests {
    use super::*;
    use crate::AdaptiveBuilder;
    use faunus::topology::Topology;

    /// A cluster of seven beads, centre plus six at ±3 Å, centre picked.
    fn cluster(top: &Topology) -> Structure {
        let xyz =
            "7\n\nLEU 0 0 0\nLYS 3 0 0\nLYS -3 0 0\nLEU 0 3 0\nLYS 0 -3 0\nLYS 0 0 3\nLEU 0 0 -3\n";
        Structure::from_xyz_str(xyz, top.atomkinds()).unwrap()
    }

    /// A flat-energy table spanning overlap to just out of reach.
    fn base() -> Table6DAdaptive<f32> {
        let beta = 1.0 / crate::thermal_energy(298.15);
        let mut builder =
            AdaptiveBuilder::new(7.0, 18.0, 1.0, std::f64::consts::TAU / 4.0, 1, 1e-9, beta);
        for ri in 0..builder.n_r() {
            let n = builder.vertex_directions(builder.current_level()).len();
            for oi in 0..builder.n_omega() {
                builder.set_slab(ri, oi, &vec![0.0; n * n]);
            }
            builder.finish_r_slice(ri);
        }
        builder.build()
    }

    /// Tabulates `settings` on both backends and checks they agree.
    fn assert_backends_agree(ctx: &GpuContext, top: &Topology, settings: ContactSettings) {
        let body = cluster(top);
        let surface = ContactSurface::new(&body, &body, top.atomkinds(), &settings).unwrap();
        let base = base();
        let table = |evaluator| {
            let spec = every_pose(base.n_r);
            let mut pass = ContactPass::with_evaluator(
                &base,
                spec,
                surface.r_cutoff(),
                settings.clone(),
                evaluator,
            );
            pollster::block_on(pass.run(None)).unwrap();
            pass.finish(&base).unwrap().areas
        };
        let gpu = GpuTwoBody::new(&ctx.device, &ctx.queue, surface.body.clone()).unwrap();
        let cpu = table(AreaEvaluator::Cpu(surface.body.clone()));
        let gpu = table(AreaEvaluator::Gpu(gpu));
        assert!(cpu.data.iter().filter(|&&a| a > 1.0).count() > 100);
        for (c, g) in cpu.data.iter().zip(&gpu.data) {
            let (c, g) = (f64::from(*c), f64::from(*g));
            assert!((g - c).abs() <= 1e-3 * c + 0.05, "GPU {g} vs CPU {c}");
        }
    }

    // Invariant V7: the contact table is the same, to f32 rounding, whichever
    // backend tabulated it.
    #[test]
    fn contact_table_cpu_vs_gpu_agree() {
        let Ok(ctx) = GpuContext::new(Limits::Default) else {
            eprintln!("no GPU adapter: skipping GPU test");
            return;
        };
        let mut top = Topology::from_str_partial(
            "atoms:\n  - {name: LEU, mass: 1.0, sigma: 6.0}\n  - {name: LYS, mass: 1.0, sigma: 5.0}\n",
        )
        .unwrap();
        top.finalize_atoms().unwrap();
        assert_backends_agree(&ctx, &top, ContactSettings::default());
    }

    // Invariant V7 for λ-weighted areas.
    #[test]
    fn weighted_contact_table_cpu_vs_gpu_agree() {
        let Ok(ctx) = GpuContext::new(Limits::Default) else {
            eprintln!("no GPU adapter: skipping GPU test");
            return;
        };
        let settings = ContactSettings {
            weight: ContactWeight::Lambda,
            ..Default::default()
        };
        assert_backends_agree(&ctx, &super::tests::topology(), settings);
    }

    #[test]
    fn weighted_surface_evaluates_on_the_gpu() {
        if GpuContext::new(Limits::Default).is_err() {
            eprintln!("no GPU adapter: skipping GPU test");
            return;
        }
        let top = super::tests::topology();
        let body = cluster(&top);
        let settings = ContactSettings {
            weight: ContactWeight::Lambda,
            ..Default::default()
        };
        let surface = ContactSurface::new(&body, &body, top.atomkinds(), &settings).unwrap();
        let evaluator = pollster::block_on(AreaEvaluator::new(surface));
        assert!(matches!(evaluator, AreaEvaluator::Gpu(_)));
    }
}
