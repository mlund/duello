//! A dynamic run: burn-in, then production frames at a fixed sweep stride,
//! all on the GPU and never blocking.

mod observer;
mod recorder;
mod schedule;

use super::engine::{Engine, Pending};
use super::propagator::{self, DynamicFrame, Propagator, MAX_PENDING_READBACKS};
use super::report::DynamicReport;
use super::spec::{DynamicReference, DynamicSpec};
use super::{within, DynamicsError};
use crate::archive::{CgBody, ScanArchive, ScanSettings};
use crate::backend::gpu_context::{GpuContext, Limits};
use crate::nbody::{Frame, Pose};
use observer::Observer;
use schedule::Schedule;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

/// Dispatches (GPU submissions) that may be unfinished at once; more would
/// only queue work the browser can't cancel, and delay the frames a UI
/// waits for. Each is within a watchdog-sized move budget.
pub(super) const MAX_OUTSTANDING_SUBMISSIONS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Phase {
    BurnIn,
    Production,
    /// The last frame is observed; the report is final.
    Done,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicProgress {
    pub phase: Phase,
    pub submitted_sweeps: u64,
    pub completed_sweeps: u64,
    /// ns of completed sweeps, on the proposal clock.
    pub time: f64,
}

/// How the table is stored on the GPU; icotable's, made serde for saving.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Precision {
    #[default]
    F32,
    /// Half the memory, for tables beyond the GPU's limits.
    F16,
}

impl Precision {
    /// As serde writes it.
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
        }
    }
}

impl From<icotable::gpu::Precision> for Precision {
    fn from(p: icotable::gpu::Precision) -> Self {
        match p {
            icotable::gpu::Precision::F32 => Self::F32,
            icotable::gpu::Precision::F16 => Self::F16,
        }
    }
}

/// What a run puts on the GPU, and the work it has outstanding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GpuStatus {
    pub table_bytes: u64,
    pub precision: Precision,
    pub table_bindings: u32,
    pub total_bytes: u64,
    pub outstanding_submissions: u32,
    pub pending_readbacks: u32,
}

/// A GPU for dynamic runs, with every limit its adapter offers, as large
/// tables need.
#[derive(Clone)]
pub struct Gpu(pub(in crate::dmc) Arc<GpuContext>);

impl Gpu {
    /// # Errors
    /// [`DynamicsError::NoGpu`] without a usable adapter.
    pub async fn request() -> Result<Self, DynamicsError> {
        Self::from_adapter(GpuContext::new_async(Limits::Adapter).await)
    }

    fn from_adapter(gpu: anyhow::Result<GpuContext>) -> Result<Self, DynamicsError> {
        gpu.map(|g| Self(Arc::new(g))).map_err(|e| {
            log::warn!("no GPU for dynamics: {e}");
            DynamicsError::NoGpu
        })
    }

    pub fn limits(&self) -> wgpu::Limits {
        self.0.device.limits()
    }
}

/// What `start` would put on a GPU with `limits`, before any GPU work, so
/// a UI can show it ahead of launch.
///
/// # Errors
/// When the table can't be packed or exceeds `limits`.
pub fn estimate_upload(
    archive: &ScanArchive,
    n_bodies: usize,
    copies: usize,
    limits: &wgpu::Limits,
) -> Result<GpuStatus, DynamicsError> {
    propagator::estimate(&archive.table, n_bodies, copies, limits)
}

/// Everything a run knows besides its engine.
pub(super) struct Setup {
    schedule: Schedule,
    reference: DynamicReference,
    spec: DynamicSpec,
    equilibrated: bool,
    n_bodies: usize,
    box_length: f64,
    body: CgBody,
    settings: ScanSettings,
}

impl Setup {
    /// Checks everything a run can refuse before touching the GPU.
    pub(super) fn new(
        archive: &ScanArchive,
        reference: DynamicReference,
        n_bodies: usize,
        box_length: f64,
        equilibrated: bool,
        spec: DynamicSpec,
    ) -> Result<Self, DynamicsError> {
        // One GPU workgroup per copy, and a dispatch dimension holds 65 535.
        within("copies", spec.copies as f64, 1.0, 65_535.0)?;
        let schedule = Schedule::new(&spec, reference.time_step)?;
        // Runs are counted in moves, which must not overflow.
        let moves = schedule.end() as f64 * n_bodies as f64;
        within("run length (moves)", moves, 0.0, (1u64 << 62) as f64)?;
        Ok(Self {
            schedule,
            reference,
            spec,
            equilibrated,
            n_bodies,
            box_length,
            body: archive.bodies[0].clone(),
            settings: archive.settings.clone(),
        })
    }

    /// mol/L of the bodies in the box.
    fn molarity(&self) -> f64 {
        self.n_bodies as f64 / self.box_length.powi(3) / crate::number_density(1.0)
    }
}

/// Copies of an equilibrated system, propagated by Dynamic MC on the GPU.
pub struct DynamicRun {
    engine: Box<dyn Engine>,
    setup: Setup,
    /// Moves of every copy queued and run: dispatches may end mid-sweep.
    submitted: u64,
    completed: u64,
    /// Index of the next frame to read back.
    next_frame: u64,
    /// Each dispatch's last move, oldest first.
    completions: VecDeque<(u64, Pending<()>)>,
    readbacks: VecDeque<Pending<Vec<DynamicFrame>>>,
    observer: Observer,
    upload: GpuStatus,
    /// The first error; a failed run stays failed, as work it lost (a
    /// frame, a partial readback) can't be redone.
    failed: Option<DynamicsError>,
}

impl DynamicRun {
    /// Starts from equilibrated frames, e.g. `NBodyRun::frames()`, copy c
    /// from `start[c % start.len()]`. `reference` is used as given, so a
    /// launch matches its preview; `equilibrated` is recorded. The only
    /// async call.
    ///
    /// # Errors
    /// Bad spec or reference; [`DynamicsError::BadStart`] for frames off
    /// the unit sphere, outside the box, overlapping or unequal; GPU limits.
    pub async fn start(
        archive: &ScanArchive,
        reference: DynamicReference,
        start: &[Frame],
        equilibrated: bool,
        spec: DynamicSpec,
        gpu: &Gpu,
    ) -> Result<Self, DynamicsError> {
        let dynamics = reference.dynamics()?;
        let reference = DynamicReference {
            translation_sigma: dynamics.translation_sigma(),
            rotation_sigma: dynamics.rotation_sigma(),
            ..reference
        };
        let (n_bodies, box_length) = check_start(archive, start, spec.copies, spec.burn_in)?;
        let setup = Setup::new(archive, reference, n_bodies, box_length, equilibrated, spec)?;
        let spec = &setup.spec;
        let table = archive
            .table_with(spec.contact)
            .map_err(|e| DynamicsError::BadStart(format!("{e:#}")))?;
        archive.log_cosolute(spec.contact);
        let propagator = Propagator::new(
            gpu.0.clone(),
            &table,
            dynamics,
            box_length,
            start,
            spec.copies,
            spec.seed,
        )
        .await?;
        let upload = propagator.status();
        Self::with_engine(Box::new(propagator), setup, upload)
    }

    pub(super) fn with_engine(
        engine: Box<dyn Engine>,
        setup: Setup,
        upload: GpuStatus,
    ) -> Result<Self, DynamicsError> {
        Ok(Self {
            observer: Observer::new(&setup, upload.precision)?,
            engine,
            setup,
            submitted: 0,
            completed: 0,
            next_frame: 0,
            completions: VecDeque::new(),
            readbacks: VecDeque::new(),
            upload,
            failed: None,
        })
    }

    /// Queues up to `sweeps` more sweeps and returns at once. Submits
    /// nothing while [`MAX_OUTSTANDING_SUBMISSIONS`] are unfinished, nor a
    /// chunk ending on a frame until a readback slot is free (I13).
    ///
    /// # Errors
    /// When the GPU failed, or a frame broke an invariant.
    pub fn step(&mut self, sweeps: u64) -> Result<DynamicProgress, DynamicsError> {
        self.settle()?;
        self.submit(sweeps);
        Ok(self.progress())
    }

    /// Dispatches up to `sweeps` sweeps' moves, one GPU submission each.
    fn submit(&mut self, sweeps: u64) {
        let mut budget = sweeps.saturating_mul(self.n_bodies());
        loop {
            if self.read_due_frame() {
                continue;
            }
            let Some(moves) = self.next_dispatch(budget) else {
                break;
            };
            self.submitted += u64::from(moves);
            budget -= u64::from(moves);
            let done = self.engine.dispatch(moves);
            self.completions.push_back((self.submitted, done));
        }
    }

    fn n_bodies(&self) -> u64 {
        self.setup.n_bodies as u64
    }

    /// The move at which `sweep` begins.
    fn at_sweep(&self, sweep: u64) -> u64 {
        sweep * self.n_bodies()
    }

    /// Folds in finished work, in order; true while any is outstanding.
    ///
    /// # Errors
    /// As [`Self::step`].
    pub fn settle(&mut self) -> Result<bool, DynamicsError> {
        if let Some(e) = &self.failed {
            return Err(e.clone());
        }
        let settled = self.fold();
        self.latch(settled)
    }

    /// Keeps the first error, so a failed run stays failed.
    fn latch<T>(&mut self, result: Result<T, DynamicsError>) -> Result<T, DynamicsError> {
        if let Err(e) = &result {
            self.failed.get_or_insert_with(|| e.clone());
        }
        result
    }

    fn fold(&mut self) -> Result<bool, DynamicsError> {
        self.engine.poll()?;
        while let Some((end, mut done)) = self.completions.pop_front() {
            let Some(done) = ready(&mut done) else {
                self.completions.push_front((end, done));
                break;
            };
            done?;
            self.completed = end;
        }
        while let Some(frames) = self.readbacks.front_mut().and_then(ready) {
            self.readbacks.pop_front();
            self.observer.observe(frames?)?;
        }
        Ok(!self.completions.is_empty() || !self.readbacks.is_empty())
    }

    /// Blocks until outstanding GPU work has run, then settles; for native
    /// drivers, which would otherwise spin on [`Self::settle`]. True while
    /// any work is still outstanding.
    ///
    /// # Errors
    /// As [`Self::step`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn wait(&mut self) -> Result<bool, DynamicsError> {
        if self.settle()? {
            let waited = self.engine.wait();
            self.latch(waited)?;
        }
        self.settle()
    }

    pub fn progress(&self) -> DynamicProgress {
        let schedule = &self.setup.schedule;
        let completed = self.completed / self.n_bodies();
        let phase = if self.observer.frames() == schedule.frames() && completed == schedule.end() {
            Phase::Done
        } else if completed < schedule.burn_in() {
            Phase::BurnIn
        } else {
            Phase::Production
        };
        DynamicProgress {
            phase,
            submitted_sweeps: self.submitted / self.n_bodies(),
            completed_sweeps: completed,
            time: completed as f64 * schedule.sweep_time(),
        }
    }

    pub fn report(&self) -> DynamicReport {
        self.observer.report(&self.setup)
    }

    /// Production's accepted squared steps per attempt over 3σ², for
    /// translation and rotation (see `Observer::step_clock`); a diagnostic
    /// beside the proposal clock, which alone times the run (I3).
    pub fn step_clock(&self) -> Option<[f64; 2]> {
        self.observer.step_clock()
    }

    /// The format-2 trajectory so far, if the spec asked for one.
    pub fn trajectory(&self) -> Option<&[u8]> {
        self.observer.trajectory()
    }

    /// The latest settled snapshot of `copy`, for viewing; not persisted.
    pub fn frame(&self, copy: usize) -> Option<&Frame> {
        self.observer.latest(copy)
    }

    pub fn gpu_status(&self) -> GpuStatus {
        GpuStatus {
            outstanding_submissions: self.completions.len() as u32,
            pending_readbacks: self.readbacks.len() as u32,
            ..self.upload
        }
    }

    /// Requests the frame due at the sweeps submitted so far, if a slot is free.
    fn read_due_frame(&mut self) -> bool {
        let schedule = &self.setup.schedule;
        let due = self.next_frame < schedule.frames()
            && self.at_sweep(schedule.frame(self.next_frame)) == self.submitted
            && self.readbacks.len() < MAX_PENDING_READBACKS;
        if due {
            self.readbacks.push_back(self.engine.read());
            self.next_frame += 1;
        }
        due
    }

    /// Moves to dispatch next: up to the next frame or the end, within the
    /// budget and a dispatch's watchdog bound, stopping one move short of a
    /// frame that has no readback slot.
    fn next_dispatch(&self, budget: u64) -> Option<u32> {
        if self.completions.len() >= MAX_OUTSTANDING_SUBMISSIONS {
            return None;
        }
        let schedule = &self.setup.schedule;
        let frame_due = self.next_frame < schedule.frames();
        let target = if frame_due {
            schedule.frame(self.next_frame)
        } else {
            schedule.end()
        };
        let left = self.at_sweep(target) - self.submitted;
        let per_dispatch = self.engine.moves_per_dispatch();
        let mut chunk = budget.min(left).min(per_dispatch).min(u64::from(u32::MAX));
        if frame_due && chunk == left && self.readbacks.len() >= MAX_PENDING_READBACKS {
            chunk -= 1;
        }
        u32::try_from(chunk).ok().filter(|&c| c > 0)
    }
}

/// Bodies and box of the start frames. The rest of the start is checked
/// as the GPU sees it, by the propagator.
fn check_start(
    archive: &ScanArchive,
    start: &[Frame],
    copies: usize,
    burn_in: f64,
) -> Result<(usize, f64), DynamicsError> {
    let bad = |why: &str| Err(DynamicsError::BadStart(why.into()));
    if !archive.settings.homo_dimer {
        return bad("dynamics needs a scan of two identical molecules");
    }
    let Some(first) = start.first() else {
        return bad("no start frames");
    };
    // Rotations by a non-unit quaternion would scale the bodies; NaN too.
    let unit = |p: &Pose| (p.orientation.as_ref().norm() - 1.0).abs() <= 1e-6;
    if !start.iter().flat_map(|f| &f.poses).all(unit) {
        return bad("an orientation isn't a unit quaternion");
    }
    if copies > start.len() && burn_in <= 0.0 {
        return bad("copies replicated from fewer start frames need a burn-in to decorrelate");
    }
    Ok((first.poses.len(), first.box_length))
}

/// Polls once with a no-op waker; see [`Pending`].
fn ready<T>(future: &mut Pending<T>) -> Option<Result<T, DynamicsError>> {
    match future
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
    {
        Poll::Ready(result) => Some(result),
        Poll::Pending => None,
    }
}

#[cfg(test)]
mod tests;
