//! Dynamic MC sweeps on the GPU: one workgroup per copy.

#[cfg(test)]
mod bench;
mod budget;
mod kernel;

use super::clock::Dynamics;
use super::engine::{Engine, Pending};
use super::run::GpuStatus;
use super::DynamicsError;
#[cfg(test)]
use crate::backend::gpu_context::Limits;
use crate::backend::gpu_context::{GpuContext, ScopeError};
#[cfg(test)]
use crate::nbody::PairEnergy;
use crate::nbody::{beta_of, min_box_length, Frame, Pose};
use crate::{UnitQuaternion, Vector3};
pub(in crate::dmc) use budget::MAX_PENDING_READBACKS;
use budget::{
    budget, dispatch_plan, moves_per_dispatch, Layout, TableSize, COUNTER_WORDS, IMAGE_BYTES,
    POSE_BYTES,
};
use icotable::gpu::{GpuTable, Precision};
use icotable::Table6DAdaptive;
use kernel::{Entry, Mode, Params, AUDIT_SLOT, STEP_SCALE, STEP_SLOT};
use std::sync::Arc;

/// One copy's state as read back: poses wrapped in the box, how often each
/// body crossed it, and the move tallies since the start.
#[derive(Clone, Debug)]
pub(super) struct DynamicFrame {
    pub frame: Frame,
    pub images: Vec<[i32; 3]>,
    pub accepted: u64,
    pub attempted: u64,
    /// Moves whose old pose overlapped; must stay 0.
    pub old_overlaps: u64,
    /// Σ|Δr|²/σ_t² and Σ|ω|²/σ_r² over accepted moves: the clock the walk
    /// actually ran, against acceptance × δt (I3's secondary comparison).
    pub accepted_steps: [f64; 2],
}

impl DynamicFrame {
    /// Body `i`'s centre with its box crossings undone, for displacements.
    pub fn unwrapped(&self, i: usize) -> Vector3 {
        let image = Vector3::from(self.images[i].map(f64::from));
        self.frame.poses[i].position + self.frame.box_length * image
    }
}

/// Copies of one system advanced together on the GPU.
pub(super) struct Propagator {
    gpu: Arc<GpuContext>,
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    params_buffer: wgpu::Buffer,
    /// Poses, images, counters: what a frame reads back.
    state: [wgpu::Buffer; 3],
    params: Params,
    /// Per-move outcomes of a scripted run.
    #[cfg(test)]
    trace: Option<wgpu::Buffer>,
    /// Current pair energies, and the pass that recomputes them, for tests.
    #[cfg(test)]
    cache: Option<wgpu::Buffer>,
    #[cfg(test)]
    audit: wgpu::ComputePipeline,
    copies: usize,
    box_length: f64,
    /// Moves of every copy queued; dispatches may stop mid-sweep.
    moves: u64,
    layout: Layout,
}

impl Propagator {
    /// Copy c starts from `start[c % start.len()]`; σ's and δt are fixed
    /// from here on.
    pub(super) async fn new(
        gpu: Arc<GpuContext>,
        table: &Table6DAdaptive<f32>,
        dynamics: Dynamics,
        box_length: f64,
        start: &[Frame],
        copies: usize,
        seed: u64,
    ) -> Result<Self, DynamicsError> {
        let spec = Spec {
            table,
            dynamics,
            box_length,
            start,
            copies,
            seed,
            half: false,
            pair_cache: true,
        };
        let limits = gpu.device.limits();
        Self::build(gpu, spec, &limits, Mode::Sampling, &[]).await
    }

    async fn build(
        gpu: Arc<GpuContext>,
        spec: Spec<'_>,
        limits: &wgpu::Limits,
        mode: Mode,
        extra: &[&wgpu::Buffer],
    ) -> Result<Self, DynamicsError> {
        let n_bodies = check_start(&spec)?;
        let beta = beta_of(spec.table).map_err(|e| DynamicsError::BadStart(e.to_string()))?;
        let (layout, table) = pack(
            spec.table,
            n_bodies,
            spec.copies,
            limits,
            spec.half,
            spec.pair_cache,
        )?;
        let params = params(&spec, n_bodies, beta, &layout);
        let scopes = gpu.error_scopes();
        let kernel = Kernel::upload(&gpu, &layout, &table, &spec, params, mode, extra);
        let audit = audit_start(&gpu, &kernel, params, spec.copies).await;
        // A GPU error makes the audit's verdict meaningless, so it goes first.
        scopes.pop().await.map_err(|e| match e {
            ScopeError::OutOfMemory(e) => DynamicsError::Gpu(format!("out of GPU memory: {e}")),
            ScopeError::Invalid(e) => DynamicsError::Gpu(e.to_string()),
        })?;
        audit?;
        Ok(Self {
            gpu,
            pipeline: kernel.pipeline,
            group: kernel.group,
            params_buffer: kernel.params,
            state: kernel.state,
            params,
            #[cfg(test)]
            trace: None,
            #[cfg(test)]
            cache: kernel.cache,
            #[cfg(test)]
            audit: kernel.audit,
            copies: spec.copies,
            box_length: spec.box_length,
            moves: 0,
            layout,
        })
    }

    /// Queue `sweeps` sweeps of every copy; returns at once. Split so no
    /// dispatch outlasts a GPU watchdog (`dispatch_plan`). Runs dispatch
    /// one at a time through [`Engine::dispatch`] instead.
    #[cfg(test)]
    pub(super) fn advance(&mut self, sweeps: u32) {
        let plan = dispatch_plan(sweeps, self.params.n_bodies as usize, self.copies);
        self.queue(sweeps, plan);
    }

    #[cfg(test)]
    fn queue(&mut self, sweeps: u32, plan: impl Iterator<Item = (u64, u32)>) {
        let start = self.moves;
        for (first, moves) in plan {
            self.moves = start + first;
            self.dispatch_moves(moves);
        }
        self.moves = start + u64::from(sweeps) * u64::from(self.params.n_bodies);
    }

    /// One dispatch of the next `moves` moves of every copy.
    fn dispatch_moves(&mut self, moves: u32) {
        at_move(&mut self.params, self.moves, moves);
        let bytes = bytemuck::bytes_of(&self.params);
        self.gpu.queue.write_buffer(&self.params_buffer, 0, bytes);
        self.gpu
            .dispatch(&self.pipeline, &self.group, [self.copies as u32, 1]);
        self.moves += u64::from(moves);
    }

    /// Every copy's state after all queued sweeps.
    #[cfg(test)]
    pub(super) async fn frames(&self) -> Result<Vec<DynamicFrame>, DynamicsError> {
        let state: Vec<&wgpu::Buffer> = self.state.iter().collect();
        let bytes = self
            .gpu
            .read_buffers(&state)
            .await
            .map_err(readback_failed)?;
        Ok(self.shape().decode(&bytes))
    }

    /// One copy whose moves come from `script`: per move (step, u) then
    /// (ω, 0), in sweep-major order.
    #[cfg(test)]
    async fn scripted(
        gpu: Arc<GpuContext>,
        energy: &PairEnergy,
        dynamics: Dynamics,
        start: &Frame,
        script: &[[f32; 8]],
    ) -> Result<Self, DynamicsError> {
        let usage = wgpu::BufferUsages::STORAGE;
        let script = gpu.init_buffer("dmc script", bytemuck::cast_slice(script), usage);
        let size = 16 * script.size() / 32;
        let trace = gpu.init_buffer(
            "dmc trace",
            &vec![0; size as usize],
            usage | wgpu::BufferUsages::COPY_SRC,
        );
        let start = std::slice::from_ref(start);
        let spec = Spec {
            table: energy.table(),
            dynamics,
            box_length: start[0].box_length,
            start,
            copies: 1,
            seed: 0,
            half: false,
            pair_cache: true,
        };
        let limits = gpu.device.limits();
        let mut p = Self::build(gpu, spec, &limits, Mode::Scripted, &[&script, &trace]).await?;
        p.trace = Some(trace);
        Ok(p)
    }

    /// Per scripted move: ΔU (kT), overlap flags, accepted.
    #[cfg(test)]
    async fn trace(&self) -> Vec<(f32, u32, bool)> {
        let trace = self.trace.as_ref().expect("a scripted run");
        let bytes = self.gpu.read_buffers(&[trace]).await.unwrap();
        let words: &[[u32; 4]] = bytemuck::cast_slice(&bytes);
        words
            .iter()
            .map(|w| (f32::from_bits(w[0]), w[1], w[2] == 1))
            .collect()
    }

    fn shape(&self) -> Shape {
        Shape {
            n_bodies: self.params.n_bodies as usize,
            copies: self.copies,
            box_length: self.box_length,
            sweep: self.moves / u64::from(self.params.n_bodies),
        }
    }

    /// What `start` uploaded.
    pub(super) fn status(&self) -> GpuStatus {
        status(&self.layout)
    }
}

/// [`Propagator::status`] before any GPU work, from the same budget.
pub(super) fn estimate(
    table: &Table6DAdaptive<f32>,
    n_bodies: usize,
    copies: usize,
    limits: &wgpu::Limits,
) -> Result<GpuStatus, DynamicsError> {
    Ok(status(
        &pack(table, n_bodies, copies, limits, false, true)?.0,
    ))
}

fn status(l: &Layout) -> GpuStatus {
    GpuStatus {
        table_bytes: l.table_bytes,
        precision: l.precision.into(),
        table_bindings: l.energy_chunks,
        total_bytes: l.total_bytes,
        ..GpuStatus::default()
    }
}

impl Engine for Propagator {
    fn moves_per_dispatch(&self) -> u64 {
        moves_per_dispatch(self.params.n_bodies as usize, self.copies)
    }

    fn dispatch(&mut self, moves: u32) -> Pending<()> {
        self.dispatch_moves(moves);
        let done = self.gpu.work_done();
        Box::pin(async move { done.await.map_err(|e| DynamicsError::Gpu(e.to_string())) })
    }

    fn read(&mut self) -> Pending<Vec<DynamicFrame>> {
        let state: Vec<&wgpu::Buffer> = self.state.iter().collect();
        let bytes = self.gpu.read_later(&state);
        let shape = self.shape();
        Box::pin(async move { Ok(shape.decode(&bytes.await.map_err(readback_failed)?)) })
    }

    fn poll(&self) -> Result<(), DynamicsError> {
        self.gpu
            .poll()
            .map_err(|e| DynamicsError::Gpu(e.to_string()))
    }

    /// Waits for all queued work, not just the oldest: the run keeps at
    /// most a few watchdog-sized dispatches queued, so the GPU idles only
    /// while the driver refills the queue.
    #[cfg(not(target_arch = "wasm32"))]
    fn wait(&self) -> Result<(), DynamicsError> {
        self.gpu
            .wait_idle()
            .map_err(|e| DynamicsError::Gpu(e.to_string()))
    }
}

/// What decoding a readback needs, captured when it was requested.
#[derive(Clone, Copy)]
struct Shape {
    n_bodies: usize,
    copies: usize,
    box_length: f64,
    sweep: u64,
}

impl Shape {
    fn decode(&self, bytes: &[u8]) -> Vec<DynamicFrame> {
        let n = self.n_bodies;
        let state = n * self.copies;
        let (poses, rest) = bytes.split_at(POSE_BYTES * state);
        let (images, counters) = rest.split_at(IMAGE_BYTES * state);
        let poses: &[[f32; 8]] = bytemuck::cast_slice(poses);
        let images: &[[i32; 3]] = bytemuck::cast_slice(images);
        let counters: &[[u32; COUNTER_WORDS]] = bytemuck::cast_slice(counters);
        (0..self.copies)
            .map(|c| DynamicFrame {
                frame: Frame {
                    copy: c,
                    sweep: self.sweep,
                    box_length: self.box_length,
                    poses: poses[c * n..(c + 1) * n].iter().map(pose_from).collect(),
                },
                images: images[c * n..(c + 1) * n].to_vec(),
                accepted: wide(counters[c], 0),
                attempted: wide(counters[c], 2),
                old_overlaps: wide(counters[c], 4),
                accepted_steps: [STEP_SLOT, STEP_SLOT + 2]
                    .map(|at| wide(counters[c], at) as f64 / STEP_SCALE),
            })
            .collect()
    }
}

fn readback_failed(e: anyhow::Error) -> DynamicsError {
    DynamicsError::Gpu(format!("reading back the GPU state failed: {e}"))
}

/// Points `params` at `moves` moves from move `first` of the run. The
/// sweep is 64-bit, so draws never repeat however long the run.
fn at_move(params: &mut Params, first: u64, moves: u32) {
    let n = u64::from(params.n_bodies);
    let sweep = first / n;
    params.sweep_start = sweep as u32;
    params.sweep_start_hi = (sweep >> 32) as u32;
    params.body_start = (first % n) as u32;
    params.moves = moves;
}

/// Refuses a start that overlaps as the GPU sees it: f32 poses, packed
/// table, the sweeps' own pair function. The kernel can't leave an overlap
/// it starts in (I7).
/// Its rows are split like one sweep's moves; each copy's count adds up
/// from the zeroed counters `upload_state` makes, so it runs once per build.
async fn audit_start(
    gpu: &GpuContext,
    kernel: &Kernel,
    mut params: Params,
    copies: usize,
) -> Result<(), DynamicsError> {
    for (first, rows) in dispatch_plan(1, params.n_bodies as usize, copies) {
        at_move(&mut params, first, rows);
        gpu.queue
            .write_buffer(&kernel.params, 0, bytemuck::bytes_of(&params));
        gpu.dispatch(&kernel.audit, &kernel.group, [copies as u32, 1]);
    }
    let bytes = gpu
        .read_buffers(&[&kernel.state[2]])
        .await
        .map_err(readback_failed)?;
    let counters: &[[u32; COUNTER_WORDS]] = bytemuck::cast_slice(&bytes);
    match counters.iter().map(|c| c[AUDIT_SLOT]).max() {
        Some(n) if n > 0 => Err(DynamicsError::BadStart(format!(
            "{n} pairs of bodies overlap at the GPU's precision"
        ))),
        _ => Ok(()),
    }
}

/// What `Propagator::new` takes besides the GPU.
#[derive(Clone, Copy)]
struct Spec<'a> {
    table: &'a Table6DAdaptive<f32>,
    dynamics: Dynamics,
    box_length: f64,
    start: &'a [Frame],
    copies: usize,
    seed: u64,
    /// Pack the table's energies in f16 even when f32 would fit.
    half: bool,
    /// Cache current pair energies when they fit; off, every move looks up
    /// both poses (tests compare the two).
    pair_cache: bool,
}

/// Refuses what the kernel can't run correctly (I8): it assumes
/// n_bodies × copies poses inside one box at least twice the table's range,
/// and steps well inside it. Returns the number of bodies.
fn check_start(spec: &Spec<'_>) -> Result<usize, DynamicsError> {
    let Spec {
        table,
        dynamics,
        box_length,
        start,
        copies,
        ..
    } = *spec;
    let n_bodies = check_frames(start, copies)?;
    let bad = |why: String| Err(DynamicsError::BadStart(why));
    if let Some(f) = start.iter().find(|f| f.box_length != box_length) {
        return bad(format!(
            "a frame's box is {} Å, the run's {box_length} Å",
            f.box_length
        ));
    }
    if !(box_length as f32).is_finite() {
        return bad(format!("the {box_length} Å box is beyond the GPU's f32"));
    }
    let shortest = min_box_length(table);
    if box_length < shortest {
        return bad(format!(
            "the {box_length} Å box is shorter than twice the table's range, {shortest} Å"
        ));
    }
    let inside = |x: f64| (0.0..box_length).contains(&x);
    if start
        .iter()
        .flat_map(|f| &f.poses)
        .any(|p| !p.position.iter().all(|&x| inside(x)))
    {
        return bad("a body lies outside the box".into());
    }
    dynamics.check_box(box_length, table.rmin)?;
    Ok(n_bodies)
}

/// At least one frame and copy, all frames with the same bodies.
fn check_frames(start: &[Frame], copies: usize) -> Result<usize, DynamicsError> {
    let bad = |why: String| Err(DynamicsError::BadStart(why));
    let Some(first) = start.first() else {
        return bad("no start frames".into());
    };
    let n_bodies = first.poses.len();
    if copies == 0 || n_bodies == 0 {
        return bad(format!("{copies} copies of {n_bodies} bodies"));
    }
    if let Some(f) = start.iter().find(|f| f.poses.len() != n_bodies) {
        return bad(format!(
            "frames hold {n_bodies} and {} bodies",
            f.poses.len()
        ));
    }
    Ok(n_bodies)
}

fn params(spec: &Spec<'_>, n_bodies: usize, beta: f64, layout: &Layout) -> Params {
    Params {
        box_length: spec.box_length as f32,
        beta: beta as f32,
        translation_sigma: spec.dynamics.translation_sigma() as f32,
        rotation_sigma: spec.dynamics.rotation_sigma() as f32,
        n_bodies: n_bodies as u32,
        seed_lo: spec.seed as u32,
        seed_hi: (spec.seed >> 32) as u32,
        chunk_words: layout.chunk_words as u32,
        ..Default::default()
    }
}

/// The compiled kernel and everything bound to it.
struct Kernel {
    pipeline: wgpu::ComputePipeline,
    audit: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    params: wgpu::Buffer,
    state: [wgpu::Buffer; 3],
    /// The bind group keeps it alive; tests read it back.
    #[cfg(test)]
    cache: Option<wgpu::Buffer>,
}

impl Kernel {
    /// Bindings in `kernel::source` order: words, energy chunks, state,
    /// params, then `extra` (a scripted run's script and trace).
    fn upload(
        gpu: &GpuContext,
        layout: &Layout,
        table: &GpuTable,
        spec: &Spec<'_>,
        params: Params,
        mode: Mode,
        extra: &[&wgpu::Buffer],
    ) -> Self {
        let cached = layout.pair_cache_bytes > 0;
        let bindings = kernel::bindings(layout.energy_chunks, cached, mode);
        let compile = |label, entry| {
            gpu.pipeline(
                label,
                &kernel::source(layout.energy_chunks, cached, mode, entry),
                &bindings,
            )
        };
        let (pipeline, bind_layout) = compile("dmc", Entry::Sweep);
        let (audit, _) = compile("dmc audit", Entry::Audit);
        let words = gpu.storage("dmc words", bytemuck::cast_slice(table.words()));
        let chunks: Vec<wgpu::Buffer> = table
            .energies()
            .chunks(layout.chunk_words as usize)
            .map(|c| gpu.storage("dmc energies", bytemuck::cast_slice(c)))
            .collect();
        let state = upload_state(gpu, spec.start, spec.copies);
        // Filled by the start audit before any sweep reads it.
        let cache = cached.then(|| {
            gpu.init_buffer(
                "dmc pair cache",
                &vec![0u8; layout.pair_cache_bytes as usize],
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            )
        });
        let usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let params = gpu.init_buffer("dmc params", bytemuck::bytes_of(&params), usage);
        let mut bound: Vec<&wgpu::Buffer> = vec![&words];
        bound.extend(&chunks);
        bound.extend(&state);
        bound.extend(&cache);
        bound.push(&params);
        bound.extend(extra);
        let group = gpu.bind_group(&bind_layout, &bound);
        Self {
            pipeline,
            audit,
            group,
            params,
            state,
            #[cfg(test)]
            cache,
        }
    }
}

/// The table packed as `budget` says: f16 only when f32 won't fit. Preview
/// and launch share it, so the preview refuses what launch would. Sizing
/// needs an f32 pack, dropped before the f16 one: one pack at a time.
fn pack(
    table: &Table6DAdaptive<f32>,
    n_bodies: usize,
    copies: usize,
    limits: &wgpu::Limits,
    half: bool,
    pair_cache: bool,
) -> Result<(Layout, GpuTable), DynamicsError> {
    let full = GpuTable::new(table).map_err(packing)?;
    let layout = budget(
        table_size(&full),
        n_bodies,
        copies,
        limits,
        half,
        pair_cache,
    )?;
    let packed = match layout.precision {
        Precision::F32 => full,
        Precision::F16 => {
            drop(full);
            GpuTable::new_with(table, Precision::F16).map_err(packing)?
        }
    };
    Ok((layout, packed))
}

fn packing(e: anyhow::Error) -> DynamicsError {
    DynamicsError::Gpu(e.to_string())
}

fn table_size(table: &GpuTable) -> TableSize {
    TableSize {
        words: table.words().len() as u64,
        energies_f32: table.energies().len() as u64,
    }
}

/// Poses as two vec4 per body (position, quaternion i j k w), zero images
/// and counters; copy c from frame c mod n_frames.
fn upload_state(gpu: &GpuContext, start: &[Frame], copies: usize) -> [wgpu::Buffer; 3] {
    let poses: Vec<[f32; 8]> = (0..copies)
        .flat_map(|c| {
            let frame = &start[c % start.len()];
            let l = frame.box_length as f32;
            frame.poses.iter().map(move |p| pose_to(p, l))
        })
        .collect();
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
    let zeros = |n: usize| vec![0u8; n];
    [
        gpu.init_buffer("dmc poses", bytemuck::cast_slice(&poses), usage),
        gpu.init_buffer("dmc images", &zeros(IMAGE_BYTES * poses.len()), usage),
        gpu.init_buffer("dmc counters", &zeros(4 * COUNTER_WORDS * copies), usage),
    ]
}

/// In f32, inside the f32 box: a coordinate just below L can round to L, so
/// it is pulled to the next float down, as the kernel's `wrap` does.
fn pose_to(p: &Pose, box_length: f32) -> [f32; 8] {
    let below = f32::from_bits(box_length.to_bits() - 1);
    let x = p.position.map(|x| (x as f32).min(below));
    let q = p.orientation.quaternion().coords.map(|c| c as f32);
    [x.x, x.y, x.z, 0.0, q.x, q.y, q.z, q.w]
}

fn pose_from(v: &[f32; 8]) -> Pose {
    let [x, y, z, _, i, j, k, w] = v.map(f64::from);
    Pose {
        position: Vector3::new(x, y, z),
        orientation: UnitQuaternion::new_normalize(nalgebra::Quaternion::new(w, i, j, k)),
    }
}

/// A 64-bit count stored as (lo, hi) words at `at`.
fn wide(words: [u32; COUNTER_WORDS], at: usize) -> u64 {
    u64::from(words[at]) | u64::from(words[at + 1]) << 32
}

#[cfg(test)]
pub(crate) mod tests {
    use super::budget::split;
    use super::*;
    use crate::dmc::clock::Dynamics;
    use crate::dmc::hydro::Diffusion;
    use crate::nbody::{test_tables, PairEnergy, Pose};
    use crate::{UnitQuaternion, Vector3};
    use std::sync::Arc;

    pub(crate) fn gpu() -> Option<Arc<GpuContext>> {
        GpuContext::new(Limits::Adapter)
            .map(Arc::new)
            .map_err(|e| eprintln!("skipping: no GPU ({e})"))
            .ok()
    }

    /// `n` bodies at random poses inside a box of `box_length`.
    fn random_frame(copy: usize, n: usize, box_length: f64, seed: u64) -> Frame {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let poses = (0..n)
            .map(|_| Pose {
                position: Vector3::from_fn(|_, _| rng.gen_range(0.0..box_length)),
                orientation: UnitQuaternion::from_scaled_axis(Vector3::from_fn(|_, _| {
                    rng.gen_range(-3.0..3.0)
                })),
            })
            .collect();
        Frame {
            copy,
            sweep: 0,
            box_length,
            poses,
        }
    }

    impl Propagator {
        /// Every copy's frames after all queued sweeps.
        pub(super) fn now(&self) -> Vec<DynamicFrame> {
            pollster::block_on(self.frames()).unwrap()
        }
    }

    /// A propagator in the start frames' box.
    fn launch(
        gpu: &Arc<GpuContext>,
        energy: &PairEnergy,
        dynamics: Dynamics,
        start: &[Frame],
        copies: usize,
        seed: u64,
    ) -> Propagator {
        let new = Propagator::new(
            gpu.clone(),
            energy.table(),
            dynamics,
            start[0].box_length,
            start,
            copies,
            seed,
        );
        pollster::block_on(new).unwrap()
    }

    fn dynamics() -> Dynamics {
        Dynamics::with_default_step(Diffusion::new(10.0, 0.02).unwrap()).unwrap()
    }

    /// Copy c starts from frame c mod n_frames, as uploaded: same order,
    /// poses to f32, no images, nothing counted yet.
    #[test]
    #[ignore = "needs a GPU adapter: run in release with --ignored"]
    fn copies_start_from_the_frames_in_turn() {
        let Some(gpu) = gpu() else { return };
        let energy = PairEnergy::new(test_tables::ideal_gas()).unwrap();
        let start = [random_frame(0, 5, 50.0, 1), random_frame(1, 5, 50.0, 2)];
        let propagator = launch(&gpu, &energy, dynamics(), &start, 6, 1);
        let got = propagator.now();
        assert_eq!(got.len(), 6);
        for (c, f) in got.iter().enumerate() {
            assert_eq!((f.frame.copy, f.frame.sweep), (c, 0));
            assert_eq!((f.accepted, f.attempted, f.old_overlaps), (0, 0, 0));
            assert!(f.images.iter().all(|i| *i == [0; 3]));
            for (a, b) in f.frame.poses.iter().zip(&start[c % 2].poses) {
                assert!((a.position - b.position).norm() < 1e-5);
                assert!(a.orientation.angle_to(&b.orientation) < 1e-6);
            }
        }
    }

    /// Mean and 3 standard errors.
    pub(super) fn mean_3se(x: &[f64]) -> (f64, f64) {
        let n = x.len() as f64;
        let mean = x.iter().sum::<f64>() / n;
        let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
        (mean, 3.0 * (var / n).sqrt())
    }

    /// Without interactions every move is accepted and the walk is exactly
    /// the proposal: MSD = 3σ_t²n, and a body axis keeps ⟨u(0)·u(n)⟩ = fⁿ
    /// with f = (1 + 2(1 − σ_r²)e^(−σ_r²/2))/3, the isotropic average of
    /// (1 + 2cos|ω|)/3 for ω ~ N(0, σ_r²). Here σ_t² = 0.2 Å², σ_r² = 0.1,
    /// n = 10: MSD = 6 Å², f¹⁰ = 0.3645.
    #[test]
    #[ignore = "needs a GPU adapter: run in release with --ignored"]
    fn ideal_gas_diffuses_exactly_as_proposed() {
        let Some(gpu) = gpu() else { return };
        let energy = PairEnergy::new(test_tables::ideal_gas()).unwrap();
        let dynamics = Dynamics::new(Diffusion::new(10.0, 5.0).unwrap(), 0.01).unwrap();
        // 128 bodies × 32 copies: 3 SE of C1 ≈ 0.02, well inside what a 10%
        // error in σ_r would shift it (0.07).
        let start = [random_frame(0, 128, 1000.0, 3)];
        let mut p = launch(&gpu, &energy, dynamics, &start, 32, 42);
        let n = 10;
        p.advance(n);
        let frames = p.now();
        let (mut sq, mut c1) = (vec![], vec![]);
        for f in &frames {
            assert_eq!((f.accepted, f.attempted), (128 * 10, 128 * 10));
            for (i, s) in start[0].poses.iter().enumerate() {
                sq.push((f.unwrapped(i) - s.position).norm_squared());
                let z = Vector3::z();
                c1.push((s.orientation * z).dot(&(f.frame.poses[i].orientation * z)));
            }
        }
        let (msd, tol) = mean_3se(&sq);
        assert!((msd - 3.0 * 0.2 * 10.0).abs() < tol, "MSD {msd} ± {tol}");
        let f1: f64 = (1.0 + 2.0 * 0.9 * (-0.05f64).exp()) / 3.0;
        let (c, tol) = mean_3se(&c1);
        assert!(
            (c - f1.powi(10)).abs() < tol,
            "C1 {c} ± {tol} vs {}",
            f1.powi(10)
        );
    }

    /// Every move of an ideal gas is accepted, so the accepted squared
    /// steps, in units of σ², are χ² with 3 degrees of freedom: mean 3,
    /// variance 6 per move, for translation and rotation alike.
    #[test]
    #[ignore = "needs a GPU adapter: run in release with --ignored"]
    fn ideal_gas_accepts_the_whole_step_variance() {
        let Some(gpu) = gpu() else { return };
        let energy = PairEnergy::new(test_tables::ideal_gas()).unwrap();
        let start = [random_frame(0, 64, 1000.0, 5)];
        let mut p = launch(&gpu, &energy, dynamics(), &start, 16, 7);
        p.advance(20);
        let frames = p.now();
        let moves: u64 = frames.iter().map(|f| f.attempted).sum();
        let tol = 3.0 * (6.0 / moves as f64).sqrt();
        for axis in 0..2 {
            let sum: f64 = frames.iter().map(|f| f.accepted_steps[axis]).sum();
            let mean = sum / moves as f64;
            assert!((mean - 3.0).abs() < tol, "axis {axis}: {mean} ± {tol}");
        }
    }

    /// The tallies measure the committed move: a step lost to f32 rounding
    /// of a far-from-origin position moved nothing, so it adds nothing.
    #[test]
    #[ignore = "needs a GPU adapter: run in release with --ignored"]
    fn step_tallies_count_only_what_was_committed() {
        let Some(gpu) = gpu() else { return };
        let energy = PairEnergy::new(test_tables::ideal_gas()).unwrap();
        let tiny = Dynamics::new(Diffusion::new(10.0, 0.02).unwrap(), 1e-14).unwrap();
        let mut start = random_frame(0, 1, 128.0, 3);
        start.poses[0].position = Vector3::new(96.0, 96.0, 96.0);
        let mut p = launch(&gpu, &energy, tiny, &[start], 4, 5);
        p.advance(200);
        for f in p.now() {
            assert_eq!(f.accepted, f.attempted);
            assert_eq!(f.unwrapped(0), Vector3::new(96.0, 96.0, 96.0));
            let mean = f.accepted_steps[0] / f.attempted as f64;
            assert!(mean < 0.01, "translation {mean}");
        }
    }

    /// Invariant I3: a copy's accepted squared steps pass 2³² fixed-point
    /// units (~22k moves) and keep counting through the high word.
    #[test]
    #[ignore = "needs a GPU adapter: run in release with --ignored"]
    fn i3_step_tallies_carry_past_32_bits() {
        let Some(gpu) = gpu() else { return };
        let energy = PairEnergy::new(test_tables::ideal_gas()).unwrap();
        let start = [random_frame(0, 64, 1000.0, 5)];
        let mut p = launch(&gpu, &energy, dynamics(), &start, 2, 11);
        p.advance(1000);
        for f in p.now() {
            assert!(f.accepted_steps[0] * STEP_SCALE > 2.0 * f64::from(u32::MAX));
            let tol = 4.0 * (6.0 / f.attempted as f64).sqrt();
            for (axis, sum) in f.accepted_steps.iter().enumerate() {
                let mean = sum / f.attempted as f64;
                assert!((mean - 3.0).abs() < tol, "axis {axis}: {mean} ± {tol}");
            }
        }
    }

    /// Poses and images as raw bits, for exact comparison.
    fn bits(frames: &[DynamicFrame]) -> Vec<u64> {
        frames
            .iter()
            .flat_map(|f| {
                let poses = f.frame.poses.iter().flat_map(|p| {
                    let q = p.orientation.quaternion();
                    [p.position.x, p.position.y, p.position.z, q.i, q.j, q.k, q.w].map(f64::to_bits)
                });
                let images = f.images.iter().flatten().map(|&i| i as u64);
                poses.chain(images).chain([f.accepted]).collect::<Vec<_>>()
            })
            .collect()
    }

    /// Draws depend only on (seed, copy, sweep, body), so a run is the same
    /// bit for bit however its sweeps are dispatched, and another seed
    /// differs. Square well, so acceptance depends on the draws too.
    #[test]
    #[ignore = "needs a GPU adapter: run in release with --ignored"]
    fn same_seed_same_trajectory_however_chunked() {
        let Some(gpu) = gpu() else { return };
        let energy = PairEnergy::new(test_tables::table(
            |r, _, _| if r < 6.0 { -2.0 } else { 0.0 },
        ))
        .unwrap();
        let start = [spaced_frame(40, 40.0, 5.6, 5)];
        let dynamics = Dynamics::new(Diffusion::new(10.0, 0.5).unwrap(), 0.05).unwrap();
        let run = |seed: u64, chunks: &[u32]| {
            let mut p = launch(&gpu, &energy, dynamics, &start, 4, seed);
            chunks.iter().for_each(|&n| p.advance(n));
            bits(&p.now())
        };
        let whole = run(7, &[10]);
        assert_eq!(whole, run(7, &[10]));
        assert_eq!(whole, run(7, &[4, 6]));
        assert_eq!(whole, run(7, &[1; 10]));
        assert_ne!(whole, run(8, &[10]));
        // Dispatches that stop mid-sweep, as large N forces (budget.rs).
        for per in [1, 7, 40, 400] {
            let mut p = launch(&gpu, &energy, dynamics, &start, 4, 7);
            p.queue(10, split(10 * 40, per));
            assert_eq!(whole, bits(&p.now()), "{per} moves per dispatch");
        }
    }

    /// Far beyond the box (√MSD ≈ 55 Å, L = 30 Å), images keep the walk
    /// whole: each sweep moves a body less than 8σ_t and its images by at
    /// most one, and MSD stays 3σ_t²n (σ_t² = 2·10·0.5 = 10 Å², n = 100).
    #[test]
    #[ignore = "needs a GPU adapter: run in release with --ignored"]
    fn images_keep_paths_whole_across_many_crossings() {
        let Some(gpu) = gpu() else { return };
        let energy = PairEnergy::new(test_tables::ideal_gas()).unwrap();
        let dynamics = Dynamics::new(Diffusion::new(10.0, 0.01).unwrap(), 0.5).unwrap();
        let sigma = dynamics.translation_sigma();
        let start = [random_frame(0, 64, 30.0, 11)];
        let mut p = launch(&gpu, &energy, dynamics, &start, 32, 3);
        let mut before = p.now();
        for _ in 0..100 {
            p.advance(1);
            let after = p.now();
            for (a, b) in before.iter().zip(&after) {
                for i in 0..64 {
                    assert!((b.unwrapped(i) - a.unwrapped(i)).norm() < 8.0 * sigma);
                    let jump = (0..3)
                        .map(|k| (b.images[i][k] - a.images[i][k]).abs())
                        .max();
                    assert!(jump <= Some(1), "image jump {jump:?}");
                }
            }
            before = after;
        }
        let sq: Vec<f64> = before
            .iter()
            .flat_map(|f| {
                (0..64).map(|i| (f.unwrapped(i) - start[0].poses[i].position).norm_squared())
            })
            .collect();
        let (msd, tol) = mean_3se(&sq);
        assert!((msd - 3.0 * 10.0 * 100.0).abs() < tol, "MSD {msd} ± {tol}");
    }

    /// Contact wall below 5.5 Å, anisotropic and finite out to 8 Å (kJ/mol).
    fn walled_table() -> PairEnergy {
        let u = |r: f64, a: &Vector3, b: &Vector3| {
            if r < 5.5 {
                f64::INFINITY
            } else {
                2.0 * (a.x - b.y) + 0.5 * (8.0 - r)
            }
        };
        PairEnergy::new(test_tables::table(u)).unwrap()
    }

    /// Bodies at random poses, no two closer than `gap`.
    pub(crate) fn spaced_frame(n: usize, box_length: f64, gap: f64, seed: u64) -> Frame {
        let mut frame = random_frame(0, 0, box_length, seed);
        let mut candidates = random_frame(0, 50 * n, box_length, seed + 1)
            .poses
            .into_iter();
        while frame.poses.len() < n {
            let p = candidates.next().expect("room for the bodies");
            let clear = frame
                .poses
                .iter()
                .all(|q| kernel_minimum_image(q.position - p.position, box_length).norm() > gap);
            if clear {
                frame.poses.push(p);
            }
        }
        frame
    }

    fn kernel_minimum_image(d: Vector3, l: f64) -> Vector3 {
        d.map(|x| x - l * (x / l).round())
    }

    /// As stored on the GPU.
    fn f32_pose(p: &Pose) -> Pose {
        pose_from(&pose_to(p, f32::MAX))
    }

    /// As the kernel: the straight step passes within the 5 Å contact of an
    /// image of a body at `d`, or is too long to tell.
    fn crosses(d: Vector3, step: Vector3, l: f64) -> bool {
        let rmin = test_tables::RMIN;
        let to_j = kernel_minimum_image(d - step / 2.0, l) + step / 2.0;
        let t = (to_j.dot(&step) / step.norm_squared().max(1e-30)).clamp(0.0, 1.0);
        step.amax() >= l - 2.0 * rmin || (to_j - t * step).norm() < rmin
    }

    /// Whether a pair sits within f32 reach of a lookup discontinuity: the
    /// table's R bin edges (5, 5.5, 6.5, 7.5, 8 Å) or a dihedral bin edge in
    /// either lookup order of the table's twist.
    fn near_edge(twist: icotable::Twist, a: &Pose, b: &Pose, l: f64) -> bool {
        let sep = kernel_minimum_image(b.position - a.position, l);
        let r = sep.norm();
        let step = std::f64::consts::TAU / 4.0;
        let near_omega = |sep: &Vector3, qa, qb| {
            let (_, omega, _, _) = twist.inverse_orient(sep, qa, qb);
            let x = (omega / step + 0.5).rem_euclid(1.0);
            x.min(1.0 - x) < 1e-3
        };
        [5.0, 5.5, 6.5, 7.5, 8.0]
            .iter()
            .any(|e| (r - e).abs() < 1e-3)
            || (r < 8.0
                && (near_omega(&sep, &a.orientation, &b.orientation)
                    || near_omega(&-sep, &b.orientation, &a.orientation)))
    }

    /// The CPU's view of moving body `i` to `trial`: ΔU (kT), flags as the
    /// kernel's (1 trial overlaps, 2 current overlaps), whether any pair is
    /// near an edge, and Σ|terms| for the tolerance.
    fn cpu_move(
        energy: &PairEnergy,
        poses: &[Pose],
        i: usize,
        trial: &Pose,
        l: f64,
    ) -> (f64, u32, bool, f64) {
        use crate::nbody::PairValue;
        use icotable::lookup::Lookup6D;
        let twist = energy.table().twist();
        let (mut du, mut flags, mut near, mut scale) = (0.0, 0, false, 0.0);
        let step = kernel_minimum_image(trial.position - poses[i].position, l);
        for (_, other) in poses.iter().enumerate().filter(|(j, _)| *j != i) {
            flags |= u32::from(crosses(other.position - poses[i].position, step, l));
            near |= near_edge(twist, &poses[i], other, l) || near_edge(twist, trial, other, l);
            match (
                energy.energy(&poses[i], other, l),
                energy.energy(trial, other, l),
            ) {
                (PairValue::Finite(old), PairValue::Finite(new)) => {
                    du += new.energy - old.energy;
                    scale += new.energy.abs() + old.energy.abs();
                }
                (old, new) => {
                    flags |= u32::from(new == PairValue::Overlap)
                        | (2 * u32::from(old == PairValue::Overlap));
                }
            }
        }
        (du, flags, near, scale)
    }

    /// Each scripted move's ΔU and overlap verdicts equal the CPU's
    /// `PairEnergy::energy` for the same poses, move by move, so errors can't
    /// cancel in a sum (I7); a body's move sees the poses committed earlier in
    /// the same sweep (commit visibility); the current configuration never
    /// overlaps. Moves touching a lookup discontinuity are counted, not
    /// compared.
    #[test]
    #[ignore = "needs a GPU adapter: run in release with --ignored"]
    fn every_move_matches_the_cpu() {
        use crate::dmc::philox::gaussian4;
        use rand::{Rng, SeedableRng};
        let Some(gpu) = gpu() else { return };
        let energy = walled_table();
        let (n, sweeps, l) = (12usize, 84usize, 20.0);
        let start = spaced_frame(n, l, 6.0, 13);
        let mut rng = rand::rngs::StdRng::seed_from_u64(17);
        // Steps of σ = 1 Å and turns of σ = 0.3 rad: enough to hit walls.
        let script: Vec<[f32; 8]> = (0..n * sweeps)
            .map(|_| {
                let [sx, sy, sz, wx] = gaussian4(rng.gen());
                let [wy, wz, _, _] = gaussian4(rng.gen());
                let t = |x: f64| (0.3 * x) as f32;
                [
                    sx as f32,
                    sy as f32,
                    sz as f32,
                    rng.gen(),
                    t(wx),
                    t(wy),
                    t(wz),
                    0.0,
                ]
            })
            .collect();
        let new = Propagator::scripted(gpu, &energy, dynamics(), &start, &script);
        let mut p = pollster::block_on(new).unwrap();
        p.advance(sweeps as u32);
        let trace = pollster::block_on(p.trace());
        let gpu_final = p.now().remove(0);

        let mut poses: Vec<Pose> = start.poses.iter().map(f32_pose).collect();
        let (mut compared, mut excluded, mut accepted, mut walls) = (0, 0, 0, 0);
        for (k, (m, (du, flags, ok))) in script.iter().zip(&trace).enumerate() {
            let i = k % n;
            let s = Vector3::from([m[0], m[1], m[2]].map(f64::from));
            let w = Vector3::from([m[4], m[5], m[6]].map(f64::from));
            let moved = (poses[i].position + s).map(|x| x - l * (x / l).floor());
            let trial = f32_pose(&Pose {
                position: moved,
                orientation: UnitQuaternion::from_scaled_axis(w) * poses[i].orientation,
            });
            let (cpu_du, cpu_flags, near, scale) = cpu_move(&energy, &poses, i, &trial, l);
            assert_eq!(flags & 2, 0, "move {k}: the current pose overlapped");
            if near {
                excluded += 1;
            } else {
                compared += 1;
                assert_eq!(*flags, cpu_flags, "move {k}: overlap flags");
                let tol = 1e-3 + 2e-4 * scale;
                assert!(
                    (f64::from(*du) - cpu_du).abs() < tol,
                    "move {k}: ΔU {du} vs {cpu_du}"
                );
            }
            walls += usize::from(flags & 1 != 0);
            if *ok {
                accepted += 1;
                poses[i] = trial;
            }
        }
        eprintln!(
            "{compared} compared, {excluded} near an edge, {accepted} accepted, {walls} hit a wall"
        );
        assert!(excluded * 20 < compared && accepted > 100 && walls > 10);
        for (g, c) in gpu_final.frame.poses.iter().zip(&poses) {
            assert!((g.position - c.position).norm() < 1e-3);
        }
    }

    /// A symmetric proposal needs no Hastings factor (I1), so a pair samples
    /// r²e^(−βu(r)). Square well: wall below 5.5 Å, −2 kJ/mol to 6.5 Å, 0
    /// beyond (the table's nearest-bin rows make these the exact edges). For
    /// r ≤ L/2 the minimum-image density is ∝ r², so by hand
    /// P[5.5, 6.5) / P[6.5, 8) = e^(2/2.4789570)·(6.5³ − 5.5³)/(8³ − 6.5³)
    /// = 1.0219.
    #[test]
    #[ignore = "needs a GPU adapter: run in release with --ignored"]
    fn a_pair_samples_the_boltzmann_weight() {
        let Some(gpu) = gpu() else { return };
        let well = |r: f64, _: &Vector3, _: &Vector3| match r {
            r if r < 5.5 => f64::INFINITY,
            r if r < 6.5 => -2.0,
            _ => 0.0,
        };
        let energy = PairEnergy::new(test_tables::table(well)).unwrap();
        let dynamics = Dynamics::new(Diffusion::new(10.0, 1.0).unwrap(), 0.1).unwrap();
        let (l, copies) = (16.0, 1024);
        let start = [spaced_frame(2, l, 6.0, 21)];
        let mut p = launch(&gpu, &energy, dynamics, &start, copies, 5);
        p.advance(200);
        let mut inner = vec![0.0; copies];
        let mut outer = vec![0.0; copies];
        for _ in 0..100 {
            p.advance(10);
            for f in p.now() {
                let [a, b] = [&f.frame.poses[0], &f.frame.poses[1]];
                let r = kernel_minimum_image(b.position - a.position, l).norm();
                match r {
                    r if (5.5..6.5).contains(&r) => inner[f.frame.copy] += 1.0,
                    r if (6.5..8.0).contains(&r) => outer[f.frame.copy] += 1.0,
                    _ => {}
                }
            }
        }
        // Ratio of totals, with its error from copy-to-copy scatter.
        let (i, o): (f64, f64) = (inner.iter().sum(), outer.iter().sum());
        let ratio = i / o;
        let resid: Vec<f64> = inner
            .iter()
            .zip(&outer)
            .map(|(a, b)| a - ratio * b)
            .collect();
        let (_, three_se) = mean_3se(&resid);
        let tol = three_se * copies as f64 / o;
        let expected = (2.0 / 2.4789570f64).exp() * (6.5f64.powi(3) - 5.5f64.powi(3))
            / (8f64.powi(3) - 6.5f64.powi(3));
        eprintln!("ratio {ratio:.4} ± {tol:.4}, expected {expected:.4}");
        assert!((ratio - expected).abs() < tol);
    }

    /// The kernel works in f32, so the box must be finite there (I8).
    #[test]
    fn boxes_beyond_f32_are_refused() {
        let energy = walled_table();
        // One body: no pairs, so the overlap audit can't catch it; the
        // first wrap in f32 would make NaN coordinates.
        for l in [f64::INFINITY, 1e39] {
            let mut lone = spaced_frame(1, 20.0, 6.0, 1);
            lone.box_length = l;
            let spec = Spec {
                table: energy.table(),
                dynamics: dynamics(),
                box_length: l,
                start: std::slice::from_ref(&lone),
                copies: 1,
                seed: 0,
                half: false,
                pair_cache: true,
            };
            let err = check_start(&spec);
            assert!(
                matches!(err, Err(DynamicsError::BadStart(_))),
                "{l}: {err:?}"
            );
        }
    }

    /// Bad starts are refused before anything touches the GPU (I8): the
    /// kernel and readback assume n_bodies × copies poses inside one box at
    /// least twice the table's range (16 Å here), and σ_t < L/4.
    #[test]
    fn bad_starts_are_refused() {
        let energy = walled_table();
        let d = dynamics();
        let ok = spaced_frame(4, 20.0, 6.0, 1);
        let mut five = spaced_frame(5, 20.0, 6.0, 2);
        five.copy = 1;
        let mut wrong_box = ok.clone();
        wrong_box.box_length = 25.0;
        let small = spaced_frame(2, 12.0, 6.0, 3);
        let mut outside = ok.clone();
        outside.poses[0].position.x = 20.0;
        let bad: [(&[Frame], f64, usize); 6] = [
            (&[], 20.0, 2),
            (&[ok.clone(), five], 20.0, 2),
            (std::slice::from_ref(&ok), 20.0, 0),
            (std::slice::from_ref(&wrong_box), 20.0, 2),
            (std::slice::from_ref(&small), 12.0, 1),
            (std::slice::from_ref(&outside), 20.0, 1),
        ];
        for (start, l, copies) in bad {
            let spec = Spec {
                table: energy.table(),
                dynamics: d,
                box_length: l,
                start,
                copies,
                seed: 0,
                half: false,
                pair_cache: true,
            };
            let err = check_start(&spec);
            assert!(matches!(err, Err(DynamicsError::BadStart(_))), "{err:?}");
        }
        assert_eq!(
            check_start(&Spec {
                table: energy.table(),
                dynamics: d,
                box_length: 20.0,
                start: std::slice::from_ref(&ok),
                copies: 3,
                seed: 0,
                half: false,
                pair_cache: true
            }),
            Ok(4)
        );
        let big = Dynamics::new(Diffusion::new(10.0, 0.01).unwrap(), 1.25).unwrap(); // σ_t = 5 Å
        let mut box18 = spaced_frame(2, 18.0, 6.0, 4);
        box18.box_length = 18.0;
        let err = check_start(&Spec {
            table: energy.table(),
            dynamics: big,
            box_length: 18.0,
            start: std::slice::from_ref(&box18),
            copies: 1,
            seed: 0,
            half: false,
            pair_cache: true,
        });
        assert!(
            matches!(err, Err(DynamicsError::StepTooLarge { .. })),
            "{err:?}"
        );
    }

    /// The preview refuses what launch would: a table that packs in f32 but
    /// not in the f16 that `limits` force (energies past f16's range).
    #[test]
    fn estimate_packs_at_the_precision_it_reports() {
        let mild = test_tables::table(|r, a, _| -(r + a.x));
        let mut deep = mild.clone();
        deep.data[0] = -7e4;
        let size = table_size(&GpuTable::new(&mild).unwrap());
        // Bindings for the f16 chunks only; f32 needs more.
        let binding = (4 * size.words)
            .max(3 * size.energies_f32)
            .next_multiple_of(4);
        let chunks = (2 * size.energies_f32).div_ceil(binding);
        assert!((4 * size.energies_f32).div_ceil(binding) > chunks);
        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: binding,
            max_buffer_size: binding,
            max_storage_buffers_per_shader_stage: budget::OTHER_STORAGE_BINDINGS + chunks as u32,
            ..wgpu::Limits::default()
        };
        let ok = estimate(&mild, 2, 1, &limits).unwrap();
        assert_eq!(ok.precision, Precision::F16.into());
        assert!(estimate(&deep, 2, 1, &limits).is_err());
    }

    /// Sweeps count in 64 bits: across 2³² a run is the same however it is
    /// chunked, and sweep 2³² doesn't replay sweep 0's draws.
    #[test]
    #[ignore = "needs a GPU adapter: run in release with --ignored"]
    fn draws_never_repeat_past_two_to_the_32_sweeps() {
        let Some(gpu) = gpu() else { return };
        let energy = PairEnergy::new(test_tables::ideal_gas()).unwrap();
        let start = [random_frame(0, 8, 50.0, 9)];
        let run = |from: u64, chunks: &[u32]| {
            let mut p = launch(&gpu, &energy, dynamics(), &start, 2, 1);
            p.moves = from * 8;
            chunks.iter().for_each(|&n| p.advance(n));
            bits(&p.now())
        };
        let wrap = (1u64 << 32) - 2;
        assert_eq!(run(wrap, &[4]), run(wrap, &[1, 1, 1, 1]));
        assert_eq!(run(wrap, &[4]), run(wrap, &[2, 2]));
        assert_ne!(run(1 << 32, &[1]), run(0, &[1]));
    }

    /// A propagator built as `build` does, but laid out for `limits`, with
    /// (f16 energies, pair cache) chosen instead of the device's defaults:
    /// lets a test force several energy chunks, the f16 table or no cache.
    fn build_with(
        gpu: &Arc<GpuContext>,
        energy: &PairEnergy,
        start: &[Frame],
        copies: usize,
        seed: u64,
        limits: &wgpu::Limits,
        (half, pair_cache): (bool, bool),
    ) -> Propagator {
        let box_length = start[0].box_length;
        let spec = Spec {
            table: energy.table(),
            dynamics: dynamics(),
            box_length,
            start,
            copies,
            seed,
            half,
            pair_cache,
        };
        let build = Propagator::build(gpu.clone(), spec, limits, Mode::Sampling, &[]);
        pollster::block_on(build).unwrap()
    }

    /// Energies split over several bindings (the chunk accessor) give the
    /// same trajectory, bit for bit, as one binding.
    #[test]
    #[ignore = "needs a GPU adapter: run in release with --ignored"]
    fn chunked_energies_same_trajectory() {
        let Some(gpu) = gpu() else { return };
        let energy = walled_table();
        let n_energies = GpuTable::new(energy.table()).unwrap().energies().len() as u64;
        let start = [spaced_frame(12, 20.0, 6.0, 13)];
        let run = |limits: &wgpu::Limits, half| {
            let mut p = build_with(&gpu, &energy, &start, 4, 9, limits, (half, true));
            p.advance(50);
            p.now()
        };
        let one = run(&gpu.device.limits(), false);
        let mut small = gpu.device.limits();
        // ~3 chunks; binding stays a multiple of 4 bytes.
        small.max_storage_buffer_binding_size = 4 * n_energies.div_ceil(3);
        assert!(one.iter().map(|f| f.accepted).sum::<u64>() > 50);
        assert_eq!(bits(&one), bits(&run(&small, false)));
        // Bindings for exactly those chunks: the cache gives way, f32 stays.
        let tight = wgpu::Limits {
            max_storage_buffers_per_shader_stage: budget::OTHER_STORAGE_BINDINGS + 3,
            ..small.clone()
        };
        let p = build_with(&gpu, &energy, &start, 4, 9, &tight, (false, true));
        assert_eq!(p.layout.energy_chunks, 3);
        assert_eq!(p.layout.precision, Precision::F32);
        assert_eq!(p.layout.pair_cache_bytes, 0);
        assert_eq!(bits(&one), bits(&run(&tight, false)));
        // f16 energies: same acceptances for the most part, no overlaps.
        let half = run(&gpu.device.limits(), true);
        assert!(half.iter().all(|f| f.old_overlaps == 0));
    }

    impl Propagator {
        /// Each copy's cached N×N pair energies, as bits.
        fn cached_pairs(&self) -> Vec<Vec<u32>> {
            let n = self.params.n_bodies as usize;
            let bytes =
                pollster::block_on(self.gpu.read_buffers(&[self.cache.as_ref().unwrap()])).unwrap();
            let words: &[u32] = bytemuck::cast_slice(&bytes);
            words
                .chunks(n * (n + 1))
                .take(self.copies)
                .map(|c| c[..n * n].to_vec())
                .collect()
        }

        /// Refills the cache from the stored poses with the start audit's
        /// pass, as `audit_start` runs it.
        fn refill_cache(&self) {
            let mut params = self.params;
            for (first, rows) in dispatch_plan(1, params.n_bodies as usize, self.copies) {
                at_move(&mut params, first, rows);
                let bytes = bytemuck::bytes_of(&params);
                self.gpu.queue.write_buffer(&self.params_buffer, 0, bytes);
                self.gpu
                    .dispatch(&self.audit, &self.group, [self.copies as u32, 1]);
            }
        }
    }

    /// Walls below 5.5 Å, anisotropic out to 8 Å, filled at each entry's
    /// own pose so either lookup order describes the same configuration.
    fn walled_physical(pg: icotable::PointGroup) -> PairEnergy {
        let u = |a: &Pose, b: &Pose| {
            let d = b.position - a.position;
            let r = d.norm();
            if r < 5.5 {
                return f64::INFINITY;
            }
            let along = |q: &UnitQuaternion, v: Vector3| (q * Vector3::x()).dot(&v) / r;
            2.0 * (along(&a.orientation, d) + along(&b.orientation, -d)) + 0.5 * (8.0 - r)
        };
        PairEnergy::new(test_tables::physical_table_in(pg, u)).unwrap()
    }

    /// The tables the cache tests run on: legacy, whose two lookup orders
    /// disagree, and HalfTurn, whose slabs are symmetric.
    fn cache_tables() -> [(&'static str, PairEnergy); 2] {
        use icotable::PointGroup;
        [
            ("legacy", walled_table()),
            ("half-turn", walled_physical(PointGroup::ExchangeHalfTurn)),
        ]
    }

    /// Invariant: after any run of accepted and rejected moves, every cached
    /// pair energy equals a fresh lookup of the poses now stored, bit for
    /// bit, even on a legacy table whose two lookup orders round apart
    /// (`ordered_pair`). The audit pass recomputes every pair in place.
    /// N = 150 makes lanes stride over j in both the sweep and the commit.
    #[test]
    #[ignore = "needs a GPU adapter: run in release with --ignored"]
    fn pair_cache_matches_fresh_lookups_after_sweeps() {
        let Some(gpu) = gpu() else { return };
        let limits = gpu.device.limits();
        for (name, energy) in cache_tables() {
            for (n, l) in [(12, 20.0), (150, 45.0)] {
                let start = [spaced_frame(n, l, 6.0, 5)];
                let mut p = build_with(&gpu, &energy, &start, 3, 21, &limits, (false, true));
                let at_start = p.cached_pairs();
                p.advance(40);
                let now = p.now();
                let accepted: u64 = now.iter().map(|f| f.accepted).sum();
                let attempted: u64 = now.iter().map(|f| f.attempted).sum();
                assert!(accepted > 10 && accepted < attempted, "{name} N={n}");
                let cached = p.cached_pairs();
                assert_ne!(cached, at_start, "{name} N={n}: commits rewrite the cache");
                p.refill_cache();
                for (c, (a, b)) in cached.iter().zip(&p.cached_pairs()).enumerate() {
                    let stale = a.iter().zip(b).filter(|(x, y)| x != y).count();
                    assert_eq!(stale, 0, "{name} N={n} copy {c}: {stale} stale entries");
                }
            }
        }
    }

    /// Invariant: the cache changes no outcome. With and without it, the
    /// same seed gives the same trajectory bit for bit, on either table.
    #[test]
    #[ignore = "needs a GPU adapter: run in release with --ignored"]
    fn pair_cache_same_trajectory_as_lookups() {
        let Some(gpu) = gpu() else { return };
        let limits = gpu.device.limits();
        let start = [spaced_frame(40, 30.0, 6.0, 7)];
        for (name, energy) in cache_tables() {
            let run = |pair_cache| {
                let mut p = build_with(&gpu, &energy, &start, 4, 3, &limits, (false, pair_cache));
                assert_eq!(p.layout.pair_cache_bytes > 0, pair_cache, "{name}");
                p.advance(60);
                p.now()
            };
            let cached = run(true);
            assert!(
                cached.iter().map(|f| f.accepted).sum::<u64>() > 100,
                "{name}"
            );
            assert_eq!(bits(&cached), bits(&run(false)), "{name}");
        }
    }

    /// A copy's cache stays its own: copies started from different frames
    /// keep different caches, each matching a single-copy run of its frame.
    #[test]
    #[ignore = "needs a GPU adapter: run in release with --ignored"]
    fn pair_cache_is_per_copy() {
        let Some(gpu) = gpu() else { return };
        let limits = gpu.device.limits();
        let energy = walled_table();
        let starts = [
            spaced_frame(20, 25.0, 6.0, 1),
            spaced_frame(20, 25.0, 6.0, 2),
        ];
        let both = build_with(&gpu, &energy, &starts, 2, 0, &limits, (false, true));
        let caches = both.cached_pairs();
        assert_ne!(caches[0], caches[1]);
        for (c, start) in starts.iter().enumerate() {
            let one = build_with(
                &gpu,
                &energy,
                std::slice::from_ref(start),
                1,
                0,
                &limits,
                (false, true),
            );
            assert_eq!(one.cached_pairs()[0], caches[c], "copy {c}");
        }
    }

    /// With N > LANES (lanes stride over j), each move still matches the CPU.
    #[test]
    #[ignore = "needs a GPU adapter: run in release with --ignored"]
    fn every_move_matches_the_cpu_past_one_lane_per_body() {
        use crate::dmc::philox::gaussian4;
        use rand::{Rng, SeedableRng};
        let Some(gpu) = gpu() else { return };
        let energy = walled_table();
        let (n, sweeps, l) = (300usize, 6usize, 56.0);
        let start = spaced_frame(n, l, 6.0, 31);
        let mut rng = rand::rngs::StdRng::seed_from_u64(19);
        let script: Vec<[f32; 8]> = (0..n * sweeps)
            .map(|_| {
                let [sx, sy, sz, wx] = gaussian4(rng.gen());
                let [wy, wz, _, _] = gaussian4(rng.gen());
                let t = |x: f64| (0.3 * x) as f32;
                [
                    sx as f32,
                    sy as f32,
                    sz as f32,
                    rng.gen(),
                    t(wx),
                    t(wy),
                    t(wz),
                    0.0,
                ]
            })
            .collect();
        let new = Propagator::scripted(gpu, &energy, dynamics(), &start, &script);
        let mut p = pollster::block_on(new).unwrap();
        p.advance(sweeps as u32);
        let trace = pollster::block_on(p.trace());
        let gpu_final = p.now().remove(0);
        let mut poses: Vec<Pose> = start.poses.iter().map(f32_pose).collect();
        let (mut compared, mut walls) = (0, 0);
        for (k, (m, (du, flags, ok))) in script.iter().zip(&trace).enumerate() {
            let i = k % n;
            let s = Vector3::from([m[0], m[1], m[2]].map(f64::from));
            let w = Vector3::from([m[4], m[5], m[6]].map(f64::from));
            let moved = (poses[i].position + s).map(|x| x - l * (x / l).floor());
            let trial = f32_pose(&Pose {
                position: moved,
                orientation: UnitQuaternion::from_scaled_axis(w) * poses[i].orientation,
            });
            let (cpu_du, cpu_flags, near, scale) = cpu_move(&energy, &poses, i, &trial, l);
            assert_eq!(flags & 2, 0, "move {k}: the current pose overlapped");
            if !near {
                compared += 1;
                assert_eq!(*flags, cpu_flags, "move {k} (body {i}): overlap flags");
                let tol = 1e-3 + 2e-4 * scale;
                assert!(
                    (f64::from(*du) - cpu_du).abs() < tol,
                    "move {k} (body {i}): ΔU {du} vs {cpu_du}"
                );
            }
            walls += usize::from(flags & 1 != 0);
            if *ok {
                poses[i] = trial;
            }
        }
        eprintln!("{compared} compared, {walls} hit a wall");
        assert!(compared > 1000 && walls > 10);
        for (g, c) in gpu_final.frame.poses.iter().zip(&poses) {
            assert!((g.position - c.position).norm() < 1e-3);
        }
    }

    /// A start inside [0, L) in f64 can round to L in f32; what reads back
    /// must still be inside the box, so a run can restart from its own frame.
    #[test]
    #[ignore = "needs a GPU adapter: run in release with --ignored"]
    fn a_frame_read_back_restarts() {
        let Some(gpu) = gpu() else { return };
        let energy = walled_table();
        let l = 20.0;
        let mut start = spaced_frame(4, l, 6.0, 1);
        start.poses[0].position.x = l - 1e-9;
        let p = launch(&gpu, &energy, dynamics(), &[start], 1, 1);
        let back = p.now().remove(0).frame;
        let x = back.poses[0].position.x;
        assert!(x < l, "read back x = {x}, L = {l}");
        let back = [back];
        let again = Propagator::new(gpu.clone(), energy.table(), dynamics(), l, &back, 1, 1);
        assert!(pollster::block_on(again).is_ok());
    }

    /// The kernel assumes the current configuration never overlaps (I7), so
    /// a start with two bodies inside each other's wall must be refused, not
    /// run with that pair silently left out of ΔU.
    #[test]
    #[ignore = "needs a GPU adapter: run in release with --ignored"]
    fn an_overlapping_start_is_refused() {
        let Some(gpu) = gpu() else { return };
        let energy = walled_table();
        let mut start = spaced_frame(4, 20.0, 6.0, 1);
        start.poses[1].position = start.poses[0].position;
        start.poses[1].position.x = (start.poses[0].position.x + 3.0) % 20.0;
        let start = [start];
        let new = Propagator::new(gpu, energy.table(), dynamics(), 20.0, &start, 1, 0);
        let err = pollster::block_on(new).err();
        assert!(matches!(err, Some(DynamicsError::BadStart(_))), "{err:?}");
    }

    /// Overlaps are judged on what the GPU runs: 60.000003 and 65.0000031 Å
    /// are 5.0000001 Å apart in f64, clear of the 5 Å contact, but round to
    /// 60.0000038 and 65.0 in f32, which is contact.
    #[test]
    #[ignore = "needs a GPU adapter: run in release with --ignored"]
    fn overlaps_are_judged_in_f32() {
        let Some(gpu) = gpu() else { return };
        let energy = PairEnergy::new(test_tables::table(|_, _, _| 0.0)).unwrap();
        let mut start = random_frame(0, 2, 100.0, 1);
        start.poses[0].position = Vector3::new(60.000003, 50.0, 50.0);
        start.poses[1].position = Vector3::new(65.0000031, 50.0, 50.0);
        let (a, b) = (
            start.poses[0].position.x as f32,
            start.poses[1].position.x as f32,
        );
        assert!(b - a < 5.0, "the example must round into contact");
        let start = [start];
        let new = Propagator::new(gpu, energy.table(), dynamics(), 100.0, &start, 1, 0);
        let err = pollster::block_on(new).err();
        assert!(matches!(err, Some(DynamicsError::BadStart(_))), "{err:?}");
    }

    /// A step that carries a body straight through another must be refused
    /// even though both ends are 10 Å clear of contact: the path crosses the
    /// 5 Å contact sphere. Bodies at x = 10 and 20, body 0 jumps by +20.
    #[test]
    #[ignore = "needs a GPU adapter: run in release with --ignored"]
    fn a_step_through_another_body_is_refused() {
        let Some(gpu) = gpu() else { return };
        let energy = PairEnergy::new(test_tables::table(|_, _, _| 0.0)).unwrap();
        let mut start = random_frame(0, 2, 50.0, 1);
        start.poses[0].position = Vector3::new(10.0, 25.0, 25.0);
        start.poses[1].position = Vector3::new(20.0, 25.0, 25.0);
        // Body 0 jumps through body 1; body 1 then stays put. u = 0.5.
        let script = [
            [20.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0],
        ];
        let new = Propagator::scripted(gpu, &energy, dynamics(), &start, &script);
        let mut p = pollster::block_on(new).unwrap();
        p.advance(1);
        let trace = pollster::block_on(p.trace());
        assert_eq!(trace[0].1 & 1, 1, "crossing not flagged: {trace:?}");
        assert!(!trace[0].2, "crossing accepted");
        assert!(trace[1].2, "a zero step stays allowed");
    }

    /// A step may cross a periodic image of a body, not the minimum image
    /// from its start: in a 50 Å box, body 0 at x = 10 steps −32 Å through
    /// body 1's image at x = −16 and ends 6 Å clear of it. The reverse step
    /// meets body 1 head on, so refusing only that one breaks symmetry.
    #[test]
    #[ignore = "needs a GPU adapter: run in release with --ignored"]
    fn a_step_through_a_periodic_image_is_refused_both_ways() {
        let Some(gpu) = gpu() else { return };
        let energy = PairEnergy::new(test_tables::table(|_, _, _| 0.0)).unwrap();
        for (x0, step) in [(10.0, -32.0), (28.0, 32.0)] {
            let mut start = random_frame(0, 2, 50.0, 1);
            start.poses[0].position = Vector3::new(x0, 25.0, 25.0);
            start.poses[1].position = Vector3::new(34.0, 25.0, 25.0);
            let script = [
                [step, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0],
            ];
            let new = Propagator::scripted(gpu.clone(), &energy, dynamics(), &start, &script);
            let mut p = pollster::block_on(new).unwrap();
            p.advance(1);
            let trace = pollster::block_on(p.trace());
            assert_eq!(trace[0].1 & 1, 1, "step {step} from {x0} not flagged");
        }
    }
}
