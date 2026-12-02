use super::*;
use crate::dmc::spec::reference;
use crate::nbody::run_tests::archive;
use crate::nbody::trajectory::{TrajectoryHeader, TrajectoryReader};
use crate::nbody::Pose;
use crate::{UnitQuaternion, Vector3};
use std::cell::Cell;
use std::rc::Rc;

/// Opens and shuts the fake GPU's completions and readbacks.
#[derive(Clone, Default)]
struct Gates {
    done: Rc<Cell<bool>>,
    read: Rc<Cell<bool>>,
    /// Old-pose overlaps the next frames report; must be 0 (I7).
    overlaps: Rc<Cell<u64>>,
}

/// Finishes work only while its gate is open; frames drift along x.
struct Fake {
    gates: Gates,
    sweep: u64,
    copies: usize,
    n_bodies: usize,
}

fn gated<T: 'static>(gate: &Rc<Cell<bool>>, value: T) -> Pending<T> {
    let (gate, mut value) = (gate.clone(), Some(value));
    Box::pin(std::future::poll_fn(move |_| match gate.get() {
        true => std::task::Poll::Ready(Ok(value.take().expect("polled once ready"))),
        false => std::task::Poll::Pending,
    }))
}

impl Engine for Fake {
    fn advance(&mut self, sweeps: u32) -> Pending<()> {
        self.sweep += u64::from(sweeps);
        gated(&self.gates.done, ())
    }

    fn read(&mut self) -> Pending<Vec<DynamicFrame>> {
        let frame = |copy| DynamicFrame {
            frame: Frame {
                copy,
                sweep: self.sweep,
                box_length: 100.0,
                poses: (0..self.n_bodies)
                    .map(|i| Pose {
                        position: Vector3::new(0.01 * self.sweep as f64, 10.0 * i as f64, 0.0),
                        orientation: UnitQuaternion::identity(),
                    })
                    .collect(),
            },
            images: vec![[0; 3]; self.n_bodies],
            accepted: self.sweep * self.n_bodies as u64 / 2,
            attempted: self.sweep * self.n_bodies as u64,
            old_overlaps: self.gates.overlaps.get(),
        };
        gated(&self.gates.read, (0..self.copies).map(frame).collect())
    }

    fn poll(&self) -> Result<(), DynamicsError> {
        Ok(())
    }
}

/// δt = 0.03 ns; burn-in 0.3 ns = 10 sweeps; frames asked every 0.1 ns,
/// realised every round(0.1/0.03) = 3 sweeps = 0.09 ns; 0.9 ns of
/// production = 10 intervals, so the last frame is at sweep 40.
fn spec() -> DynamicSpec {
    DynamicSpec {
        copies: 2,
        burn_in: 0.3,
        production: 0.9,
        frame_interval: 0.1,
        time_step: Some(0.03),
        diffusion: Some([10.0, 0.02]),
        ..DynamicSpec::default()
    }
}

fn fake_run(spec: DynamicSpec) -> (DynamicRun, Gates) {
    let archive = archive(true, &["X"]);
    let reference = reference(&archive, None, &spec).unwrap();
    let gates = Gates::default();
    let fake = Fake {
        gates: gates.clone(),
        sweep: 0,
        copies: spec.copies,
        n_bodies: 3,
    };
    let setup = Setup::new(&archive, reference, 3, 100.0, true, spec).unwrap();
    let run = DynamicRun::with_engine(Box::new(fake), setup, GpuStatus::default()).unwrap();
    (run, gates)
}

/// Steps `sweeps` at a time, settling between, until `until` holds.
fn drive_by(
    run: &mut DynamicRun,
    sweeps: u64,
    until: impl Fn(&DynamicProgress) -> bool,
) -> DynamicProgress {
    // A real GPU needs wall time; the fake answers at once.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while std::time::Instant::now() < deadline {
        run.step(sweeps).unwrap();
        run.settle().unwrap();
        if until(&run.progress()) {
            return run.progress();
        }
        std::thread::sleep(std::time::Duration::from_micros(100));
    }
    panic!("not reached: {:?}", run.progress());
}

fn drive(run: &mut DynamicRun, until: impl Fn(&DynamicProgress) -> bool) -> DynamicProgress {
    drive_by(run, 1, until)
}

fn open(gates: &Gates) {
    gates.done.set(true);
    gates.read.set(true);
}

// Invariants I3, I8, I9: one clock; nothing observed in burn-in; frames at
// a whole-sweep stride whose realised interval is what's reported.
#[test]
fn phases_follow_the_proposal_clock() {
    let (mut run, gates) = fake_run(spec());
    open(&gates);
    run.step(5).unwrap();
    run.settle().unwrap();
    let p = run.progress();
    assert_eq!((p.phase, p.completed_sweeps), (Phase::BurnIn, 5));
    approx::assert_relative_eq!(p.time, 0.15, max_relative = 1e-12);
    assert_eq!(run.report().frames, 0);

    run.step(5).unwrap();
    run.settle().unwrap();
    assert_eq!(run.progress().phase, Phase::Production);
    assert_eq!(run.report().frames, 1);

    let p = drive_by(&mut run, 1000, |p| p.phase == Phase::Done);
    assert_eq!((p.phase, p.completed_sweeps), (Phase::Done, 40));
    approx::assert_relative_eq!(p.time, 1.2, max_relative = 1e-12);
    let report = run.report();
    assert_eq!(report.frames, 11);
    approx::assert_relative_eq!(report.frame_interval, 0.09, max_relative = 1e-12);
    assert_eq!(report.acceptance, Some(0.5));
}

// Invariant I13: a stalled GPU bounds the work queued during burn-in.
#[test]
fn a_stalled_gpu_stops_submissions() {
    let (mut run, _gates) = fake_run(spec());
    for _ in 0..20 {
        run.step(1).unwrap();
        run.settle().unwrap();
    }
    let p = run.progress();
    assert_eq!(p.completed_sweeps, 0);
    assert_eq!(p.submitted_sweeps, MAX_OUTSTANDING_SUBMISSIONS as u64);
    let status = run.gpu_status();
    assert_eq!(
        status.outstanding_submissions as usize,
        MAX_OUTSTANDING_SUBMISSIONS
    );
}

// Invariant I13: a chunk ending on a frame waits for a readback slot, while
// chunks ending before it still go.
#[test]
fn a_frame_chunk_waits_for_a_readback_slot() {
    let (mut run, gates) = fake_run(spec());
    gates.done.set(true);
    for _ in 0..40 {
        run.step(1).unwrap();
        run.settle().unwrap();
    }
    // Frames at 10 and 13 hold both slots; 14 and 15 go, 16 waits.
    assert_eq!(run.progress().submitted_sweeps, 15);
    assert_eq!(
        run.gpu_status().pending_readbacks as usize,
        MAX_PENDING_READBACKS
    );
    gates.read.set(true);
    run.settle().unwrap();
    assert_eq!(run.report().frames, 2);
    run.step(1).unwrap();
    assert_eq!(run.progress().submitted_sweeps, 16);
}

// Invariant I13: Done waits for the last frame to settle, and includes it.
#[test]
fn done_waits_for_the_last_frame() {
    let (mut run, gates) = fake_run(spec());
    open(&gates);
    drive(&mut run, |p| p.submitted_sweeps == 39);
    gates.read.set(false);
    run.step(1).unwrap();
    run.settle().unwrap();
    let p = run.progress();
    assert_eq!((p.phase, p.completed_sweeps), (Phase::Production, 40));
    assert_eq!(run.report().frames, 10);
    gates.read.set(true);
    assert!(!run.settle().unwrap());
    assert_eq!(run.progress().phase, Phase::Done);
    assert_eq!(run.report().frames, 11);
}

#[test]
fn no_adapter_is_no_gpu() {
    let gpu = Gpu::from_adapter(Err(anyhow::anyhow!("no adapter")));
    assert!(matches!(gpu, Err(DynamicsError::NoGpu)));
}

fn gpu() -> Option<Gpu> {
    crate::dmc::propagator::tests::gpu().map(Gpu)
}

/// Ten bodies at least 6 Å apart (contact at 5 Å) in a 40 Å box.
fn spaced_start() -> Frame {
    crate::dmc::propagator::tests::spaced_frame(10, 40.0, 6.0, 7)
}

fn start(
    gpu: &Gpu,
    reference: DynamicReference,
    frames: &[Frame],
) -> Result<DynamicRun, DynamicsError> {
    let archive = archive(true, &["X"]);
    let run = DynamicRun::start(&archive, reference, frames, true, spec(), gpu);
    pollster::block_on(run)
}

fn given_reference() -> DynamicReference {
    reference(&archive(true, &["X"]), None, &spec()).unwrap()
}

// Invariant I8: only valid starts get in.
#[test]
#[ignore = "needs a GPU adapter: run in release with --ignored"]
fn bad_starts_are_refused() {
    let Some(gpu) = gpu() else { return };
    let mut skewed = spaced_start();
    let q = nalgebra::Quaternion::new(1.0, 0.5, 0.0, 0.0);
    skewed.poses[3].orientation = UnitQuaternion::new_unchecked(q);
    let mut outside = spaced_start();
    outside.poses[0].position.x = 40.5;
    for bad in [skewed, outside] {
        let r = start(&gpu, given_reference(), &[bad]);
        assert!(
            matches!(r, Err(DynamicsError::BadStart(_))),
            "{:?}",
            r.err()
        );
    }
}

// Invariants I2, I3: steps come from the reference handed in, never from
// hydrodynamics again; four times D_t doubles σ_t.
#[test]
#[ignore = "needs a GPU adapter: run in release with --ignored"]
fn start_takes_its_steps_from_the_reference() {
    let Some(gpu) = gpu() else { return };
    let given = given_reference();
    let doctored = DynamicReference {
        d_t: 4.0 * given.d_t,
        ..given.clone()
    };
    let run = start(&gpu, doctored, &[spaced_start()]).unwrap();
    let used = run.report().reference;
    approx::assert_relative_eq!(
        used.translation_sigma,
        2.0 * given.translation_sigma,
        max_relative = 1e-12
    );
    assert_eq!(used.rotation_sigma, given.rotation_sigma);
}

/// An `NBodyRun` on the test archive, run into production.
fn equilibrated() -> crate::nbody::NBodyRun {
    use crate::nbody::run_tests::{run_to, spec, UNIT};
    use crate::nbody::{NBodyRun, Stage};
    let mut run = NBodyRun::start(&archive(true, &["X"]), spec(), UNIT).unwrap();
    run_to(&mut run, |s| matches!(s, Stage::Production { .. }));
    run
}

// Invariant I8: equilibration is shared and untouched by what follows.
#[test]
#[ignore = "needs a GPU adapter: run in release with --ignored"]
fn equilibration_is_the_same_with_dynamics_after() {
    let Some(gpu) = gpu() else { return };
    let alone = equilibrated();
    let mut handed_over = equilibrated();
    let mut dynamics = start(&gpu, given_reference(), &handed_over.frames()).unwrap();
    drive_by(&mut dynamics, 100, |p| p.phase == Phase::Done);
    assert_eq!(alone.energy_trace(), handed_over.energy_trace());
    assert_eq!(alone.frames(), handed_over.frames());
    handed_over.step(10).unwrap();
}

fn recorded(cap: u64) -> DynamicRun {
    let spec = DynamicSpec {
        record_trajectory: true,
        max_trajectory_bytes: cap,
        ..spec()
    };
    let (mut run, gates) = fake_run(spec);
    open(&gates);
    drive_by(&mut run, 1000, |p| p.phase == Phase::Done);
    run
}

fn read_trajectory(bytes: &[u8]) -> (TrajectoryHeader, Vec<Frame>) {
    let reader = TrajectoryReader::new(bytes).unwrap();
    let header = reader.header().clone();
    (header, reader.map(Result::unwrap).collect())
}

// Invariant I9: a v2 trajectory of unwrapped positions at the realised
// stride, with the clock in its header.
#[test]
fn the_trajectory_records_every_frame_with_its_clock() {
    let run = recorded(u64::MAX);
    let (header, frames) = read_trajectory(run.trajectory().unwrap());
    let dynamics = header.dynamics.unwrap();
    assert_eq!(
        (header.sweeps_per_frame, header.equilibration_sweeps),
        (3, 10)
    );
    assert_eq!(dynamics.time_step, 0.03);
    assert_eq!((dynamics.d_t, dynamics.d_r), (10.0, 0.02));
    assert!(header.equilibrated);
    // 11 frames of 2 copies; the fake's bodies drift 0.01 Å per sweep.
    assert_eq!(frames.len(), 22);
    let last = frames.last().unwrap();
    assert_eq!((last.copy, last.sweep), (1, 40));
    approx::assert_relative_eq!(last.poses[0].position.x, 0.4, max_relative = 1e-12);
    assert!(!run.report().trajectory_truncated);
}

// Recording stops at the byte cap, leaving a valid file; analysis goes on.
#[test]
fn recording_stops_at_the_byte_cap() {
    let full = recorded(u64::MAX).trajectory().unwrap().len() as u64;
    let record = (4 + 8 + 8 + 56 * 3) as u64;
    let header = full - 22 * record;
    let run = recorded(header + 10 * record);
    let bytes = run.trajectory().unwrap();
    assert_eq!(bytes.len() as u64, header + 10 * record);
    assert_eq!(read_trajectory(bytes).1.len(), 10);
    let report = run.report();
    assert!(report.trajectory_truncated);
    assert_eq!(report.frames, 11);
}

#[test]
fn nothing_is_recorded_unless_asked() {
    let (run, _) = fake_run(spec());
    assert!(run.trajectory().is_none());
}

/// Three bodies of 1 g/mol in (100 Å)³ = 10⁻²¹ L: 3/(N_A·10⁻²¹) mol/L
/// = 4.9816 mM, times 1 g/mol = 4.9816·10⁻³ mg/mL.
#[test]
fn concentration_follows_the_box() {
    let (run, _) = fake_run(spec());
    let c = run.report().experimental.concentration;
    approx::assert_relative_eq!(c, 3.0 / 602.214_076, max_relative = 1e-9);
}

/// The view shows the last settled frame, never one still in flight.
#[test]
fn the_latest_frame_is_the_last_settled() {
    let (mut run, gates) = fake_run(spec());
    gates.done.set(true);
    drive(&mut run, |p| p.submitted_sweeps == 15);
    assert!(run.frame(0).is_none());
    gates.read.set(true);
    run.settle().unwrap();
    assert_eq!(run.frame(1).map(|f| f.sweep), Some(13));
    assert!(run.frame(2).is_none());
}

#[test]
#[ignore = "needs a GPU adapter: run in release with --ignored"]
fn the_upload_is_as_estimated() {
    let Some(gpu) = gpu() else { return };
    let run = start(&gpu, given_reference(), &[spaced_start()]).unwrap();
    let estimate = estimate_upload(&archive(true, &["X"]), 10, 2, &gpu.limits()).unwrap();
    assert_eq!(run.gpu_status(), estimate);
    assert!(estimate.table_bytes > 0 && estimate.total_bytes > estimate.table_bytes);
}

// A failed run stays failed with its first error, rather than going on to
// misreport later frames.
#[test]
fn an_error_sticks() {
    let (mut run, gates) = fake_run(spec());
    open(&gates);
    gates.overlaps.set(1);
    let first = (0..20)
        .find_map(|_| run.step(1).and_then(|_| run.settle()).err())
        .unwrap();
    assert!(matches!(first, DynamicsError::Gpu(_)), "{first}");
    gates.overlaps.set(0);
    assert_eq!(run.step(100).unwrap_err(), first);
    assert_eq!(run.settle().unwrap_err(), first);
}

// Invariant I8: replicas of one start are observed only after burn-in, so
// a burn-in shorter than half a sweep still runs one.
#[test]
fn a_requested_burn_in_is_never_rounded_away() {
    let spec = DynamicSpec {
        burn_in: 0.01,
        ..spec()
    };
    let (mut run, gates) = fake_run(spec);
    open(&gates);
    drive_by(&mut run, 1, |p| p.completed_sweeps >= 1);
    let first = run.frame(0).map(|f| f.sweep);
    assert_eq!(first, Some(1), "copy 0 observed before any burn-in");
}

// Invariant I8: without burn-in, copies replicated from fewer frames would
// be observed identical.
#[test]
fn replicas_need_a_burn_in() {
    let frame = crate::dmc::propagator::tests::spaced_frame(10, 40.0, 6.0, 7);
    let r = check_start(&archive(true, &["X"]), std::slice::from_ref(&frame), 2, 0.0);
    assert!(matches!(r, Err(DynamicsError::BadStart(_))), "{r:?}");
    let two = [frame.clone(), Frame { copy: 1, ..frame }];
    assert!(check_start(&archive(true, &["X"]), &two, 2, 0.0).is_ok());
}

// Invariant I8: `start` refuses frames off the unit sphere, NaN included.
#[test]
fn a_nan_orientation_is_a_bad_start() {
    let mut frame = crate::dmc::propagator::tests::spaced_frame(10, 40.0, 6.0, 7);
    let q = nalgebra::Quaternion::new(f64::NAN, 0.0, 0.0, 0.0);
    frame.poses[3].orientation = UnitQuaternion::new_unchecked(q);
    let r = check_start(&archive(true, &["X"]), &[frame], 2, 0.3);
    assert!(matches!(r, Err(DynamicsError::BadStart(_))), "{r:?}");
}
