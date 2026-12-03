//! Dynamic MC speed on a real table: ms per sweep against bodies and
//! copies, the wall time of one watchdog-bounded dispatch, and what a frame
//! readback costs. Not a test; prints numbers. Run on an idle machine:
//!
//! `DUELLO_BENCH_ARCHIVE=$PWD/lys.duello.zip cargo test --release -p duello \
//!   --lib dmc_benchmark -- --ignored --nocapture`

use super::tests::{gpu, mean_3se, spaced_frame};
use super::*;
use crate::dmc::hydro::Diffusion;
use crate::nbody::bench::archive;
use std::time::Instant;

/// Lysozyme at 25 °C, about: D_t ≈ 10.6 Å²/ns, D_r ≈ 0.02 /ns; default step.
fn dynamics() -> Dynamics {
    Dynamics::with_default_step(Diffusion::new(10.6, 0.02).unwrap()).unwrap()
}

/// `n` bodies at `molarity`, centres at least 1.4 contact distances apart.
fn launch(
    gpu: &Arc<GpuContext>,
    table: &Table6DAdaptive<f32>,
    n: usize,
    copies: usize,
    molarity: f64,
) -> Option<Propagator> {
    let l = crate::nbody::box_length(n, molarity).max(2.0 * table.rmax);
    let start = [spaced_frame(n, l, 1.4 * table.rmin, 11)];
    let new = Propagator::new(gpu.clone(), table, dynamics(), l, &start, copies, 3);
    pollster::block_on(new)
        .map_err(|e| println!("N={n:>3} copies={copies:>3}: {e}"))
        .ok()
}

/// Wall seconds of `f` and the GPU work it queued.
fn timed(gpu: &GpuContext, f: impl FnOnce()) -> f64 {
    gpu.wait_idle().unwrap();
    let start = Instant::now();
    f();
    gpu.wait_idle().unwrap();
    start.elapsed().as_secs_f64()
}

/// ms per sweep (all copies together) and pair lookups per second.
fn sweep_speed(p: &mut Propagator, n: usize, copies: usize) {
    p.advance(2); // warm-up
    let pairs_per_sweep = (n * (n - 1) * copies) as f64;
    let sweeps = (2e8 / pairs_per_sweep).clamp(4.0, 4000.0) as u32;
    let s = timed(&p.gpu.clone(), || p.advance(sweeps));
    let frames = p.now();
    let accepted: u64 = frames.iter().map(|f| f.accepted).sum();
    let attempted: u64 = frames.iter().map(|f| f.attempted).sum();
    println!(
        "N={n:>3} copies={copies:>3}: {:>8.3} ms/sweep, {:>8.3} µs/copy-sweep, {:.2e} pairs/s, acceptance {:.3}",
        1e3 * s / f64::from(sweeps),
        1e6 * s / f64::from(sweeps) / copies as f64,
        pairs_per_sweep * f64::from(sweeps) / s,
        accepted as f64 / attempted as f64
    );
}

/// One dispatch at both bounds of `budget.rs`, against GPU watchdogs (about
/// 2 s on Windows; browsers lose the device at a few seconds).
fn dispatch_time(p: &mut Propagator, n: usize, copies: usize) {
    let moves = moves_per_dispatch(n, copies);
    let s = timed(&p.gpu.clone(), || p.dispatch_moves(moves as u32));
    println!(
        "N={n:>3} copies={copies:>3}: one dispatch of {moves} moves ({} pairs/copy, {:.1e} in all): {:.1} ms",
        moves * n as u64,
        (moves * n as u64 * copies as u64) as f64,
        1e3 * s
    );
}

/// A frame readback, and the staging buffer each one allocates.
fn readback_cost(p: &mut Propagator, n: usize, copies: usize) {
    let reps = 50;
    let s = timed(&p.gpu.clone(), || {
        for _ in 0..reps {
            pollster::block_on(p.frames()).unwrap();
        }
    });
    let bytes = (POSE_BYTES + IMAGE_BYTES) * n * copies + 4 * COUNTER_WORDS * copies;
    let start = Instant::now();
    for _ in 0..1000 {
        drop(p.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
    }
    let create = start.elapsed().as_secs_f64() / 1000.0;
    println!(
        "N={n:>3} copies={copies:>3}: readback of {bytes} B {:.3} ms blocking; staging buffer creation {:.1} µs",
        1e3 * s / f64::from(reps),
        1e6 * create
    );
}

#[test]
#[ignore = "needs DUELLO_BENCH_ARCHIVE and a GPU; run on an idle machine"]
fn dmc_benchmark() {
    let Some(archive) = archive() else {
        return eprintln!("set DUELLO_BENCH_ARCHIVE to a scan archive");
    };
    let Some(gpu) = gpu() else { return };
    let table = &archive.table;
    println!(
        "table: R {}–{} Å, {:.1} MB of energies",
        table.rmin,
        table.rmax,
        table.data.len() as f64 * 4e-6,
    );
    let molarity = 0.02;
    for n in [50, 100, 200, 400] {
        for copies in [1, 8, 24, 48, 96] {
            if let Some(mut p) = launch(&gpu, table, n, copies, molarity) {
                sweep_speed(&mut p, n, copies);
            }
        }
    }
    for (n, copies) in [
        (1, 65_535),
        (2, 4096),
        (50, 1),
        (50, 96),
        (200, 1),
        (200, 24),
        (200, 96),
        (400, 96),
    ] {
        if let Some(mut p) = launch(&gpu, table, n, copies, molarity) {
            dispatch_time(&mut p, n, copies);
        }
    }
    for (n, copies) in [(200, 24), (400, 96)] {
        if let Some(mut p) = launch(&gpu, table, n, copies, molarity) {
            readback_cost(&mut p, n, copies);
        }
    }
}

/// Per copy: mean squared displacement of the bodies since `start`, and
/// the acceptance.
fn per_copy(frames: &[DynamicFrame], start: &Frame) -> (Vec<f64>, Vec<f64>) {
    let msd = |f: &DynamicFrame| {
        let n = start.poses.len();
        (0..n)
            .map(|i| (f.unwrapped(i) - start.poses[i].position).norm_squared())
            .sum::<f64>()
            / n as f64
    };
    let acceptance = |f: &DynamicFrame| f.accepted as f64 / f.attempted as f64;
    (
        frames.iter().map(msd).collect(),
        frames.iter().map(acceptance).collect(),
    )
}

/// What `start` would upload under `limits`.
fn upload_plan(table: &Table6DAdaptive<f32>, label: &str, limits: &wgpu::Limits) {
    match estimate(table, 100, 48, limits) {
        Ok(s) => println!(
            "{label}: {:?} table {:.1} MB in {} binding(s), {:.1} MB in all",
            s.precision,
            s.table_bytes as f64 * 1e-6,
            s.table_bindings,
            s.total_bytes as f64 * 1e-6
        ),
        Err(e) => println!("{label}: {e}"),
    }
}

/// f16 energies carry 2⁻¹¹ relative rounding, which must not move
/// diffusion at 20 mM. Seeds differ, so agreement is within statistical
/// error: the MSD after 20 ns and the acceptance within 3 combined
/// standard errors over 48 copies. Run on a `max_ndiv 4` scan (Stage 6).
#[test]
#[ignore = "needs DUELLO_BENCH_ARCHIVE and a GPU"]
fn half_precision_diffuses_as_full() {
    let Some(archive) = archive() else {
        return eprintln!("set DUELLO_BENCH_ARCHIVE to a scan archive");
    };
    let Some(gpu) = gpu() else { return };
    let table = &archive.table;
    for precision in [Precision::F32, Precision::F16] {
        let packed = GpuTable::new_with(table, precision).unwrap();
        let words = packed.words().len() + packed.energies().len();
        println!("GpuTable {precision:?}: {:.1} MB", 4e-6 * words as f64);
    }
    upload_plan(table, "this adapter", &gpu.device.limits());
    upload_plan(table, "WebGPU defaults", &wgpu::Limits::default());

    let (n, copies) = (100, 48);
    let l = crate::nbody::box_length(n, 0.02).max(2.0 * table.rmax);
    let start = [spaced_frame(n, l, 1.4 * table.rmin, 11)];
    let run = |half: bool, seed: u64| {
        let spec = Spec {
            table,
            dynamics: dynamics(),
            box_length: l,
            start: &start,
            copies,
            seed,
            half,
            pair_cache: true,
        };
        let limits = gpu.device.limits();
        let build = Propagator::build(gpu.clone(), spec, &limits, Mode::Sampling, &[]);
        let mut p = pollster::block_on(build).unwrap();
        let sweeps = (20.0 / dynamics().sweep_time()).round() as u32;
        p.advance(sweeps);
        per_copy(&p.now(), &start[0])
    };
    let (msd32, acc32) = run(false, 1);
    let (msd16, acc16) = run(true, 2);
    for (what, a, b) in [("MSD (Å²)", msd32, msd16), ("acceptance", acc32, acc16)] {
        let ((a, sa), (b, sb)) = (mean_3se(&a), mean_3se(&b));
        let tol = sa.hypot(sb);
        println!("{what}: f32 {a:.4} ± {sa:.4}, f16 {b:.4} ± {sb:.4} (3 SE)");
        assert!((a - b).abs() < tol, "{what}: {a} vs {b}, tolerance {tol}");
    }
}

/// µs per move of one copy, alone and among 48: what a move costs, for
/// profiling the kernel by ablation (edit a stage out, rerun).
#[test]
#[ignore = "needs DUELLO_BENCH_ARCHIVE and a GPU: run in release with --ignored"]
fn move_profile() {
    let Some(archive) = archive() else {
        return eprintln!("set DUELLO_BENCH_ARCHIVE to a scan archive");
    };
    let Some(gpu) = gpu() else { return };
    for n in [50, 100, 200] {
        for copies in [1, 48] {
            let Some(mut p) = launch(&gpu, &archive.table, n, copies, 0.02) else {
                continue;
            };
            p.advance(2);
            let sweeps = (40_000 / n) as u32;
            let s = timed(&p.gpu.clone(), || p.advance(sweeps));
            let per_move = 1e6 * s / (f64::from(sweeps) * n as f64);
            println!("N={n:>3} copies={copies:>2}: {per_move:7.2} µs/move");
        }
    }
}
