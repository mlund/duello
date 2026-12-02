//! `duello nbody` runs from a saved scan; `nbody-expand` turns its
//! trajectory into bead XTC.

mod common;

use common::{duello, example, run, workdir};
use duello::nbody::trajectory::TrajectoryReader;

#[test]
fn nbody_runs_from_a_scan_and_expands_to_xtc() {
    let dir = workdir("nbody_cli");
    let protein = example("calvados3/2CDS.cif");
    run(duello(&dir)
        .args(["scan", "-1"])
        .arg(&protein)
        .arg("-2")
        .arg(&protein)
        .args([
            "--rmin",
            "20",
            "--rmax",
            "40",
            "--dr",
            "2",
            "--max-ndiv",
            "1",
        ])
        .args(["--molarity", "0.05", "--backend", "reference"])
        .args(["--savescan", "scan.duello.zip"]));

    run(duello(&dir)
        .args(["nbody", "--scan", "scan.duello.zip", "--bodies", "20"])
        .args(["--protein-molarity", "0.001", "--copies", "2"])
        .args(["--sweeps", "100", "--frame-interval", "10", "-o", "run.1"])
        .args(["--fixed-steps", "--translation", "2", "--rotation", "0.1"])
        .args(["--msa-diameter", "30", "--msa-debye-length", "12"]));

    let csv = std::fs::read_to_string(dir.join("run.1.csv")).unwrap();
    assert!(csv.contains("# bodies: 20\n"), "{csv}");
    assert!(csv.contains("# translation step/Å: 2.0000\n"), "{csv}");
    assert!(csv.contains("# rotation step/rad: 0.1000\n"), "{csv}");
    assert!(
        csv.contains("σ = 30.0 Å") && csv.contains("Debye length 12.0 Å"),
        "{csv}"
    );
    let rows = csv.lines().skip_while(|l| l.starts_with('#')).skip(1);
    assert!(rows.count() > 10, "{csv}");

    let trajectory = std::fs::read(dir.join("run.1.traj")).unwrap();
    let reader = TrajectoryReader::new(&trajectory[..]).unwrap();
    let beads = 20 * reader.header().reference.positions.len();
    let frames: Vec<_> = reader.map(Result::unwrap).collect();
    // 100 production sweeps at 10 per frame, in each of two copies.
    assert_eq!(frames.len(), 20);

    // Writing over the input must fail and leave it intact, whether caught by
    // the extension check or, for an input that ends in .xtc, the path check.
    std::fs::write(dir.join("in.xtc"), &trajectory).unwrap();
    for (input, output) in [("run.1.traj", "run.1.traj"), ("in.xtc", "in.xtc")] {
        let clobber = duello(&dir)
            .args(["nbody-expand", input, "-o", output])
            .output()
            .unwrap();
        assert!(!clobber.status.success(), "{input} -> {output}");
        assert_eq!(std::fs::read(dir.join(input)).unwrap(), trajectory);
    }

    run(duello(&dir).args(["nbody-expand", "run.1.traj", "-o", "run.xtc", "--copy", "1"]));
    let xtc_frames = |name: &str| {
        let xtc = std::fs::read(dir.join(name)).unwrap();
        molly::XTCReader::new(&xtc[..]).read_all_frames().unwrap()
    };
    let one_copy = xtc_frames("run.xtc");
    assert_eq!(one_copy.len(), 10);
    assert_eq!(one_copy[0].positions.len(), 3 * beads);
    let xyz = std::fs::read_to_string(dir.join("run.xyz")).unwrap();
    assert_eq!(xyz.lines().next(), Some(beads.to_string().as_str()));

    run(duello(&dir).args([
        "nbody-expand",
        "run.1.traj",
        "-o",
        "all.xtc",
        "--all-copies",
    ]));
    assert_eq!(xtc_frames("all.xtc").len(), 20);
}

/// `--dynamic`: equilibrate, then Dynamic MC on the GPU from 2CDS's
/// hydrodynamics; writes the diffusion table, the record and a format-2
/// trajectory that `nbody-expand` reads.
#[test]
#[ignore = "needs a GPU adapter: run in release with --ignored"]
fn nbody_dynamic_runs_on_the_gpu() {
    if !duello::backend::GpuBackend::is_available() {
        eprintln!("skipping: no GPU");
        return;
    }
    let dir = workdir("nbody_dynamic_cli");
    let protein = example("calvados3/2CDS.cif");
    run(duello(&dir)
        .args(["scan", "-1"])
        .arg(&protein)
        .arg("-2")
        .arg(&protein)
        .args([
            "--rmin",
            "20",
            "--rmax",
            "40",
            "--dr",
            "2",
            "--max-ndiv",
            "1",
        ])
        .args(["--molarity", "0.05", "--backend", "reference"])
        .args(["--savescan", "scan.duello.zip"]));
    run(duello(&dir)
        .args(["nbody", "--scan", "scan.duello.zip", "--bodies", "20"])
        .args(["--protein-molarity", "0.001", "-o", "dyn"])
        .args(["--dynamic", "--structure"])
        .arg(&protein)
        .args(["--burn-in", "0.2", "--dynamic-production", "2"])
        .args(["--dynamic-copies", "3"]));

    let csv = std::fs::read_to_string(dir.join("dyn.diffusion.csv")).unwrap();
    assert!(csv.contains("lag_ns,msd_A2,c1,c2,trace_q\n"), "{csv}");
    let json = std::fs::read_to_string(dir.join("dyn.dynamics.json")).unwrap();
    let record: duello::dmc::DynamicRecord = serde_json::from_str(&json).unwrap();
    assert!(record.report.reference.model.contains("hydrocrab"));
    assert!(record.report.acceptance.is_some_and(|a| a > 0.5));

    let trajectory = std::fs::read(dir.join("dyn.dynamics.traj")).unwrap();
    let reader = TrajectoryReader::new(&trajectory[..]).unwrap();
    let stride = reader.header().sweeps_per_frame as f64;
    let dynamics = reader.header().dynamics.clone().unwrap();
    let frames = reader.count() as u64;
    assert_eq!(frames, 3 * record.report.frames);
    assert_eq!(stride * dynamics.time_step, record.report.frame_interval);
    run(duello(&dir).args(["nbody-expand", "dyn.dynamics.traj", "-o", "dyn.xtc"]));
}
