//! Pins CLI scan results so refactors of the setup path (loading, coarse-graining,
//! pair merging, pair matrix) can be checked for unchanged behaviour.
//!
//! Golden values come from `--backend reference`, which is deterministic.

mod common;

use common::{duello, example, rel_close, run, workdir};
use std::path::Path;
use std::process::Command;

const REL_TOL: f64 = 1e-9;

/// Small and fast; resolution is irrelevant to a behaviour check.
const COARSE: [&str; 8] = [
    "--dr",
    "2",
    "--max-ndiv",
    "1",
    "--molarity",
    "0.05",
    "--backend",
    "reference",
];

/// Coarse cppm pair scan; `mol2` may be relative to `dir`.
fn cppm_scan(dir: &Path, mol1: &str, mol2: &Path) -> Command {
    let mut cmd = duello(dir);
    cmd.args(["scan", "-1"])
        .arg(example(mol1))
        .arg("-2")
        .arg(mol2)
        .arg("--top")
        .arg(example("cppm/topology.yaml"))
        .args(["--rmin", "38", "--rmax", "44"])
        .args(COARSE);
    cmd
}

fn b2(dir: &Path) -> f64 {
    let json = std::fs::read_to_string(dir.join("pmf.json")).unwrap();
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    v["B2"].as_f64().unwrap()
}

fn assert_rel_eq(actual: f64, expected: f64) {
    assert!(
        rel_close(actual, expected, REL_TOL),
        "got {actual}, expected {expected}"
    );
}

#[test]
fn scan_hetero_dimer_b2() {
    let dir = workdir("char_hetero");
    run(&mut cppm_scan(
        &dir,
        "cppm/cppm-p00.xyz",
        &example("cppm/cppm-p18.xyz"),
    ));
    assert_rel_eq(b2(&dir), 150934.92394093273);
}

#[test]
fn scan_homo_dimer_b2() {
    let dir = workdir("char_homo");
    run(&mut cppm_scan(
        &dir,
        "cppm/cppm-p18.xyz",
        &example("cppm/cppm-p18.xyz"),
    ));
    // HalfTurn grid (format 12); the legacy grid gave -263662.87 here: a
    // coarse-quadrature shift that closes to 0.7% at --max-ndiv 4.
    assert_rel_eq(b2(&dir), -361175.83116591466);
}

/// The same molecule under two paths takes the hetero-dimer branch (separate loads,
/// merged atom kinds, remapped ids; gh #39) yet must reproduce the homodimer exactly.
/// The homodimer table is now HalfTurn and the hetero one Legacy, so the hetero
/// branch is pinned to the legacy homodimer's golden B₂ instead.
#[test]
fn hetero_branch_matches_legacy_homo_dimer() {
    let hetero = workdir("char_branch_hetero");
    std::fs::copy(example("cppm/cppm-p18.xyz"), hetero.join("copy.xyz")).unwrap();
    run(&mut cppm_scan(
        &hetero,
        "cppm/cppm-p18.xyz",
        Path::new("copy.xyz"),
    ));
    assert_rel_eq(b2(&hetero), -263662.8657410068);
}

#[test]
fn atom_scan_b2() {
    let dir = workdir("char_atom");
    run(duello(&dir)
        .args(["atom-scan", "--atom", "PP", "-1"])
        .arg(example("cppm/cppm-p18.xyz"))
        .arg("--top")
        .arg(example("cppm/topology.yaml"))
        .args(["--rmin", "24", "--rmax", "30"])
        .args(&COARSE[..6])); // atom-scan has no --backend
    assert_rel_eq(b2(&dir), 4971.164926788828);
}

/// CIF input runs through cgkitten. Titration is stochastic, so only check that the
/// generated topology loads and the scan completes.
#[test]
fn cif_input_coarse_grains_and_scans() {
    let dir = workdir("char_cif");
    let cif = example("calvados3/2CDS.cif");
    run(duello(&dir)
        .args(["scan", "-1"])
        .arg(&cif)
        .arg("-2")
        .arg(&cif)
        .args(["--rmin", "40", "--rmax", "44"])
        .args(COARSE));
    assert!(b2(&dir).is_finite());
    let top = std::fs::read_to_string(dir.join("2CDS_topology.yaml")).unwrap();
    assert!(top.contains("- !Nonbonded"), "{top}");
}

/// `--check` loads everything but stops before scanning.
#[test]
fn check_validates_without_scanning() {
    let dir = workdir("char_check");
    run(cppm_scan(&dir, "cppm/cppm-p00.xyz", &example("cppm/cppm-p18.xyz")).arg("--check"));
    assert!(!dir.join("pmf.dat").exists());
}

/// The contact pass runs after the scan, yet `--check` must catch its
/// selection, before any coarse-grained output is kept.
#[test]
fn check_rejects_an_empty_contact_selection() {
    let dir = workdir("char_check_contact");
    let cif = example("calvados3/2CDS.cif");
    let out = duello(&dir)
        .args(["scan", "--check", "-1"])
        .arg(&cif)
        .arg("-2")
        .arg(&cif)
        .args(["--rmin", "40", "--rmax", "44", "--dr", "2"])
        .args(["--contact", "--contact-selection", "atomtype XYZ"])
        .args(["--savescan", "s.duello.zip"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("picks no bead"));
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0, "files written");
}

/// `--check` of a λ-weighted contact scan: `--contact-weight` needs
/// `--contact`.
fn lambda_check(dir: &Path, with_contact: bool) -> std::process::Output {
    let xyz = example("calvados3/2CDS.xyz");
    let mut cmd = duello(dir);
    cmd.args(["scan", "--check", "-1"])
        .arg(&xyz)
        .arg("-2")
        .arg(&xyz)
        .arg("--top")
        .arg(example("calvados3/topology.yaml"))
        .args(["--rmin", "40", "--rmax", "44", "--dr", "2"])
        .args(["--contact-weight", "lambda", "--savescan", "s.duello.zip"]);
    if with_contact {
        cmd.args(["--contact", "--contact-selection", "all"]);
    }
    cmd.output().unwrap()
}

#[test]
fn check_contact_weight_needs_contact() {
    let dir = workdir("char_check_weight");
    let refused = lambda_check(&dir, false);
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("--contact"));
    let accepted = lambda_check(&dir, true);
    assert!(
        accepted.status.success(),
        "{}",
        String::from_utf8_lossy(&accepted.stderr)
    );
}

/// An unknown test atom must fail `--check`, not just the real run.
#[test]
fn atom_scan_check_rejects_unknown_atom() {
    let dir = workdir("char_check_atom");
    let out = duello(&dir)
        .args(["atom-scan", "--check", "--atom", "XYZ", "-1"])
        .arg(example("cppm/cppm-p18.xyz"))
        .arg("--top")
        .arg(example("cppm/topology.yaml"))
        .args(["--rmin", "24", "--rmax", "30", "--dr", "2"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("Unknown atom type: XYZ"));
}

/// Bad pKa names must fail before any coarse-graining work.
#[test]
fn unknown_pka_name_is_rejected() {
    let dir = workdir("char_pka");
    let cif = example("calvados3/2CDS.cif");
    let out = duello(&dir)
        .args(["scan", "--check", "--pka", "XYZ=4", "-1"])
        .arg(&cif)
        .arg("-2")
        .arg(&cif)
        .args(["--rmin", "40", "--rmax", "44", "--dr", "2"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("unknown titratable group"));
}

/// Same-named inputs from different directories would overwrite each other's XYZ.
#[test]
fn colliding_input_stems_are_rejected() {
    let dir = workdir("char_stems");
    for sub in ["a", "b"] {
        std::fs::create_dir_all(dir.join(sub)).unwrap();
        std::fs::copy(example("calvados3/2CDS.cif"), dir.join(sub).join("x.cif")).unwrap();
    }
    let out = duello(&dir)
        .args([
            "scan", "-1", "a/x.cif", "-2", "b/x.cif", "--rmin", "40", "--rmax", "44",
        ])
        .args(COARSE)
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("share the file name"));
    assert!(!dir.join("pmf.dat").exists());
}

/// The topology sets every pair's range, so the CLI has no cutoff to give.
#[test]
fn spline_cutoff_options_are_gone() {
    let dir = workdir("no_cutoff");
    for flag in [
        ["--cutoff", "30"],
        ["--sr-cutoff", "30"],
        ["--grid", "shift=false"],
    ] {
        let out = cppm_scan(&dir, "cppm/cppm-p00.xyz", &example("cppm/cppm-p00.xyz"))
            .args(flag)
            .output()
            .unwrap();
        assert!(!out.status.success(), "{flag:?} was accepted");
    }
}
