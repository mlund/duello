//! `duello export` on saved scans: the contact term baked into a table,
//! a session and a PMF, never twice.

mod common;

use common::{duello, fails, run, workdir};
use duello::archive::ScanArchive;
use duello::bundle::Bundle;
use duello::contact::CosoluteContact;
use duello::Table6DAdaptive;
use std::path::{Path, PathBuf};
use std::process::Command;

const CONTACT: [&str; 4] = ["--contact-epsilon", "0.05", "--contact-molarity", "1"];

fn cosolute() -> CosoluteContact {
    CosoluteContact::new(0.05, 1.0).unwrap()
}

/// A cppm homodimer scan with contact areas, or without them.
fn fixture(case: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/scan")
        .join(case)
        .join("scan.duello.zip")
}

fn load(path: &Path) -> ScanArchive {
    Bundle::from_zip(&std::fs::read(path).unwrap())
        .unwrap()
        .scan
        .unwrap()
}

fn bytes(table: &Table6DAdaptive<f32>) -> Vec<u8> {
    table.to_bytes().unwrap()
}

fn export(dir: &Path, scan: &Path) -> Command {
    let mut cmd = duello(dir);
    cmd.arg("export").arg(scan);
    cmd
}

// Issue tests 1 and 2 at the CLI: each output equals the runtime merge.
#[test]
fn export_writes_the_merged_table_session_and_pmf() {
    let dir = workdir("export_merged");
    let original = load(&fixture("contact"));
    run(export(&dir, &fixture("contact")).args(CONTACT).args([
        "-o",
        "merged.duello.zip",
        "--table",
        "merged.bin.gz",
        "--pmf",
        "pmf.csv",
    ]));
    let merged_table = original.table_with(cosolute()).unwrap();
    let table = Table6DAdaptive::<f32>::load(dir.join("merged.bin.gz")).unwrap();
    assert!(bytes(&table) == bytes(&merged_table), "--table differs");
    let merged = load(&dir.join("merged.duello.zip"));
    assert_eq!(merged.contact.applied(), Some(cosolute()));
    assert!(bytes(&merged.table) == bytes(&merged_table), "-o differs");
    let (points, virial) = original.thermodynamics(cosolute()).unwrap();
    assert_eq!(merged.virial.b2(), virial.b2());
    let pmf = std::fs::read_to_string(dir.join("pmf.csv")).unwrap();
    assert_eq!(pmf, duello::report::pmf_csv(&points));
}

// Without a term the table is the stored one, e.g. for Faunus.
#[test]
fn export_without_contact_writes_the_stored_table() {
    let dir = workdir("export_plain");
    run(export(&dir, &fixture("contact")).args(["--table", "table.bin.gz"]));
    let table = Table6DAdaptive::<f32>::load(dir.join("table.bin.gz")).unwrap();
    assert!(bytes(&table) == bytes(&load(&fixture("contact")).table));
}

// Invariant I2 (issue test 3): an exported scan takes no second term.
#[test]
fn exporting_an_exported_scan_again_fails() {
    let dir = workdir("export_twice");
    run(export(&dir, &fixture("contact"))
        .args(CONTACT)
        .args(["-o", "merged.duello.zip"]));
    let error = fails(
        export(&dir, &dir.join("merged.duello.zip"))
            .args(CONTACT)
            .args(["--table", "x.bin.gz"]),
    );
    assert!(error.contains("already applied"), "{error}");
    assert!(!dir.join("x.bin.gz").exists());
}

// Issue test 4: a scan without contact areas has no term to add.
#[test]
fn contact_needs_a_scan_with_areas() {
    let dir = workdir("export_no_areas");
    let error = fails(
        export(&dir, &fixture("homo"))
            .args(CONTACT)
            .args(["--table", "x.bin.gz"]),
    );
    assert!(error.contains("--contact"), "{error}");
}

// Invariant I9: the input is never overwritten, however its path is spelled.
#[test]
fn export_refuses_to_overwrite_input() {
    let dir = workdir("export_overwrite");
    std::fs::copy(fixture("contact"), dir.join("scan.duello.zip")).unwrap();
    let before = std::fs::read(dir.join("scan.duello.zip")).unwrap();
    for spelling in ["scan.duello.zip", "./scan.duello.zip"] {
        let error = fails(
            export(&dir, Path::new("scan.duello.zip"))
                .args(CONTACT)
                .args(["-o", spelling]),
        );
        assert!(error.contains("overwrite"), "{error}");
    }
    let error =
        fails(export(&dir, Path::new("scan.duello.zip")).args(["--table", "scan.duello.zip"]));
    assert!(error.contains("overwrite"), "{error}");
    assert!(std::fs::read(dir.join("scan.duello.zip")).unwrap() == before);
}

#[test]
fn export_needs_an_output() {
    let dir = workdir("export_no_output");
    let error = fails(export(&dir, &fixture("contact")).args(CONTACT));
    assert!(error.contains("required"), "{error}");
}

/// A short fixed-seed nbody run on `scan`, centres only as cppm beads have
/// no form factors.
fn nbody(dir: &Path, scan: &Path, extra: &[&str], output: &str) -> Command {
    let mut cmd = duello(dir);
    cmd.args(["nbody", "--scan"])
        .arg(scan)
        .args(["--bodies", "10", "--protein-molarity", "0.001"])
        .args(["--sweeps", "20", "--frame-interval", "10", "--seed", "7"])
        .args(["--fixed-steps", "--translation", "2", "--rotation", "0.1"])
        .arg("--centres-only")
        .args(extra)
        .args(["-o", output]);
    cmd
}

/// The CSV data rows of an `nbody` run.
fn nbody_rows(dir: &Path, scan: &Path, extra: &[&str], output: &str) -> String {
    run(&mut nbody(dir, scan, extra, output));
    let csv = std::fs::read_to_string(dir.join(format!("{output}.csv"))).unwrap();
    csv.lines()
        .filter(|l| !l.starts_with('#'))
        .collect::<Vec<_>>()
        .join("\n")
}

// Issue test 2 and invariant I2 end to end: nbody on an exported scan runs as
// on the original with the term given, and refuses the term again.
#[test]
fn nbody_on_exported_scan_matches_runtime_merge() {
    let dir = workdir("export_nbody");
    run(export(&dir, &fixture("contact"))
        .args(CONTACT)
        .args(["-o", "merged.duello.zip"]));
    let runtime = nbody_rows(&dir, &fixture("contact"), &CONTACT, "runtime");
    let exported = nbody_rows(&dir, Path::new("merged.duello.zip"), &[], "exported");
    assert_eq!(exported, runtime);
    let without = nbody_rows(&dir, &fixture("contact"), &[], "without");
    assert_ne!(runtime, without, "the term must change the run");
    let merged = Path::new("merged.duello.zip");
    let error = fails(&mut nbody(&dir, merged, &CONTACT, "twice"));
    assert!(error.contains("already applied"), "{error}");
}

// Invariant I9 through a hard link, which path canonicalisation misses.
#[test]
fn export_refuses_a_hard_link_to_its_input() {
    let dir = workdir("export_hardlink");
    std::fs::copy(fixture("contact"), dir.join("scan.duello.zip")).unwrap();
    std::fs::hard_link(dir.join("scan.duello.zip"), dir.join("alias.duello.zip")).unwrap();
    let before = std::fs::read(dir.join("scan.duello.zip")).unwrap();
    let error = fails(
        export(&dir, Path::new("scan.duello.zip"))
            .args(CONTACT)
            .args(["-o", "alias.duello.zip"]),
    );
    assert!(error.contains("overwrite"), "{error}");
    assert!(
        std::fs::read(dir.join("scan.duello.zip")).unwrap() == before,
        "input overwritten through a hard link"
    );
}

// A session's inputs survive, so `modes` still finds the structures.
#[test]
fn export_keeps_the_session_inputs() {
    use duello::archive::StructureFile;
    let dir = workdir("export_session");
    let mut bundle = Bundle::from_zip(&std::fs::read(fixture("contact")).unwrap()).unwrap();
    bundle.session.structures = vec![StructureFile {
        name: "a.pdb".into(),
        contents: b"END\n".to_vec(),
        chains: vec!["A".into()],
    }];
    bundle.session.scanned = Some([0, 0]);
    std::fs::write(
        dir.join("web.duello.zip"),
        bundle.to_zip(&Default::default()).unwrap(),
    )
    .unwrap();
    run(export(&dir, Path::new("web.duello.zip"))
        .args(CONTACT)
        .args(["-o", "merged.duello.zip"]));
    let merged = Bundle::from_zip(&std::fs::read(dir.join("merged.duello.zip")).unwrap()).unwrap();
    assert_eq!(merged.session.structures, bundle.session.structures);
    assert_eq!(merged.session.scanned, Some([0, 0]));
}

// Two outputs at one path would leave only the last, so nothing is written.
#[test]
fn export_refuses_two_outputs_at_one_path() {
    let dir = workdir("export_alias");
    let error = fails(export(&dir, &fixture("contact")).args(CONTACT).args([
        "-o",
        "out.duello.zip",
        "--pmf",
        "./out.duello.zip",
    ]));
    assert!(error.contains("same path"), "{error}");
    assert!(!dir.join("out.duello.zip").exists());
}
