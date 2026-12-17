//! `duello export` on saved scans: the contact term baked into a table,
//! a session and a PMF, never twice.

mod common;

use common::{bundle, duello, fails, fixture, load, logs, run, session_with, workdir, CONTACT};
use duello::contact::CosoluteContact;
use duello::Table6DAdaptive;
use std::path::Path;
use std::process::Command;

fn cosolute() -> CosoluteContact {
    CosoluteContact::new(0.05, 1.0).unwrap()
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

// Without flags, export bakes in the session's saved term, as the session
// showed it, and says so.
#[test]
fn export_without_flags_applies_the_session_term() {
    let dir = workdir("export_session_term");
    let session = session_with(&dir, &fixture("contact"), |b| {
        b.session.contact = cosolute()
    });
    let log = logs(export(&dir, &session).args(["--table", "saved.bin.gz"]));
    assert!(log.contains("saved in the session"), "{log}");
    run(export(&dir, &fixture("contact"))
        .args(CONTACT)
        .args(["--table", "flags.bin.gz"]));
    let saved = Table6DAdaptive::<f32>::load(dir.join("saved.bin.gz")).unwrap();
    let flags = Table6DAdaptive::<f32>::load(dir.join("flags.bin.gz")).unwrap();
    assert!(
        bytes(&saved) == bytes(&flags),
        "the saved term was not applied"
    );
}

// Flags replace a saved term rather than add to it, and the log says so.
#[test]
fn flags_replace_the_session_term() {
    let dir = workdir("export_flags_replace");
    let session = session_with(&dir, &fixture("contact"), |b| {
        b.session.contact = cosolute()
    });
    let other = ["--contact-epsilon", "0.1", "--contact-molarity", "0.5"];
    let log = logs(
        export(&dir, &session)
            .args(other)
            .args(["--table", "s.bin.gz"]),
    );
    assert!(
        log.contains("replaces the term saved in the session"),
        "{log}"
    );
    assert!(
        log.contains("ε = 0.05"),
        "the replaced term is not named: {log}"
    );
    run(export(&dir, &fixture("contact"))
        .args(other)
        .args(["--table", "f.bin.gz"]));
    let replaced = Table6DAdaptive::<f32>::load(dir.join("s.bin.gz")).unwrap();
    let flags = Table6DAdaptive::<f32>::load(dir.join("f.bin.gz")).unwrap();
    assert!(
        bytes(&replaced) == bytes(&flags),
        "the saved term leaked in"
    );
}

// Flags that switch a saved term off leave the exported session nothing
// to add later, as the table written alongside has none.
#[test]
fn switching_the_saved_term_off_is_kept_in_the_exported_session() {
    let dir = workdir("export_switch_off");
    let session = session_with(&dir, &fixture("contact"), |b| {
        b.session.contact = cosolute()
    });
    let off = ["--contact-epsilon", "0", "--contact-molarity", "1"];
    run(export(&dir, &session)
        .args(off)
        .args(["-o", "out.duello.zip"]));
    assert!(!bundle(&dir.join("out.duello.zip"))
        .session
        .contact
        .is_active());
}

// A saved term the scan cannot take is skipped, not an error: the user
// asked for none.
#[test]
fn a_saved_term_without_contact_areas_is_skipped() {
    let dir = workdir("export_saved_no_areas");
    let session = session_with(&dir, &fixture("homo"), |b| b.session.contact = cosolute());
    let log = logs(export(&dir, &session).args(["--table", "t.bin.gz"]));
    assert!(log.contains("no contact areas"), "{log}");
    let table = Table6DAdaptive::<f32>::load(dir.join("t.bin.gz")).unwrap();
    assert!(bytes(&table) == bytes(&load(&fixture("homo")).table));
}

// Invariant I2 for a saved term: a hand-edited session cannot add it twice.
#[test]
fn a_saved_term_on_an_exported_scan_is_not_added_again() {
    let dir = workdir("export_saved_applied");
    run(export(&dir, &fixture("contact")).args(CONTACT).args([
        "-o",
        "merged.duello.zip",
        "--table",
        "merged.bin.gz",
    ]));
    let edited = dir.join("edited.duello.zip");
    std::fs::write(
        &edited,
        with_active_saved_term(&dir.join("merged.duello.zip")),
    )
    .unwrap();
    let log = logs(export(&dir, &edited).args(["--table", "again.bin.gz"]));
    assert!(log.contains("already includes"), "{log}");
    let again = Table6DAdaptive::<f32>::load(dir.join("again.bin.gz")).unwrap();
    let merged = Table6DAdaptive::<f32>::load(dir.join("merged.bin.gz")).unwrap();
    assert!(bytes(&again) == bytes(&merged), "the term was added twice");
}

/// The session's zip with its saved cosolute switched on in session.json,
/// which the bundle writer never does for an exported scan.
fn with_active_saved_term(path: &Path) -> Vec<u8> {
    use std::io::{Read, Write};
    let mut source = zip::ZipArchive::new(std::fs::File::open(path).unwrap()).unwrap();
    let mut out = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    for i in 0..source.len() {
        let mut file = source.by_index(i).unwrap();
        let name = file.name().unwrap().to_string();
        let mut text = Vec::new();
        file.read_to_end(&mut text).unwrap();
        if name == "session.json" {
            text = switched_on(&text);
        }
        out.start_file(name, zip::write::SimpleFileOptions::default())
            .unwrap();
        out.write_all(&text).unwrap();
    }
    out.finish().unwrap().into_inner()
}

/// session.json with its saved cosolute's ε set to 0.05.
fn switched_on(json: &[u8]) -> Vec<u8> {
    let mut session: serde_json::Value = serde_json::from_slice(json).unwrap();
    let contact = session["contact"].as_object_mut().unwrap();
    let epsilon = contact
        .keys()
        .find(|k| k.starts_with("epsilon"))
        .unwrap()
        .clone();
    contact[&epsilon] = 0.05.into();
    serde_json::to_vec(&session).unwrap()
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
    csv_rows(dir, output)
}

/// An nbody report's data rows, without its `#` header.
fn csv_rows(dir: &Path, output: &str) -> String {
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

// nbody resolves the term as export does: the session's, logged once,
// unless flags give another.
#[test]
fn nbody_applies_the_session_term() {
    let dir = workdir("nbody_session_term");
    let session = session_with(&dir, &fixture("contact"), |b| {
        b.session.contact = cosolute()
    });
    let log = logs(&mut nbody(&dir, &session, &[], "saved"));
    assert!(log.contains("saved in the session"), "{log}");
    assert_eq!(
        log.matches("Contacts can occur").count(),
        1,
        "logged twice: {log}"
    );
    let flags = nbody_rows(&dir, &fixture("contact"), &CONTACT, "flags");
    assert_eq!(csv_rows(&dir, "saved"), flags);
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
    let mut bundle = bundle(&fixture("contact"));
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
    let merged = common::bundle(&dir.join("merged.duello.zip"));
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
