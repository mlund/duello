//! `duello diffusion` on saved scans: the same result as on the scan's
//! exported table, with the scan's temperature and contact term.

mod common;

use common::{duello, fails, fixture, load, logs, run, session_with, workdir, CONTACT};
use std::path::{Path, PathBuf};

/// Diffusion CSV of `table`, run with `flags`.
fn diffusion(dir: &Path, table: &Path, flags: &[&str], csv: &str) -> String {
    run(duello(dir)
        .arg("diffusion")
        .arg(table)
        .args(flags)
        .args(["-o", csv]));
    std::fs::read_to_string(dir.join(csv)).unwrap()
}

fn diffusion_fails(dir: &Path, table: &Path, flags: &[&str]) -> String {
    fails(duello(dir).arg("diffusion").arg(table).args(flags))
}

/// `duello export --table` of the contact fixture, with `flags`.
fn exported_table(dir: &Path, flags: &[&str]) -> PathBuf {
    let table = dir.join("exported.bin.gz");
    run(duello(dir)
        .arg("export")
        .arg(fixture("contact"))
        .args(flags)
        .arg("--table")
        .arg(&table));
    table
}

/// The fixture scan's T, as `-T` takes it.
fn scan_temperature() -> String {
    load(&fixture("contact")).settings.temperature.to_string()
}

/// Diffusion CSV of the exported table at the scan's T: the reference.
fn exported_diffusion(dir: &Path, flags: &[&str]) -> String {
    let table = exported_table(dir, flags);
    diffusion(dir, &table, &["-T", &scan_temperature()], "table.csv")
}

// Seam S5: an archive diffuses as its exported table at the scan's T.
#[test]
fn diffusion_reads_archive() {
    let dir = workdir("diffusion_archive");
    let got = diffusion(&dir, &fixture("contact"), &[], "archive.csv");
    assert_eq!(got, exported_diffusion(&dir, &[]));
}

// The term enters as `export` bakes it in.
#[test]
fn diffusion_applies_contact() {
    let dir = workdir("diffusion_contact");
    let got = diffusion(&dir, &fixture("contact"), &CONTACT, "archive.csv");
    assert_eq!(got, exported_diffusion(&dir, &CONTACT));
    let plain = diffusion(&dir, &fixture("contact"), &[], "plain.csv");
    assert_ne!(got, plain, "the term should change the result");
}

// Invariant I6: a scan diffuses at its own T; the same T may be restated.
#[test]
fn diffusion_rejects_foreign_temperature() {
    let dir = workdir("diffusion_foreign_t");
    let scan = fixture("contact");
    let err = diffusion_fails(&dir, &scan, &["-T", "350"]);
    assert!(err.contains("temperature"), "{err}");
    let restated = diffusion(&dir, &scan, &["-T", &scan_temperature()], "restated.csv");
    assert_eq!(restated, diffusion(&dir, &scan, &[], "plain.csv"));
}

// A plain table has no contact areas to weigh.
#[test]
fn contact_flags_need_an_archive() {
    let dir = workdir("diffusion_plain_contact");
    let table = exported_table(&dir, &[]);
    let err = diffusion_fails(&dir, &table, &CONTACT);
    assert!(err.contains("contact"), "{err}");
}

// Invariant I6 away from the 298.15 K default: a 310 K scan diffuses at
// 310 K, and only there.
#[test]
fn diffusion_uses_the_scan_temperature() {
    let dir = workdir("diffusion_scan_t");
    let session = session_with(&dir, &fixture("contact"), |b| {
        b.scan.as_mut().unwrap().settings.temperature = 310.0
    });
    let table = exported_table(&dir, &[]);
    let got = diffusion(&dir, &session, &[], "session.csv");
    assert_eq!(got, diffusion(&dir, &table, &["-T", "310"], "at310.csv"));
    assert_ne!(got, diffusion(&dir, &table, &[], "at298.csv"));
    let err = diffusion_fails(&dir, &session, &["-T", "298.15"]);
    assert!(err.contains("temperature"), "{err}");
}

// A session's saved term applies unless flags give another.
#[test]
fn diffusion_defaults_to_the_session_term() {
    let dir = workdir("diffusion_session_term");
    let term = duello::contact::CosoluteContact::new(0.05, 1.0).unwrap();
    let session = session_with(&dir, &fixture("contact"), |b| b.session.contact = term);
    let log = logs(
        duello(&dir)
            .arg("diffusion")
            .arg(&session)
            .args(["-o", "session.csv"]),
    );
    assert!(log.contains("saved in the session"), "{log}");
    let got = std::fs::read_to_string(dir.join("session.csv")).unwrap();
    assert_eq!(
        got,
        diffusion(&dir, &fixture("contact"), &CONTACT, "flags.csv")
    );
}

// Neither CSV may replace the input it is computed from.
#[test]
fn diffusion_refuses_to_overwrite_its_input() {
    let dir = workdir("diffusion_alias");
    let scan = dir.join("scan.duello.zip");
    std::fs::copy(fixture("contact"), &scan).unwrap();
    let original = std::fs::read(&scan).unwrap();
    let cell = ["--cmin", "0.001", "--cmax", "0.01", "--cn", "2"];
    for flags in [
        &["-o", "scan.duello.zip"][..],
        &[&cell[..], &["--cell-output", "./scan.duello.zip"]].concat(),
    ] {
        let err = fails(
            duello(&dir)
                .arg("diffusion")
                .arg("scan.duello.zip")
                .args(flags),
        );
        assert!(err.contains("overwrite"), "{err}");
        assert!(std::fs::read(&scan).unwrap() == original, "input replaced");
    }
}

// The cell-model CSV would silently replace the R-scan CSV.
#[test]
fn diffusion_refuses_one_path_for_both_csvs() {
    let dir = workdir("diffusion_same_csv");
    let flags = [
        "--cmin",
        "0.001",
        "--cmax",
        "0.01",
        "--cn",
        "2",
        "-o",
        "d.csv",
        "--cell-output",
        "./d.csv",
    ];
    let err = diffusion_fails(&dir, &fixture("contact"), &flags);
    assert!(err.contains("share the same path"), "{err}");
}

// An empty concentration scan is refused, not underflowed.
#[test]
fn diffusion_refuses_zero_concentration_points() {
    let dir = workdir("diffusion_cn0");
    let flags = ["--cmin", "0.001", "--cmax", "0.01", "--cn", "0"];
    let err = diffusion_fails(&dir, &fixture("contact"), &flags);
    assert!(err.contains("--cn"), "{err}");
}
