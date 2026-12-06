//! Pins every file `duello scan` writes, so moving the CLI onto another code
//! path can be checked for unchanged output.
//!
//! Fixtures are `--backend reference` runs (SIMD sums in thread order, so it
//! isn't repeatable). Numbers compare with a tolerance: the table's tail fit
//! differs in the last bits between platforms. The XTC itself is not stored;
//! its topology and per-frame energy rows are. Regenerate after an intended
//! change with `DUELLO_BLESS=1 cargo test --release --test scan_outputs`.

mod common;

use common::{duello, example, gunzip, rel_close, run, workdir};
use duello::Table6DAdaptive;
use std::io::Read;
use std::path::{Path, PathBuf};

const REL_TOL: f64 = 1e-12;

/// Contact areas come from f32 surface geometry, whose last bit varies with
/// the platform's libm and FMA use.
const CONTACT_REL_TOL: f64 = 1e-5;

/// Entries carrying the write time.
const TIMESTAMPED: [&str; 2] = ["manifest.json", "ro-crate-metadata.json"];

fn fixture(case: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/scan")
        .join(case)
}

/// Coarse reference scan of two cppm molecules, every output requested.
fn scan(dir: &Path, mol1: &str, mol2: &str, extra: &[&str]) {
    run(duello(dir)
        .args(["scan", "-1"])
        .arg(example(mol1))
        .arg("-2")
        .arg(example(mol2))
        .arg("--top")
        .arg(example("cppm/topology.yaml"))
        .args([
            "--rmin",
            "38",
            "--rmax",
            "44",
            "--dr",
            "2",
            "--max-ndiv",
            "0",
        ])
        .args(["--molarity", "0.05", "--backend", "reference"])
        .args(["--savescan", "scan.duello.zip"])
        .args(extra));
}

const TABLE_AND_TRAJECTORY: [&str; 4] = ["--savetable", "table.bin", "--xtcfile", "traj.xtc"];

#[test]
fn homo_dimer_outputs_are_unchanged() {
    let dir = workdir("outputs_homo");
    scan(
        &dir,
        "cppm/cppm-p18.xyz",
        "cppm/cppm-p18.xyz",
        &TABLE_AND_TRAJECTORY,
    );
    check(&dir, "homo");
}

#[test]
fn hetero_dimer_outputs_are_unchanged() {
    let dir = workdir("outputs_hetero");
    scan(
        &dir,
        "cppm/cppm-p00.xyz",
        "cppm/cppm-p18.xyz",
        &TABLE_AND_TRAJECTORY,
    );
    check(&dir, "hetero");
}

#[test]
fn contact_outputs_are_unchanged() {
    let dir = workdir("outputs_contact");
    let contact = [
        "--contact",
        "--contact-selection",
        "all",
        "--contact-ndiv",
        "0",
    ];
    scan(&dir, "cppm/cppm-p18.xyz", "cppm/cppm-p18.xyz", &contact);
    check(&dir, "contact");
}

/// Each fixture file against its fresh counterpart, or the reverse when blessing.
fn check(dir: &Path, case: &str) {
    let expected = fixture(case);
    if std::env::var_os("DUELLO_BLESS").is_some() {
        return bless(dir, &expected);
    }
    for entry in std::fs::read_dir(&expected).unwrap() {
        let name = entry.unwrap().file_name().into_string().unwrap();
        compare_file(&name, &dir.join(&name), &expected.join(&name));
    }
}

fn bless(dir: &Path, expected: &Path) {
    for entry in std::fs::read_dir(expected).unwrap() {
        let name = entry.unwrap().file_name();
        std::fs::copy(dir.join(&name), expected.join(&name)).unwrap();
    }
}

fn compare_file(name: &str, got: &Path, want: &Path) {
    if name == "table.bin" {
        let load = |p| Table6DAdaptive::<f32>::load(p).unwrap();
        return compare_tables(name, &load(got), &load(want));
    }
    let [got, want] = [got, want].map(|p| std::fs::read(p).unwrap());
    match name {
        "scan.duello.zip" => compare_zips(&got, &want),
        _ if name.ends_with(".gz") => compare_text(name, &gunzip(&got), &gunzip(&want)),
        _ => compare_text(name, &utf8(&got), &utf8(&want)),
    }
}

fn compare_zips(got: &[u8], want: &[u8]) {
    let [got, want] = [got, want].map(unzip);
    let names = |z: &Vec<(String, Vec<u8>)>| z.iter().map(|e| e.0.clone()).collect::<Vec<_>>();
    assert_eq!(names(&got), names(&want), "archive entries");
    for ((name, got), (_, want)) in got.iter().zip(&want) {
        if TIMESTAMPED.contains(&name.as_str()) {
            continue;
        }
        if name.ends_with(".bin.gz") {
            let decode = |b: &[u8]| Table6DAdaptive::<f32>::from_bytes(b).unwrap();
            compare_tables(name, &decode(got), &decode(want));
        } else {
            compare_text(name, &utf8(got), &utf8(want));
        }
    }
}

fn compare_tables(name: &str, got: &Table6DAdaptive<f32>, want: &Table6DAdaptive<f32>) {
    let json = |t| serde_json::to_string(t).unwrap();
    compare_text(name, &json(got), &json(want));
}

/// Token by token: numbers within tolerance, everything else exact.
fn compare_text(name: &str, got: &str, want: &str) {
    let tol = if name.contains("contact") {
        CONTACT_REL_TOL
    } else {
        REL_TOL
    };
    let tokens = |s: &'_ str| -> Vec<String> {
        s.split(|c: char| c.is_whitespace() || ",:;[]{}\"".contains(c))
            .filter(|t| !t.is_empty())
            .map(str::to_owned)
            .collect()
    };
    let (got, want) = (tokens(got), tokens(want));
    assert_eq!(got.len(), want.len(), "{name}: token count");
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        let same = match (g.parse::<f64>(), w.parse::<f64>()) {
            (Ok(g), Ok(w)) => rel_close(g, w, tol),
            _ => g == w,
        };
        assert!(same, "{name}: token {i} is {g}, expected {w}");
    }
}

fn unzip(bytes: &[u8]) -> Vec<(String, Vec<u8>)> {
    let mut zip = zip::ZipArchive::new(std::io::Cursor::new(bytes)).unwrap();
    (0..zip.len())
        .map(|i| {
            let mut file = zip.by_index(i).unwrap();
            let mut data = Vec::new();
            file.read_to_end(&mut data).unwrap();
            (file.name().unwrap().into_owned(), data)
        })
        .collect()
}

fn utf8(bytes: &[u8]) -> String {
    String::from_utf8(bytes.to_vec()).unwrap()
}
