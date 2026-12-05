//! `duello modes` on a saved scan: the table, CG poses and all-atom models.

mod common;

use common::{duello, example, run, workdir};
use duello::bundle::Bundle;
use duello::modes::diffusion::DimerDiffusion;
use duello::modes::export::{atom_pair, ModeExport};
use duello::modes::ModeSpec;
use std::path::Path;

/// A coarse 2CDS homodimer scan, saved as a session.
fn scan(dir: &Path) {
    let cif = example("calvados3/2CDS.cif");
    run(duello(dir)
        .args(["scan", "-1"])
        .arg(&cif)
        .arg("-2")
        .arg(&cif)
        .args([
            "--rmin",
            "28",
            "--rmax",
            "32",
            "--dr",
            "2",
            "--max-ndiv",
            "0",
        ])
        .args(["--ionic-strength", "0.05", "--backend", "simd"])
        .args(["--savescan", "scan.duello.zip"]));
}

/// What the library writes for `n` modes of the homodimer `structure`.
fn library_csv(session: &Path, structure: &Path, n: usize) -> String {
    let bundle = Bundle::from_zip(&std::fs::read(session).unwrap()).unwrap();
    let scan = bundle.scan.as_ref().unwrap();
    let bytes = std::fs::read(structure).unwrap();
    let atoms = atom_pair([(&bytes, &[]), (&bytes, &[])], scan).unwrap();
    let spec = ModeSpec {
        max_modes: n,
        ..ModeSpec::default()
    };
    let export = ModeExport::new(scan, spec, Some(atoms.clone()));
    let diffusion = DimerDiffusion::new(scan, &export.modes, atoms)
        .unwrap()
        .run();
    export.with_diffusion(&diffusion).csv()
}

fn rows(csv: &Path) -> usize {
    std::fs::read_to_string(csv).unwrap().lines().count() - 1
}

#[test]
fn modes_are_written_as_cg_and_with_input_structures_all_atom() {
    let dir = workdir("modes_cli");
    scan(&dir);
    let cif = example("calvados3/2CDS.cif");

    let stdout = run(duello(&dir)
        .args(["modes", "scan.duello.zip", "-1"])
        .arg(&cif)
        .arg("-2")
        .arg(&cif)
        .args(["-n", "3", "-o", "allatom"]));
    let csv = std::fs::read_to_string(dir.join("allatom/modes.csv")).unwrap();
    assert_eq!(csv, library_csv(&dir.join("scan.duello.zip"), &cif, 3));
    assert!(stdout.contains("D_t"), "{stdout}");
    assert!(stdout.contains("Monomer D_t⁰"), "{stdout}");
    let n = rows(&dir.join("allatom/modes.csv"));
    assert!((1..=3).contains(&n), "{n} modes");
    assert!(dir.join("allatom/mode01_cg.xyz").exists());
    let pdb = std::fs::read_to_string(dir.join("allatom/modes_allatom.pdb")).unwrap();
    assert_eq!(pdb.lines().filter(|l| l.starts_with("MODEL")).count(), n);

    // Without structures (a CLI session keeps none), only the CG files.
    let stdout = run(duello(&dir).args(["modes", "scan.duello.zip", "-o", "cg"]));
    assert!(
        stdout.contains("dimer diffusion needs the scanned structures"),
        "{stdout}"
    );
    let csv = std::fs::read_to_string(dir.join("cg/modes.csv")).unwrap();
    assert!(!csv.lines().next().unwrap().contains("D_t"));
    assert!(rows(&dir.join("cg/modes.csv")) >= n); // default -n 10
    assert!(dir.join("cg/mode01_cg.xyz").exists());
    assert!(!dir.join("cg/modes_allatom.pdb").exists());

    // A smaller rerun into the same directory leaves no files of the first.
    run(duello(&dir).args(["modes", "scan.duello.zip", "-n", "1", "-o", "allatom"]));
    assert!(!dir.join("allatom/mode02_cg.xyz").exists());
    assert!(!dir.join("allatom/modes_allatom.pdb").exists());
}
