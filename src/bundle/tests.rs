use super::*;
use crate::archive::{tests::archive, FreeSaltEstimate, ScanSettings, StructureFile};
use crate::nbody::{NBodyRun, RunSpec, Stage};
use crate::Vector3;
use icotable::lookup::Lookup6D;

/// Two loaded structures, both scanned, a free-salt estimate and the
/// many-body inputs.
fn session() -> Session {
    let file = |name: &str, contents: &[u8], chains: &[&str]| StructureFile {
        name: name.into(),
        contents: contents.to_vec(),
        chains: chains.iter().map(|c| c.to_string()).collect(),
    };
    let mut run = RunSpec::new(200, 0.002);
    run.record_trajectory = true;
    run.msa.debye_length = Some(12.0);
    let mut inputs = archive().settings;
    inputs.ph = 4.5;
    Session {
        inputs: Some(inputs),
        structures: vec![
            file("4lzt.pdb", b"ATOM 1", &["A", "B"]),
            file("1ubq.cif", b"data_", &[]),
        ],
        scanned: Some([1, 0]),
        estimate: Some(FreeSaltEstimate {
            reservoir: 0.02,
            protein_molarity: 0.002,
        }),
        run: Some(run),
        contact: crate::contact::CosoluteContact::new(0.01, 0.5).unwrap(),
    }
}

/// A short real run into production and its trajectory, so the record
/// holds what a saved run would.
fn run_record() -> (RunRecord, Vec<u8>) {
    use crate::nbody::run_tests::{archive, run_to, spec, UNIT};
    let mut run = NBodyRun::start_with_table(&archive(true, &["X"]), spec(), UNIT).unwrap();
    run_to(&mut run, |s| matches!(s, Stage::Production { .. }));
    run.step(10).unwrap();
    (run.results(), run.trajectory_bytes().unwrap().into_owned())
}

fn full() -> Bundle {
    let (run, trajectory) = run_record();
    Bundle {
        session: session(),
        scan: Some(steric_archive()),
        run: Some(run),
        trajectory: Some(trajectory),
        ..Default::default()
    }
}

/// A reference unlike σ's hard sphere, which loading could rebuild without storing it.
fn steric_archive() -> ScanArchive {
    let mut scan = archive();
    scan.virial = scan.virial.clone().with_reference(1234.5);
    scan
}

/// The symmetry factor survives a save, so K_a isn't doubled on reading back.
#[test]
fn a_homodimer_keeps_its_association_constant() {
    let mut scan = archive();
    scan.settings.homo_dimer = true;
    let b2_ref = scan.virial.b2() + 1000.0;
    scan.virial = scan.virial.clone().with_reference(b2_ref).homo_dimer(true);
    let bundle = Bundle {
        scan: Some(scan),
        ..Default::default()
    };
    let restored = round_trip(&bundle).scan.unwrap();
    let original = bundle.scan.unwrap().virial.association_const();
    assert!(original.is_some());
    assert_eq!(restored.virial.association_const(), original);
}

fn round_trip(bundle: &Bundle) -> Bundle {
    Bundle::from_zip(&bundle.to_zip(&Extracts::default()).unwrap()).unwrap()
}

fn assert_same_scan(restored: &ScanArchive, original: &ScanArchive) {
    assert_eq!(restored.settings, original.settings);
    assert_eq!(restored.backend, original.backend);
    assert_eq!(restored.bodies, original.bodies);
    assert_eq!(restored.topology_yaml, original.topology_yaml);
    assert_eq!(restored.virial.b2(), original.virial.b2());
    assert_eq!(restored.virial.sigma(), original.virial.sigma());
    assert_eq!(restored.virial.reference(), original.virial.reference());
    let point =
        |p: &crate::report::PmfPoint| (p.r, p.free_energy, p.mean_energy, p.energy_variance);
    let points = |a: &ScanArchive| a.points.iter().map(point).collect::<Vec<_>>();
    assert_eq!(points(restored), points(original));
    let (a, b) = (Vector3::new(0.6, 0.0, 0.8), Vector3::new(0.0, -1.0, 0.0));
    assert_eq!(
        restored.table.lookup(6.2, 0.4, &a, &b, None),
        original.table.lookup(6.2, 0.4, &a, &b, None)
    );
    let metadata = |a: &ScanArchive| format!("{:?}", a.table.metadata);
    assert_eq!(metadata(restored), metadata(original));
}

#[test]
fn a_session_with_a_scan_and_a_run_round_trips() {
    let original = full();
    let restored = round_trip(&original);

    assert_eq!(restored.session, original.session);
    assert_same_scan(
        restored.scan.as_ref().unwrap(),
        original.scan.as_ref().unwrap(),
    );
    let run = original.run.as_ref().unwrap();
    assert!(original.trajectory.as_ref().is_some_and(|t| t.len() > 100));
    assert_eq!(restored.trajectory, original.trajectory);
    assert!(
        run.curve.frames > 0,
        "the fixture should have production frames"
    );
    assert_eq!(restored.run.as_ref(), Some(run));
}

fn entry_names(zip: &[u8]) -> Vec<String> {
    let mut archive = zip::ZipArchive::new(std::io::Cursor::new(zip)).unwrap();
    (0..archive.len())
        .map(|i| archive.by_index_raw(i).unwrap().name().unwrap().to_string())
        .collect()
}

#[test]
fn a_session_alone_round_trips_without_scan_or_run_entries() {
    let original = Bundle {
        session: session(),
        ..Default::default()
    };
    let zip = original.to_zip(&Extracts::default()).unwrap();
    let restored = Bundle::from_zip(&zip).unwrap();

    assert_eq!(restored.session, session());
    assert!(restored.scan.is_none() && restored.run.is_none());
    let names = entry_names(&zip);
    assert!(
        names.contains(&"structures/4lzt.pdb".to_string()),
        "{names:?}"
    );
    let stray = names
        .iter()
        .find(|n| n.starts_with("twobody/") || n.starts_with("manybody/"));
    assert_eq!(stray, None);
}

/// `zip` with its manifest claiming format `version`.
fn with_version(zip: &[u8], version: u32) -> Vec<u8> {
    with_entry_edited(zip, "manifest.json", |_, bytes| {
        let mut json: serde_json::Value = serde_json::from_slice(bytes).unwrap();
        json["version"] = version.into();
        *bytes = serde_json::to_vec(&json).unwrap();
    })
}

/// Copies `zip`, letting `edit` rename or rewrite `path`.
fn with_entry_edited(zip: &[u8], path: &str, edit: impl Fn(&mut String, &mut Vec<u8>)) -> Vec<u8> {
    use std::io::{Read, Write};
    let mut source = zip::ZipArchive::new(std::io::Cursor::new(zip)).unwrap();
    let mut out = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    let mut found = false;
    for i in 0..source.len() {
        let mut file = source.by_index(i).unwrap();
        let mut name = file.name().unwrap().to_string();
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).unwrap();
        if name == path {
            found = true;
            edit(&mut name, &mut bytes);
        }
        out.start_file(name, zip::write::SimpleFileOptions::default())
            .unwrap();
        out.write_all(&bytes).unwrap();
    }
    assert!(found, "{path} is not in the zip");
    out.finish().unwrap().into_inner()
}

fn with_entry_replaced(zip: &[u8], path: &str, contents: &[u8]) -> Vec<u8> {
    with_entry_edited(zip, path, |_, bytes| *bytes = contents.to_vec())
}

fn with_entry_renamed(zip: &[u8], path: &str, new: &str) -> Vec<u8> {
    with_entry_edited(zip, path, |name, _| *name = new.to_string())
}

#[test]
fn an_edited_pmf_extract_does_not_change_the_loaded_scan() {
    let bundle = Bundle {
        scan: Some(archive()),
        ..Default::default()
    };
    let zip = bundle.to_zip(&Extracts::default()).unwrap();
    let edited = with_entry_replaced(&zip, "twobody/pmf.csv", b"R,F\n1,999\n");
    let scan = Bundle::from_zip(&edited).unwrap().scan.unwrap();

    let points: Vec<_> = scan.points.iter().map(|p| (p.r, p.free_energy)).collect();
    assert_eq!(points, [(5.0, 1.5), (6.0, -0.25)]);
}

/// Bundles written before the Coulomb cutoff existed were untruncated.
#[test]
fn settings_without_a_coulomb_cutoff_read_as_untruncated() {
    let mut json = serde_json::to_value(archive().settings).unwrap();
    json.as_object_mut().unwrap().remove("coulomb_cutoff");
    let settings: ScanSettings = serde_json::from_value(json).unwrap();
    assert_eq!(settings.coulomb_cutoff, None);
}

fn load_error(bytes: &[u8]) -> String {
    format!("{:#}", Bundle::from_zip(bytes).unwrap_err())
}

fn session_zip() -> Vec<u8> {
    let bundle = Bundle {
        session: session(),
        ..Default::default()
    };
    bundle.to_zip(&Extracts::default()).unwrap()
}

#[test]
fn an_old_format_file_is_refused_and_told_to_rescan() {
    let mut old = b"DUELLO-SCAN\0\x04\0\0\0".to_vec();
    old.extend([0; 64]);
    let error = load_error(&old);
    assert!(error.contains("re-run the scan"), "{error}");
}

#[test]
fn a_version_5_file_without_a_steric_reference_is_refused() {
    let manifest = r#"{"format":"duello-session","version":5,"parts":[]}"#;
    let error = load_error(&with_entry_replaced(
        &session_zip(),
        "manifest.json",
        manifest.as_bytes(),
    ));
    assert!(error.contains("re-run the scan"), "{error}");
}

/// Sweeps read each point's moments from the session, not a re-titration.
#[test]
fn titration_moments_survive_the_round_trip() {
    let mut scan = archive();
    scan.bodies[0].multipole = Some(crate::archive::tests::multipole());
    let bundle = Bundle {
        scan: Some(scan),
        ..Default::default()
    };
    let restored = round_trip(&bundle).scan.unwrap();
    assert_eq!(restored.bodies, bundle.scan.unwrap().bodies);
}

#[test]
fn a_version_7_file_without_multipoles_is_refused() {
    let manifest = r#"{"format":"duello-session","version":7,"parts":[]}"#;
    let error = load_error(&with_entry_replaced(
        &session_zip(),
        "manifest.json",
        manifest.as_bytes(),
    ));
    assert!(error.contains("re-run the scan"), "{error}");
}

/// Grid scans before the split maps underestimate contact attraction, and a
/// session can't tell which grid filled it.
#[test]
fn a_version_8_file_from_the_biased_grid_is_refused() {
    let manifest = r#"{"format":"duello-session","version":8,"parts":[]}"#;
    let error = load_error(&with_entry_replaced(
        &session_zip(),
        "manifest.json",
        manifest.as_bytes(),
    ));
    assert!(error.contains("re-run the scan"), "{error}");
}

#[test]
fn a_newer_version_is_refused() {
    let manifest = r#"{"format":"duello-session","version":99,"parts":[]}"#;
    let error = load_error(&with_entry_replaced(
        &session_zip(),
        "manifest.json",
        manifest.as_bytes(),
    ));
    assert!(error.contains("newer"), "{error}");
}

#[test]
fn a_missing_session_entry_is_named() {
    let renamed = with_entry_renamed(&session_zip(), "session.json", "other.json");
    let error = load_error(&renamed);
    assert!(error.contains("session.json"), "{error}");
}

/// Opened files are untrusted: restoring indexes structures by `scanned`,
/// per-bead code zips the body vectors, and the mesh label sits beside the table.
#[test]
fn inconsistent_sessions_and_scans_are_refused() {
    let save = |bundle: Bundle| bundle.to_zip(&Extracts::default()).unwrap();
    let beyond = Session {
        scanned: Some([2, 0]),
        ..session()
    };
    let error = load_error(&save(Bundle {
        session: beyond,
        ..Default::default()
    }));
    assert!(error.contains("scanned"), "{error}");

    let mut short = archive();
    short.bodies[1].kinds.pop();
    let mut mislabelled = archive();
    mislabelled.settings.subdivision = crate::Subdivision::Lattice;
    for (scan, why) in [(short, "bead"), (mislabelled, "mesh")] {
        let error = load_error(&save(Bundle {
            scan: Some(scan),
            ..Default::default()
        }));
        assert!(error.contains(why), "{error}");
    }
}

fn compression_of(zip: &[u8], path: &str) -> zip::CompressionMethod {
    let mut archive = zip::ZipArchive::new(std::io::Cursor::new(zip)).unwrap();
    let method = archive.by_name(path).unwrap().compression();
    method
}

#[test]
fn the_gzipped_table_is_stored_and_text_is_deflated() {
    let zip = full().to_zip(&Extracts::default()).unwrap();
    use zip::CompressionMethod::{Deflated, Stored};
    assert_eq!(compression_of(&zip, "twobody/table.bin.gz"), Stored);
    for text in [
        "session.json",
        "twobody/scan.json",
        "twobody/pmf.csv",
        "manybody/run.json",
    ] {
        assert_eq!(compression_of(&zip, text), Deflated, "{text}");
    }
}

fn entry_text(zip: &[u8], path: &str) -> String {
    let mut reader = super::zipio::Reader::from_source(std::io::Cursor::new(zip)).unwrap();
    reader.text(path).unwrap()
}

/// Bead positions of an XYZ file, in file order.
fn xyz_positions(xyz: &str) -> Vec<Vector3> {
    let count: usize = xyz.lines().next().unwrap().trim().parse().unwrap();
    let beads: Vec<Vector3> = xyz
        .lines()
        .skip(2)
        .map(|line| {
            let xyz: Vec<f64> = line
                .split_whitespace()
                .skip(1)
                .map(|v| v.parse().unwrap())
                .collect();
            Vector3::new(xyz[0], xyz[1], xyz[2])
        })
        .collect();
    assert_eq!(beads.len(), count);
    beads
}

#[test]
fn the_strongest_binding_mode_is_written_first_with_both_bodies_r_apart() {
    use crate::poses::tests::planted_archive;
    let bundle = Bundle {
        scan: Some(planted_archive()),
        ..Default::default()
    };
    let zip = bundle.to_zip(&Extracts::default()).unwrap();

    let csv = entry_text(&zip, "twobody/modes/modes.csv");
    let header: Vec<&str> = csv.lines().next().unwrap().split(',').collect();
    let first: Vec<&str> = csv.lines().nth(1).unwrap().split(',').collect();
    let column = |name: &str| first[header.iter().position(|h| *h == name).unwrap()];
    assert_eq!(column("rank"), "1");
    // The planted well at R = 6 Å, not the deeper but isotropic slab at 5 Å.
    assert_eq!(column("R/Å").parse::<f64>().unwrap(), 6.0);
    // The deep isotropic slab holds nearly all of the attraction, so the share is tiny.
    let share: f64 = column("share/%").parse().unwrap();
    assert!((0.0..=100.0).contains(&share));
    assert!(column("b2/Å³").parse::<f64>().unwrap() < 0.0);

    // Fixture bodies: two beads each, of equal mass.
    let beads = xyz_positions(&entry_text(&zip, "twobody/modes/mode01_cg.xyz"));
    assert_eq!(beads.len(), 4);
    let centre = |b: &[Vector3]| (b[0] + b[1]) / 2.0;
    approx::assert_relative_eq!(
        (centre(&beads[2..]) - centre(&beads[..2])).norm(),
        6.0,
        epsilon = 1e-3
    );
    // No input structures, so no all-atom models.
    let names = entry_names(&zip);
    assert!(!names.iter().any(|n| n.ends_with(".pdb")), "{names:?}");
    assert!(
        !names.iter().any(|n| n.starts_with("twobody/poses/")),
        "{names:?}"
    );
}

/// Two beads with round multipole moments, so the CSV values are literals.
fn two_bead_molecule() -> crate::molecule::Molecule {
    use crate::molecule::{BeadRow, Molecule};
    let row = |kind: &str, charge| BeadRow {
        chain: "A".into(),
        residue: 1,
        kind: kind.into(),
        charge,
        charge_variance: Some(0.25),
        mass: 110.0,
        sigma: Some(6.0),
        epsilon: None,
        lambda: Some(0.5),
    };
    Molecule {
        body: crate::archive::tests::body("LYS"),
        beads: vec![row("LYS", 1.0), row("GLU", -0.5)],
        multipole: cgkitten::Multipole {
            charge: 0.5,
            charge_sq: 1.25,
            dipole: 2.0,
            dipole_sq: 5.0,
            quadrupole: 3.0,
            quadrupole_sq: 10.0,
        },
    }
}

/// `quantity`'s value in a quantity,value,unit CSV.
fn quantity(csv: &str, quantity: &str) -> f64 {
    let row = csv
        .lines()
        .find(|line| line.starts_with(quantity))
        .unwrap_or_else(|| panic!("no {quantity} in\n{csv}"));
    row.split(',').nth(1).unwrap().parse().unwrap()
}

#[test]
fn onebody_molecules_get_beads_multipoles_and_a_curve_only_if_given() {
    use crate::molecule::{Curve, MoleculeSpec};
    let cif = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/examples/calvados3/2CDS.cif"
    ))
    .unwrap();
    let mut curve = Curve::start(&cif, &MoleculeSpec::default(), &[], &[6.0, 7.0], 1).unwrap();
    curve.advance_ideal();
    let molecule = two_bead_molecule();
    let extracts = Extracts {
        molecules: vec![
            MoleculeExtract {
                name: "a.pdb",
                ph: 7.0,
                molecule: &molecule,
                curve: None,
            },
            MoleculeExtract {
                name: "b.pdb",
                ph: 7.0,
                molecule: &molecule,
                curve: Some(&curve),
            },
        ],
    };
    let zip = Bundle::default().to_zip(&extracts).unwrap();

    let multipoles = entry_text(&zip, "onebody/a/multipoles.csv");
    assert_eq!(quantity(&multipoles, "pH"), 7.0);
    assert_eq!(quantity(&multipoles, "net charge"), 0.5);
    assert_eq!(quantity(&multipoles, "capacitance"), 1.0);
    assert_eq!(quantity(&multipoles, "dipole"), 2.0);
    assert_eq!(quantity(&multipoles, "quadrupole"), 3.0);
    let beads = entry_text(&zip, "onebody/a/beads.csv");
    assert_eq!(beads.lines().count(), 1 + 2, "{beads}");
    assert!(beads.lines().nth(2).unwrap().contains("GLU"), "{beads}");

    let names = entry_names(&zip);
    assert!(!names.contains(&"onebody/a/titration.csv".to_string()));
    let titration = entry_text(&zip, "onebody/b/titration.csv");
    assert_eq!(titration.lines().count(), 1 + 2, "{titration}");
}

#[test]
fn the_ro_crate_describes_every_entry_in_the_zip() {
    let molecule = two_bead_molecule();
    let extracts = Extracts {
        molecules: vec![MoleculeExtract {
            name: "a.pdb",
            ph: 7.0,
            molecule: &molecule,
            curve: None,
        }],
    };
    let zip = full().to_zip(&extracts).unwrap();
    let crate_json: serde_json::Value =
        serde_json::from_str(&entry_text(&zip, "ro-crate-metadata.json")).unwrap();

    let graph = crate_json["@graph"].as_array().unwrap();
    let described = |name: &str| {
        graph.iter().any(|e| {
            e["@id"] == name && e["name"].is_string() && e["encodingFormat"].is_string()
                || e["@id"] == name && name == "ro-crate-metadata.json"
        })
    };
    let names = entry_names(&zip);
    assert!(names.contains(&"README.md".to_string()), "{names:?}");
    for name in &names {
        assert!(described(name), "{name} lacks an RO-Crate entity");
    }
    let files = graph.iter().filter(|e| e["@type"] == "File").count();
    assert_eq!(
        files + 1,
        names.len(),
        "one File per entry besides the descriptor"
    );
}

/// Salt-free runs have an unscreened sphere, which JSON can't write as a number.
#[test]
fn an_infinite_debye_length_round_trips() {
    let (mut run, _) = run_record();
    run.sphere.debye_length = f64::INFINITY;
    let bundle = Bundle {
        run: Some(run.clone()),
        ..Default::default()
    };
    assert_eq!(round_trip(&bundle).run, Some(run));
}

/// Opened files are untrusted; curve code indexes these vectors together.
#[test]
fn a_run_with_mismatched_curve_lengths_is_refused() {
    let bundle = Bundle {
        run: Some(run_record().0),
        ..Default::default()
    };
    let zip = bundle.to_zip(&Extracts::default()).unwrap();
    let short_g = with_entry_edited(&zip, "manybody/run.json", |_, bytes| {
        let mut json: serde_json::Value = serde_json::from_slice(bytes).unwrap();
        json["rdf"]["g"].as_array_mut().unwrap().pop();
        *bytes = serde_json::to_vec(&json).unwrap();
    });
    let error = load_error(&short_g);
    assert!(error.contains("g(r)"), "{error}");
}

fn entry_json(zip: &[u8], path: &str) -> serde_json::Value {
    let mut reader = super::zipio::Reader::from_source(std::io::Cursor::new(zip)).unwrap();
    reader.json(path).unwrap()
}

/// Version 9 recorded a global spline cutoff; the topology now fixes every
/// pair's range, so v9 still reads (the legacy key is ignored) and v10 drops it.
#[test]
fn a_version_9_scan_with_a_spline_cutoff_reads() {
    let bundle = Bundle {
        scan: Some(archive()),
        ..Default::default()
    };
    let zip = bundle.to_zip(&Extracts::default()).unwrap();
    assert!(entry_json(&zip, "twobody/scan.json")["settings"]
        .get("cutoff")
        .is_none());
    assert_eq!(entry_json(&zip, "manifest.json")["version"], 13);

    let v9 = with_version(&zip, 9);
    let v9 = with_entry_edited(&v9, "twobody/scan.json", |_, bytes| {
        let mut json: serde_json::Value = serde_json::from_slice(bytes).unwrap();
        json["settings"]["cutoff"] = 2000.0.into();
        *bytes = serde_json::to_vec(&json).unwrap();
    });
    let restored = Bundle::from_zip(&v9).unwrap().scan.unwrap();
    assert_eq!(restored.settings, bundle.scan.unwrap().settings);
}

fn with_dynamics() -> Bundle {
    Bundle {
        dynamics: Some(crate::dmc::sample_record()),
        dynamic_trajectory: Some(b"DUELLO-TRAJ\0 stand-in bytes".to_vec()),
        ..full()
    }
}

#[test]
fn a_session_with_dynamics_round_trips() {
    let original = with_dynamics();
    let restored = round_trip(&original);
    assert_eq!(restored.dynamics, original.dynamics);
    assert_eq!(restored.dynamic_trajectory, original.dynamic_trajectory);
    assert_eq!(restored.run, original.run);
}

/// Sessions saved before dynamics existed still open.
#[test]
fn a_version_10_session_opens_without_dynamics() {
    let zip = full().to_zip(&Extracts::default()).unwrap();
    assert_eq!(entry_json(&zip, "manifest.json")["version"], 13);
    let v10 = with_version(&zip, 10);
    let restored = Bundle::from_zip(&v10).unwrap();
    assert!(restored.dynamics.is_none() && restored.dynamic_trajectory.is_none());
    assert!(restored.run.is_some());
}

/// One row per lag: time on the proposal clock, MSD, D_eff, log-log slope,
/// ⟨P₁⟩, ⟨P₂⟩, Tr Q̃.
#[test]
fn the_diffusion_extract_has_the_documented_columns() {
    let zip = with_dynamics().to_zip(&Extracts::default()).unwrap();
    let csv = entry_text(&zip, "manybody/diffusion.csv");
    let rows: Vec<&str> = csv.lines().filter(|l| !l.starts_with('#')).collect();
    assert_eq!(
        rows[0],
        "lag_ns,msd_A2,d_eff_A2_per_ns,msd_slope,c1,c2,trace_q"
    );
    assert_eq!(rows.len(), 3);
    assert!(rows[1].starts_with("0.1,6,"), "{}", rows[1]);
    assert!(csv.contains("proposal clock"));
}

fn version_of(bundle: &Bundle) -> serde_json::Value {
    let zip = bundle.to_zip(&Extracts::default()).unwrap();
    entry_json(&zip, "manifest.json")["version"].clone()
}

/// Only neutron runs need format 14; anything else stays readable by
/// format-13 clients, such as duello-web pinned before it.
#[test]
fn bundles_without_neutrons_stay_version_13() {
    let scan_only = Bundle {
        scan: Some(archive()),
        ..Default::default()
    };
    assert_eq!(version_of(&scan_only), 13);
    assert_eq!(version_of(&full()), 13);
    let with_areas = Bundle {
        scan: Some(with_contact(&archive().table)),
        ..Default::default()
    };
    assert_eq!(version_of(&with_areas), 13);
}

// Invariant: unweighted contact areas write what older readers expect;
// weighted ones need format 16, so older readers refuse rather than show
// them as unweighted.
#[test]
fn only_weighted_contact_needs_format_16() {
    use crate::contact::ContactWeight;
    let uniform = Bundle {
        scan: Some(with_contact(&archive().table)),
        ..Default::default()
    };
    let zip = uniform.to_zip(&Extracts::default()).unwrap();
    let scan = entry_json(&zip, canonical::SCAN);
    let settings = &scan["contact"]["settings"];
    assert!(
        settings.is_object() && settings.get("weight").is_none(),
        "{scan}"
    );

    let weighted = Bundle {
        scan: Some(with_weighted_contact(
            &archive().table,
            ContactWeight::Lambda,
        )),
        ..Default::default()
    };
    assert_eq!(version_of(&weighted), 16);
    let restored = round_trip(&weighted).scan.unwrap();
    let settings = restored.contact.areas().unwrap().settings();
    assert_eq!(settings.weight, ContactWeight::Lambda);
}

// Invariant: a baked weighted term keeps its weighting, so ε keeps its
// meaning and older readers still refuse it.
#[test]
fn baked_weighted_contact_keeps_its_weight() {
    use crate::contact::{ContactWeight, CosoluteContact};
    let scan = with_weighted_contact(&archive().table, ContactWeight::Lambda);
    let baked = scan
        .with_contact(CosoluteContact::new(0.02, 1.0).unwrap())
        .unwrap();
    let bundle = Bundle {
        scan: Some(baked),
        ..Default::default()
    };
    assert_eq!(version_of(&bundle), 16);
    let restored = round_trip(&bundle).scan.unwrap();
    assert_eq!(restored.contact.weight(), ContactWeight::Lambda);
    assert!(restored.contact.applied().is_some());
}

/// Format 13 has no radiation, so an X-ray run must not write one.
#[test]
fn xray_runs_write_no_radiation() {
    let zip = full().to_zip(&Extracts::default()).unwrap();
    let run = entry_json(&zip, "manybody/run.json");
    assert!(run["spec"].get("radiation").is_none(), "{}", run["spec"]);
}

// Invariant I7: a format-13 reader refuses a neutron run or setting rather
// than show it as X-ray.
#[test]
fn neutron_runs_and_settings_need_version_14() {
    use crate::nbody::run_tests::{archive, neutron_spec, run_to, NEUTRON_UNIT};
    let scan = archive(true, &["X"]);
    let mut run = NBodyRun::start_with_table(&scan, neutron_spec(0.3), NEUTRON_UNIT).unwrap();
    run_to(&mut run, |s| matches!(s, Stage::Production { .. }));
    let with_run = Bundle {
        session: session(),
        run: Some(run.results()),
        ..Default::default()
    };
    assert_eq!(version_of(&with_run), 14);
    let mut setting = session();
    setting.run = Some(neutron_spec(0.3));
    let with_setting = Bundle {
        session: setting,
        ..Default::default()
    };
    assert_eq!(version_of(&with_setting), 14);
}

// Invariant D4: a format-11 homodimer archive, a legacy Exchange table with
// asymmetric slabs, still loads as written.
#[test]
fn format_11_legacy_exchange_archive_reads() {
    let mut scan = archive();
    scan.settings.homo_dimer = true;
    let mut meta = scan.table.metadata.clone().unwrap_or_default();
    meta.point_group = icotable::PointGroup::Exchange;
    scan.table.metadata = Some(meta);
    let bundle = Bundle {
        scan: Some(scan),
        ..Default::default()
    };
    let zip = with_version(&bundle.to_zip(&Extracts::default()).unwrap(), 11);
    let restored = Bundle::from_zip(&zip).unwrap().scan.unwrap();
    let original = bundle.scan.unwrap();
    assert_same_scan(&restored, &original);
    let pg = restored.table.metadata.unwrap().point_group;
    assert_eq!(pg, icotable::PointGroup::Exchange);
}

fn with_contact(on: &crate::Table6DAdaptive<f32>) -> ScanArchive {
    with_weighted_contact(on, crate::contact::ContactWeight::Uniform)
}

fn with_weighted_contact(
    on: &crate::Table6DAdaptive<f32>,
    weight: crate::contact::ContactWeight,
) -> ScanArchive {
    use crate::contact::{every_pose, ContactSettings, ContactTable};
    let mut scan = archive();
    let settings = ContactSettings {
        selection: "atomtype LYS".into(),
        probe_radius: 2.0,
        max_ndiv: 1,
        skip_above: 30.0,
        weight,
    };
    let table = ContactTable::tabulate(on, every_pose(1), 0.0, settings, None, |p| p.r() * 10.0);
    scan.contact = crate::contact::ScanContact::Areas(Box::new(table.unwrap()));
    scan
}

// The contact table and its settings survive a save.
#[test]
fn contact_archive_round_trips() {
    use crate::contact::CosoluteContact;
    let scan = with_contact(&archive().table);
    let bundle = Bundle {
        scan: Some(scan.clone()),
        ..Default::default()
    };
    let restored = round_trip(&bundle).scan.unwrap();
    let contact = restored.contact.areas().unwrap();
    let original = scan.contact.areas().unwrap();
    assert_eq!(contact.settings(), original.settings());
    assert_eq!(contact.reach(), original.reach());
    let cosolute = CosoluteContact::new(0.03, 1.0).unwrap();
    let (a, b) = (
        restored.thermodynamics(cosolute).unwrap(),
        scan.thermodynamics(cosolute).unwrap(),
    );
    assert_eq!(format!("{:?}", a.0), format!("{:?}", b.0));
    assert_ne!(format!("{:?}", a.0), format!("{:?}", scan.points));
}

// A contact table on another layout is refused on load.
#[test]
fn contact_layout_mismatch_refused_on_load() {
    let mut foreign = archive().table;
    foreign.slab_res[0] = icotable::adaptive::SlabResolution::Repulsive;
    let bundle = Bundle {
        scan: Some(with_contact(&foreign)),
        ..Default::default()
    };
    let zip = bundle.to_zip(&Extracts::default()).unwrap();
    assert!(Bundle::from_zip(&zip).is_err());
}

// Extracts show what the web showed when it saved: PMF and modes with the
// session's cosolute.
#[test]
fn twobody_extracts_carry_the_sessions_cosolute() {
    use crate::contact::CosoluteContact;
    use crate::modes::{export::ModeExport, ModeSpec};
    let scan = crate::contact::thermodynamics_tests::with_area(100.0);
    let cosolute = CosoluteContact::new(0.05, 1.0).unwrap();
    let zip = |contact| {
        let bundle = Bundle {
            session: Session {
                contact,
                ..session()
            },
            scan: Some(scan.clone()),
            ..Default::default()
        };
        bundle.to_zip(&Extracts::default()).unwrap()
    };
    let (off, on) = (zip(CosoluteContact::default()), zip(cosolute));
    let spec = ModeSpec::with_cosolute(cosolute);
    let modes = ModeExport::new(&scan, spec, None).unwrap().csv();
    assert_eq!(entry_text(&on, "twobody/modes/modes.csv"), modes);
    let (points, _) = scan.thermodynamics(cosolute).unwrap();
    let pmf = entry_text(&on, "twobody/pmf.csv");
    assert_eq!(pmf, crate::report::pmf_csv(&points));
    assert_ne!(pmf, entry_text(&off, "twobody/pmf.csv"));
}

// Invariant I7: a neutron run is saved as one.
#[test]
fn a_neutron_run_round_trips() {
    use crate::nbody::run_tests::{archive, neutron_spec, run_to, NEUTRON_UNIT};
    let scan = archive(true, &["X"]);
    let spec = neutron_spec(0.3);
    let mut run = NBodyRun::start_with_table(&scan, spec.clone(), NEUTRON_UNIT).unwrap();
    run_to(&mut run, |s| matches!(s, Stage::Production { .. }));
    run.step(10).unwrap();
    let bundle = Bundle {
        session: session(),
        run: Some(run.results()),
        ..Default::default()
    };
    let restored = round_trip(&bundle).run.unwrap();
    assert_eq!(restored.spec.radiation, spec.radiation);
    assert_eq!(Some(restored), bundle.run);
}

fn applied_scan() -> (ScanArchive, crate::contact::CosoluteContact) {
    let cosolute = crate::contact::CosoluteContact::new(0.02, 0.5).unwrap();
    let scan = crate::contact::thermodynamics_tests::with_area(50.0);
    (scan.with_contact(cosolute).unwrap(), cosolute)
}

// Invariant I7: only a baked term needs format 15, so a reader that would
// show it as an unlabelled scan refuses it; the term survives a save.
#[test]
fn applied_bundle_is_v15_and_round_trips() {
    let (scan, cosolute) = applied_scan();
    let bundle = Bundle {
        scan: Some(scan.clone()),
        ..Default::default()
    };
    assert_eq!(version_of(&bundle), 15);
    let zip = bundle.to_zip(&Extracts::default()).unwrap();
    assert!(!entry_names(&zip)
        .iter()
        .any(|n| n == "twobody/contact.bin.gz"));
    let restored = Bundle::from_zip(&zip).unwrap().scan.unwrap();
    assert_same_scan(&restored, &scan);
    assert_eq!(restored.contact.applied(), Some(cosolute));
}

// Invariant I1 at the reader: a hand-edited scan with areas and an applied
// term would add the term twice.
#[test]
fn areas_and_applied_together_is_rejected() {
    let bundle = Bundle {
        scan: Some(with_contact(&archive().table)),
        ..Default::default()
    };
    let zip = bundle.to_zip(&Extracts::default()).unwrap();
    let applied = serde_json::to_value(applied_scan().1).unwrap();
    let edited = with_entry_edited(&zip, "twobody/scan.json", |_, bytes| {
        let mut json: serde_json::Value = serde_json::from_slice(bytes).unwrap();
        json["applied"] = applied.clone();
        *bytes = serde_json::to_vec(&json).unwrap();
    });
    let error = load_error(&edited);
    assert!(error.contains("applied"), "{error}");
}

// Invariant I2 on save: a session cosolute on a baked scan is not added
// again; the session still saves, with the baked PMF.
#[test]
fn a_session_cosolute_on_an_applied_scan_still_saves() {
    let (scan, cosolute) = applied_scan();
    let bundle = Bundle {
        session: Session {
            contact: cosolute,
            ..session()
        },
        scan: Some(scan.clone()),
        ..Default::default()
    };
    let zip = bundle.to_zip(&Extracts::default()).unwrap();
    let pmf = entry_text(&zip, "twobody/pmf.csv");
    assert_eq!(pmf, crate::report::pmf_csv(&scan.points));
}

// Invariant I5 at the reader: an inactive term marked applied would refuse
// every later term while including none.
#[test]
fn an_inactive_applied_term_is_refused() {
    let bundle = Bundle {
        scan: Some(archive()),
        ..Default::default()
    };
    let zip = bundle.to_zip(&Extracts::default()).unwrap();
    let inactive = serde_json::to_value(crate::contact::CosoluteContact::default()).unwrap();
    let edited = with_entry_edited(&zip, "twobody/scan.json", |_, bytes| {
        let mut json: serde_json::Value = serde_json::from_slice(bytes).unwrap();
        json["applied"] = inactive.clone();
        *bytes = serde_json::to_vec(&json).unwrap();
    });
    let error = load_error(&edited);
    assert!(error.contains("inactive"), "{error}");
}

// Invariant I2 through a save: the session's cosolute on an applied scan is
// saved off, else every path taking it, such as `modes`, fails on reopening.
#[test]
fn a_saved_session_reopens_with_a_usable_cosolute() {
    let (scan, cosolute) = applied_scan();
    let bundle = Bundle {
        session: Session {
            contact: cosolute,
            ..session()
        },
        scan: Some(scan),
        ..Default::default()
    };
    let restored = Bundle::from_zip(&bundle.to_zip(&Extracts::default()).unwrap()).unwrap();
    let scan = restored.scan.unwrap();
    let shown = scan.thermodynamics(restored.session.contact);
    assert!(
        shown.is_ok(),
        "reopened session unusable: {:#}",
        shown.unwrap_err()
    );
}

// Invariant I2 through a save: saved many-body inputs carry a cosolute too,
// which an applied scan must not take again.
#[test]
fn a_run_cosolute_on_an_applied_scan_is_saved_off() {
    let (scan, cosolute) = applied_scan();
    let mut spec = crate::nbody::RunSpec::new(10, 0.001);
    spec.contact = cosolute;
    let bundle = Bundle {
        session: Session {
            run: Some(spec),
            ..session()
        },
        scan: Some(scan),
        ..Default::default()
    };
    let restored = round_trip(&bundle);
    let run = restored.session.run.unwrap();
    assert!(!run.contact.is_active(), "{:?}", run.contact);
    assert_eq!(restored.session.structures, bundle.session.structures);
}

// A corrupt run proves it is skipped.
#[test]
fn the_scan_alone_is_read_without_the_many_body_parts() {
    let zip = full().to_zip(&Extracts::default()).unwrap();
    let zip = with_entry_replaced(&zip, canonical::RUN, b"not json");
    assert!(Bundle::from_zip(&zip).is_err());
    let (saved, scan) = Bundle::scan_from(std::io::Cursor::new(zip)).unwrap();
    assert_same_scan(&scan.unwrap(), &steric_archive());
    assert_eq!(saved.scanned, session().scanned);
}

#[test]
fn the_scan_reader_refuses_the_old_format() {
    let err = Bundle::scan_from(std::io::Cursor::new(b"DUELLO-SCAN\0rest".to_vec())).unwrap_err();
    assert!(err.to_string().contains("older duello format"), "{err}");
}
