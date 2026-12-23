//! The entries the app reads back, and their JSON shapes.

use super::zipio::{Entry, Packing, Reader};
use crate::archive::{
    CgBody, FreeSaltEstimate, ScanArchive, ScanBackend, ScanSettings, Session, StructureFile,
};
use crate::contact::{ContactSettings, ContactTable, ContactWeight, CosoluteContact, ScanContact};
use crate::dmc::DynamicRecord;
use crate::nbody::{RunRecord, RunSpec};
use crate::report::PmfPoint;
use crate::{Table6DAdaptive, VirialCoeff};
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

pub const SESSION: &str = "session.json";
pub const SCAN: &str = "twobody/scan.json";
pub const TABLE: &str = "twobody/table.bin.gz";
pub const TOPOLOGY: &str = "twobody/topology.yaml";
pub const RUN: &str = "manybody/run.json";
pub const TRAJECTORY: &str = "manybody/trajectory.traj";
pub const DYNAMICS: &str = "manybody/dynamics.json";
pub const DYNAMIC_TRAJECTORY: &str = "manybody/dynamics.traj";
pub const CONTACT: &str = "twobody/contact.bin.gz";

/// `Session` with each structure's contents moved to its own entry.
#[derive(Serialize, Deserialize)]
struct SessionJson {
    inputs: Option<ScanSettings>,
    structures: Vec<StructureRef>,
    scanned: Option<[usize; 2]>,
    estimate: Option<FreeSaltEstimate>,
    run: Option<RunSpec>,
    #[serde(default)]
    contact: CosoluteContact,
}

#[derive(Serialize, Deserialize)]
struct StructureRef {
    /// As the user named it.
    name: String,
    /// Entry holding the file.
    path: String,
    /// Kept chains; empty keeps all.
    chains: Vec<String>,
}

/// The scan apart from its table and topology, which are files of their own.
#[derive(Serialize, Deserialize)]
struct ScanJson {
    settings: ScanSettings,
    backend: ScanBackend,
    bodies: [CgBody; 2],
    points: Vec<PmfPoint>,
    /// Å³
    b2: f64,
    /// Å
    sigma: f64,
    /// Steric B₂₂ʳᵉᶠ (Å³); needs the structures, so it is stored rather than rebuilt.
    b2_ref: f64,
    /// Present when `CONTACT` holds a contact-area table.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    contact: Option<ContactJson>,
    /// The cosolute term already in table, PMF and B₂; never with `contact`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    applied: Option<CosoluteContact>,
    /// Weighting of the applied term's areas, so ε keeps its meaning.
    #[serde(default, skip_serializing_if = "ContactWeight::is_uniform")]
    applied_weight: ContactWeight,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ContactJson {
    settings: ContactSettings,
    /// Beyond this separation no two beads can touch.
    #[serde(rename = "reach/Å")]
    reach: f64,
}

pub fn session_entries(session: &Session) -> Result<Vec<Entry<'_>>> {
    let paths = structure_paths(&session.structures);
    let refs = session.structures.iter().zip(&paths);
    let json = SessionJson {
        inputs: session.inputs.clone(),
        structures: refs
            .clone()
            .map(|(s, path)| StructureRef {
                name: s.name.clone(),
                path: path.clone(),
                chains: s.chains.clone(),
            })
            .collect(),
        scanned: session.scanned,
        estimate: session.estimate,
        run: session.run.clone(),
        contact: session.contact,
    };
    let mut entries = vec![Entry::json(SESSION, &json, "Every tab's inputs")?];
    entries.extend(refs.map(|(s, path)| {
        Entry::new(
            path,
            s.contents.clone(),
            structure_format(path),
            "Input structure as loaded",
        )
    }));
    Ok(entries)
}

fn structure_format(path: &str) -> &'static str {
    if path.to_ascii_lowercase().ends_with(".cif") {
        "chemical/x-mmcif"
    } else {
        "chemical/x-pdb"
    }
}

fn structure_paths(structures: &[StructureFile]) -> Vec<String> {
    let names = structures.iter().map(|s| super::safe_name(&s.name));
    super::unique_names(names)
        .into_iter()
        .map(|name| format!("structures/{name}"))
        .collect()
}

pub fn read_session(zip: &mut Reader) -> Result<Session> {
    let json: SessionJson = zip.json(SESSION)?;
    let structures = json
        .structures
        .into_iter()
        .map(|r| {
            Ok(StructureFile {
                contents: zip.bytes(&r.path)?,
                name: r.name,
                chains: r.chains,
            })
        })
        .collect::<Result<_>>()?;
    let session = Session {
        inputs: json.inputs,
        structures,
        scanned: json.scanned,
        estimate: json.estimate,
        run: json.run,
        contact: json.contact,
    };
    session.check_consistency()?;
    Ok(session)
}

pub fn scan_entries(scan: &ScanArchive) -> Result<Vec<Entry<'static>>> {
    let json = ScanJson {
        settings: scan.settings.clone(),
        backend: scan.backend,
        bodies: scan.bodies.clone(),
        points: scan.points.clone(),
        b2: scan.virial.b2(),
        sigma: scan.virial.sigma(),
        b2_ref: scan.virial.reference(),
        contact: scan.contact.areas().map(|c| ContactJson {
            settings: c.settings().clone(),
            reach: c.reach(),
        }),
        applied: scan.contact.applied(),
        applied_weight: match scan.contact {
            ScanContact::Applied { weight, .. } => weight,
            _ => ContactWeight::Uniform,
        },
    };
    let mut entries = vec![
        Entry::json(
            SCAN,
            &json,
            "Scan settings, coarse-grained bodies, PMF points and B₂",
        )?,
        Entry::new(
            TABLE,
            scan.table.to_bytes()?,
            "application/gzip",
            "6D energy table: gzipped bincode, read by icotable",
        )
        .packed(Packing::Stored),
        Entry::text(
            TOPOLOGY,
            scan.topology_yaml.clone(),
            "application/yaml",
            "Atom kinds and pair potentials of the scan",
        ),
    ];
    if let Some(contact) = scan.contact.areas() {
        entries.push(
            Entry::new(
                CONTACT,
                contact.areas_bytes()?,
                "application/gzip",
                "Cosolute contact areas (Å²) per pose on the energy table's layout: \
                 gzipped bincode, read by icotable",
            )
            .packed(Packing::Stored),
        );
    }
    Ok(entries)
}

pub fn read_scan(zip: &mut Reader) -> Result<ScanArchive> {
    let json: ScanJson = zip.json(SCAN)?;
    let virial = VirialCoeff::from_raw_parts(json.b2, json.sigma)
        .with_reference(json.b2_ref)
        .homo_dimer(json.settings.homo_dimer);
    let table = Table6DAdaptive::from_bytes(&zip.bytes(TABLE)?)?;
    let contact = match (json.contact, json.applied) {
        (Some(_), Some(_)) => {
            anyhow::bail!("scan has both contact areas and a contact term already applied")
        }
        (Some(c), None) => ScanContact::Areas(Box::new(ContactTable::restore(
            c.settings,
            c.reach,
            &zip.bytes(CONTACT)?,
            &table,
        )?)),
        (None, Some(cosolute)) => {
            // Else the scan would refuse every term while including none.
            ensure!(
                cosolute.is_active(),
                "scan has an inactive contact term marked applied"
            );
            ScanContact::Applied {
                cosolute,
                weight: json.applied_weight,
            }
        }
        (None, None) => ScanContact::None,
    };
    let scan = ScanArchive {
        table,
        contact,
        topology_yaml: zip.text(TOPOLOGY)?,
        settings: json.settings,
        backend: json.backend,
        bodies: json.bodies,
        points: json.points,
        virial,
    };
    check_scan(&scan)?;
    Ok(scan)
}

fn check_scan(scan: &ScanArchive) -> Result<()> {
    for body in &scan.bodies {
        body.check_consistency()?;
    }
    // The label is stored beside the table, so a writer could disagree.
    let labelled = scan.settings.subdivision;
    ensure!(
        scan.table
            .levels
            .iter()
            .all(|l| l.subdivision() == labelled),
        "settings say {labelled:?} but the table uses another angular mesh"
    );
    Ok(())
}

pub fn run_entries<'a>(run: &RunRecord, trajectory: Option<&'a [u8]>) -> Result<Vec<Entry<'a>>> {
    let mut entries = vec![Entry::json(
        RUN,
        run,
        "Many-body inputs and results: S(q), g(r), energy trace, move statistics",
    )?];
    if let Some(trajectory) = trajectory {
        entries.push(
            Entry::new(
                TRAJECTORY,
                trajectory,
                "application/octet-stream",
                "Many-body trajectory; `duello nbody-expand` turns it into XTC",
            )
            .packed(Packing::DeflatedFast),
        );
    }
    Ok(entries)
}

pub fn read_run(zip: &mut Reader) -> Result<RunRecord> {
    let run: RunRecord = zip.json(RUN)?;
    run.check_consistency()?;
    Ok(run)
}

pub fn dynamics_entries<'a>(
    record: &DynamicRecord,
    trajectory: Option<&'a [u8]>,
) -> Result<Vec<Entry<'a>>> {
    let mut entries = vec![Entry::json(
        DYNAMICS,
        record,
        "Dynamic MC inputs and results: MSD, rotational correlations, diffusion coefficients",
    )?];
    if let Some(trajectory) = trajectory {
        entries.push(
            Entry::new(
                DYNAMIC_TRAJECTORY,
                trajectory,
                "application/octet-stream",
                "Dynamic MC trajectory (format 2, unwrapped positions); `duello nbody-expand` turns it into XTC",
            )
            .packed(Packing::DeflatedFast),
        );
    }
    Ok(entries)
}
