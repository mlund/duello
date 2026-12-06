//! Readable copies of results; derived on write, never read back.

use super::zipio::Entry;
use crate::archive::{ScanArchive, Session};
use crate::dmc::DynamicRecord;
use crate::modes::export::{session_atoms, ModeExport, ModeFile};
use crate::modes::ModeSpec;
use crate::nbody::RunRecord;

const XYZ: &str = "chemical/x-xyz";

pub fn twobody(scan: &ScanArchive, session: &Session) -> Vec<Entry<'static>> {
    let pmf = Entry::text(
        "twobody/pmf.csv",
        crate::report::pmf_csv(&shown_pmf(scan, session)),
        "text/csv",
        "Potential of mean force F(R), mean energy U(R) and its variance C(R)/k, \
         with the session's cosolute contact term",
    );
    let bodies = (1..).zip(&scan.bodies).map(|(i, body)| {
        Entry::text(
            &format!("twobody/mol{i}_cg.xyz"),
            body.to_xyz(),
            XYZ,
            &format!("Molecule {i} beads (Å)"),
        )
    });
    std::iter::once(pmf)
        .chain(bodies)
        .chain(mode_entries(scan, session))
        .collect()
}

/// The PMF as shown, with the session's cosolute; as scanned if that
/// fails, as the web then shows the scan's own.
fn shown_pmf(scan: &ScanArchive, session: &Session) -> Vec<crate::report::PmfPoint> {
    scan.thermodynamics(session.contact)
        .map(|(points, _)| points)
        .unwrap_or_else(|e| {
            log::warn!("PMF saved without the cosolute: {e:#}");
            scan.points.clone()
        })
}

/// Binding modes, with all-atom models if the session kept the scanned
/// structures, ranked with the session's cosolute as the PMF was shown.
fn mode_entries(scan: &ScanArchive, session: &Session) -> Vec<Entry<'static>> {
    let spec = ModeSpec::with_cosolute(session.contact);
    // Fails only for contact areas missing or not matching the table, which
    // the web refuses on load; the rest of the session is still worth saving.
    ModeExport::new(scan, spec, session_atoms(session, scan)).map_or_else(
        |e| {
            log::warn!("Binding modes left out of the session: {e:#}");
            Vec::new()
        },
        |export| export.files().into_iter().map(mode_entry).collect(),
    )
}

fn mode_entry(f: ModeFile) -> Entry<'static> {
    Entry::text(
        &format!("twobody/modes/{}", f.name),
        f.contents,
        f.media_type,
        &f.description,
    )
}

pub fn manybody(run: &RunRecord) -> Vec<Entry<'static>> {
    vec![
        Entry::text(
            "manybody/scattering.csv",
            run.report_csv(),
            "text/csv",
            "Scattering I(q), form factor P(q) and structure factors, run statistics as # comments",
        ),
        Entry::text(
            "manybody/rdf.csv",
            run.rdf_analysis().to_csv(),
            "text/csv",
            "Mass-centre g(r), its views along r and the Kirkwood–Buff G22 and S(0) as # comments",
        ),
        Entry::text(
            "manybody/energy.csv",
            run.energy_csv(),
            "text/csv",
            "Energy per body U/N against sweeps",
        ),
    ]
}

pub fn dynamics(record: &DynamicRecord) -> Entry<'static> {
    Entry::text(
        "manybody/diffusion.csv",
        record.report.to_csv(),
        "text/csv",
        "Dynamic MC: MSD, D_eff, its log-log slope, ⟨P₁⟩, ⟨P₂⟩ and Tr Q̃ against lag time, fits as # comments",
    )
}
