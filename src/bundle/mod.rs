//! The `.duello.zip` session file: every tab's inputs, the two-body scan and
//! the many-body run, as a zip any unzip tool opens.
//!
//! JSON, YAML and structure files are read back; CSV and XYZ extracts are
//! written for readers only, so editing one can't corrupt a session.

mod canonical;
mod extracts;
mod fair;
mod manifest;
mod onebody;
mod zipio;

use crate::archive::{ScanArchive, Session};
use crate::dmc::DynamicRecord;
use crate::molecule::{Curve, Molecule};
use crate::nbody::RunRecord;
use anyhow::Result;
use manifest::{Manifest, Part};
use zipio::Reader;

/// One saved session; `scan` and `run` exist only if they did when saved.
#[derive(Clone, Debug, Default)]
pub struct Bundle {
    pub session: Session,
    pub scan: Option<ScanArchive>,
    pub run: Option<RunRecord>,
    /// The run's, if it recorded one; apart from `run` so a save can borrow
    /// it from the running engine instead of copying hundreds of MB.
    pub trajectory: Option<Vec<u8>>,
    /// A dynamic run from the many-body run's frames, and its trajectory.
    pub dynamics: Option<DynamicRecord>,
    pub dynamic_trajectory: Option<Vec<u8>>,
}

/// A session to save, borrowed from wherever its parts live. A trajectory
/// is saved only with its run, a dynamic trajectory only with its record.
#[derive(Clone, Copy)]
pub struct BundleRef<'a> {
    pub session: &'a Session,
    pub scan: Option<&'a ScanArchive>,
    pub run: Option<&'a RunRecord>,
    pub trajectory: Option<&'a [u8]>,
    pub dynamics: Option<&'a DynamicRecord>,
    pub dynamic_trajectory: Option<&'a [u8]>,
}

/// Results written for readers but never read back, because they can be
/// recomputed from the session's inputs.
#[derive(Default)]
pub struct Extracts<'a> {
    pub molecules: Vec<MoleculeExtract<'a>>,
}

/// One Onebody molecule, saved under `onebody/<name>/`.
pub struct MoleculeExtract<'a> {
    pub name: &'a str,
    /// The pH it was titrated at.
    pub ph: f64,
    pub molecule: &'a Molecule,
    pub curve: Option<&'a Curve>,
}

impl Bundle {
    pub fn to_zip(&self, extracts: &Extracts) -> Result<Vec<u8>> {
        self.as_ref().to_zip(extracts)
    }

    pub fn as_ref(&self) -> BundleRef<'_> {
        BundleRef {
            session: &self.session,
            scan: self.scan.as_ref(),
            run: self.run.as_ref(),
            trajectory: self.trajectory.as_deref(),
            dynamics: self.dynamics.as_ref(),
            dynamic_trajectory: self.dynamic_trajectory.as_deref(),
        }
    }

    /// The session and its two-body scan, if any, without reading the
    /// other parts, so a large trajectory is neither buffered nor decoded.
    ///
    /// # Errors
    /// As [`from_zip`](Self::from_zip), for the parts read.
    pub fn scan_from(source: impl zipio::Source) -> Result<(Session, Option<ScanArchive>)> {
        let opened = Opened::new(source)?;
        Ok((opened.session, opened.scan))
    }

    pub fn from_zip(bytes: &[u8]) -> Result<Self> {
        let Opened {
            mut zip,
            manifest,
            session,
            scan,
        } = Opened::new(std::io::Cursor::new(bytes))?;
        let has = |part| manifest.parts.contains(&part);
        Ok(Self {
            session,
            scan,
            run: has(Part::Manybody)
                .then(|| canonical::read_run(&mut zip))
                .transpose()?,
            trajectory: has(Part::Trajectory)
                .then(|| zip.bytes(canonical::TRAJECTORY))
                .transpose()?,
            dynamics: has(Part::Dynamics)
                .then(|| zip.json(canonical::DYNAMICS))
                .transpose()?,
            dynamic_trajectory: has(Part::DynamicTrajectory)
                .then(|| zip.bytes(canonical::DYNAMIC_TRAJECTORY))
                .transpose()?,
        })
    }
}

/// What every reader takes from a session file; the zip stays open for
/// the rest.
struct Opened<'a> {
    zip: Reader<'a>,
    manifest: Manifest,
    session: Session,
    scan: Option<ScanArchive>,
}

impl<'a> Opened<'a> {
    fn new(mut source: impl zipio::Source + 'a) -> Result<Self> {
        manifest::refuse_old_format(&mut source)?;
        let mut zip = Reader::from_source(source)?;
        let manifest = Manifest::read(&mut zip)?;
        let session = canonical::read_session(&mut zip)?;
        let scan = manifest
            .parts
            .contains(&Part::Twobody)
            .then(|| canonical::read_scan(&mut zip))
            .transpose()?;
        Ok(Self {
            zip,
            manifest,
            session,
            scan,
        })
    }
}

impl BundleRef<'_> {
    pub fn to_zip(&self, extracts: &Extracts) -> Result<Vec<u8>> {
        let session = self.session_as_saved();
        let mut entries = canonical::session_entries(&session)?;
        if let Some(scan) = self.scan {
            entries.extend(canonical::scan_entries(scan)?);
            entries.extend(extracts::twobody(scan, &session));
        }
        if let Some(run) = self.run {
            entries.extend(canonical::run_entries(run, self.trajectory)?);
            entries.extend(extracts::manybody(run));
        }
        if let Some(record) = self.dynamics {
            entries.extend(canonical::dynamics_entries(
                record,
                self.dynamic_trajectory,
            )?);
            entries.push(extracts::dynamics(record));
        }
        entries.extend(onebody::entries(&extracts.molecules));
        let now = manifest::now();
        let needs = manifest::Needs {
            neutrons: self.has_neutrons(),
            applied_contact: self.has_applied_scan(),
            weighted_contact: self.has_weighted_contact(),
        };
        let manifest = Manifest::new(self.parts(), &now, needs);
        entries.insert(0, manifest.entry()?);
        let entries = fair::with_metadata(entries, manifest.created())?;
        zipio::write_zip(&entries, now.zip())
    }

    /// The session with its cosolutes off if the scan already includes one,
    /// so the reopened session never adds the term twice.
    fn session_as_saved(&self) -> std::borrow::Cow<'_, Session> {
        if self.has_applied_scan() && self.session.has_cosolute() {
            std::borrow::Cow::Owned(self.session.without_cosolutes())
        } else {
            std::borrow::Cow::Borrowed(self.session)
        }
    }

    fn has_applied_scan(&self) -> bool {
        self.scan.is_some_and(|s| s.contact.applied().is_some())
    }

    fn has_weighted_contact(&self) -> bool {
        self.scan.is_some_and(|s| s.contact.is_weighted())
    }

    /// A neutron run, or neutron settings for the next one.
    fn has_neutrons(&self) -> bool {
        let neutron = |spec: &crate::nbody::RunSpec| !crate::nbody::is_xray(&spec.radiation);
        self.run.is_some_and(|run| neutron(&run.spec))
            || self.session.run.as_ref().is_some_and(neutron)
    }

    /// The session itself is always present, so it isn't listed.
    fn parts(&self) -> Vec<Part> {
        let trajectory = self.run.is_some() && self.trajectory.is_some();
        let dynamic_trajectory = self.dynamics.is_some() && self.dynamic_trajectory.is_some();
        [
            (Part::Twobody, self.scan.is_some()),
            (Part::Manybody, self.run.is_some()),
            (Part::Trajectory, trajectory),
            (Part::Dynamics, self.dynamics.is_some()),
            (Part::DynamicTrajectory, dynamic_trajectory),
        ]
        .into_iter()
        .filter_map(|(part, present)| present.then_some(part))
        .collect()
    }
}

/// A file or directory name safe in any unzip tool: no separators, no `..`.
fn safe_name(name: &str) -> String {
    let name: String = name
        .chars()
        .map(|c| match c {
            'A'..='Z' | 'a'..='z' | '0'..='9' | '.' | '-' | '_' => c,
            _ => '_',
        })
        .collect();
    let name = name.trim_start_matches('.');
    if name.is_empty() {
        "unnamed".into()
    } else {
        name.into()
    }
}

/// `names` made unique by prefixing repeats with a counter, as users may
/// load two files of the same name.
fn unique_names(names: impl Iterator<Item = String>) -> Vec<String> {
    let mut unique: Vec<String> = Vec::new();
    for name in names {
        let free = (1..)
            .map(|n| match n {
                1 => name.clone(),
                n => format!("{n}-{name}"),
            })
            // Case-insensitive file systems would merge names differing by case.
            .find(|candidate| !unique.iter().any(|u| u.eq_ignore_ascii_case(candidate)))
            .expect("unbounded");
        unique.push(free);
    }
    unique
}

/// A scan's canonical entries, path and bytes: equal exactly when two scans
/// would save the same session.
#[cfg(test)]
pub(crate) fn scan_bytes(scan: &ScanArchive) -> Vec<(String, Vec<u8>)> {
    let entries = canonical::scan_entries(scan).unwrap();
    entries
        .into_iter()
        .map(|e| (e.path, e.bytes.into_owned()))
        .collect()
}

#[cfg(test)]
mod tests;
