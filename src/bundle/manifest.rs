//! `manifest.json`: what the archive holds, and the format version readers check.

use super::zipio::{Entry, Reader, Source};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::io::Read;
use zip::DateTime;

const PATH: &str = "manifest.json";
const FORMAT: &str = "duello-session";
/// Bumped on any layout or JSON shape change; readers refuse versions outside
/// [`OLDEST_READ`]..=this.
///
/// Version 12: homodimer tables are `ExchangeHalfTurn`, ω the HalfTurn
/// dihedral. The table carries its point group, so 11's legacy `Exchange`
/// tables read unchanged.
///
/// Version 13: an optional cosolute contact-area table; older files have none.
///
/// Version 14: a run records its radiation; older runs were X-ray. Written
/// only for neutron runs, so an older duello refuses those rather than show
/// them as X-ray, and still reads everything else.
///
/// Version 15: a scan may have its cosolute contact term already applied.
/// Written only for such scans, so an older reader refuses them rather than
/// show the merged table as the scan's own.
///
/// Version 16: contact areas may be weighted per bead pair. Written only for
/// such scans, so an older reader refuses them rather than show them as
/// unweighted.
pub const FORMAT_VERSION: u32 = 16;

/// What every session is written as at least.
const BASE: u32 = 13;
/// First version with neutron runs.
const NEUTRONS: u32 = 14;
/// First version with an applied contact term.
const APPLIED_CONTACT: u32 = 15;
/// First version with weighted contact areas.
const WEIGHTED_CONTACT: u32 = 16;

/// What a session needs beyond [`BASE`], so it is written as the oldest
/// version that holds it.
#[derive(Clone, Copy, Default)]
pub struct Needs {
    /// A neutron run or setting.
    pub neutrons: bool,
    /// A scan with its contact term applied.
    pub applied_contact: bool,
    /// A scan with weighted contact areas.
    pub weighted_contact: bool,
}

impl Needs {
    fn version(self) -> u32 {
        [
            (self.neutrons, NEUTRONS),
            (self.applied_contact, APPLIED_CONTACT),
            (self.weighted_contact, WEIGHTED_CONTACT),
        ]
        .into_iter()
        .filter_map(|(needed, version)| needed.then_some(version))
        .fold(BASE, u32::max)
    }
}

/// Oldest version still read. Version 9 also recorded a global spline cutoff,
/// dropped on read: its stored tables were splined and shifted at that cutoff,
/// so they load as computed then, not as the recorded topology alone implies.
const OLDEST_READ: u32 = 9;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Part {
    Twobody,
    Manybody,
    Trajectory,
    /// Since version 11.
    Dynamics,
    #[serde(rename = "dynamic-trajectory")]
    DynamicTrajectory,
}

#[derive(Serialize, Deserialize)]
pub struct Manifest {
    format: String,
    version: u32,
    /// Writer's duello version.
    duello: String,
    /// UTC, ISO 8601.
    created: String,
    pub parts: Vec<Part>,
}

impl Manifest {
    /// The oldest version that holds what `needs` lists.
    pub fn new(parts: Vec<Part>, created: &Civil, needs: Needs) -> Self {
        Self {
            format: FORMAT.into(),
            version: needs.version(),
            duello: crate::VERSION.into(),
            created: created.iso(),
            parts,
        }
    }

    pub fn created(&self) -> &str {
        &self.created
    }

    pub fn entry(&self) -> Result<Entry<'static>> {
        Entry::json(PATH, self, "Format, version and the parts present")
    }

    /// Checks the version before the rest, whose shape may differ in others.
    pub fn read(zip: &mut Reader) -> Result<Self> {
        let json: serde_json::Value = zip.json(PATH)?;
        let head = Head::deserialize(&json).context(PATH)?;
        ensure!(head.format == FORMAT, "not a duello session file");
        ensure!(
            head.version >= OLDEST_READ,
            "session format version {} is older than this duello reads ({OLDEST_READ}); re-run the scan",
            head.version
        );
        ensure!(
            head.version <= FORMAT_VERSION,
            "session format version {} is newer than this duello reads ({FORMAT_VERSION}); update duello",
            head.version
        );
        Self::deserialize(json).context(PATH)
    }
}

/// The part every version shares.
#[derive(Deserialize)]
struct Head {
    format: String,
    version: u32,
}

/// The `.duello` container before sessions were zips.
const OLD_MAGIC: &[u8] = b"DUELLO-SCAN\0";

/// Peeks at the start of `source`, then rewinds it for the zip reader.
pub fn refuse_old_format(source: &mut impl Source) -> Result<()> {
    let mut head = Vec::with_capacity(OLD_MAGIC.len());
    source
        .by_ref()
        .take(OLD_MAGIC.len() as u64)
        .read_to_end(&mut head)?;
    source.rewind()?;
    ensure!(head != OLD_MAGIC, "older duello format; re-run the scan");
    Ok(())
}

/// A UTC calendar time; zip and ISO 8601 both want one, and std has none.
pub struct Civil([u32; 6]);

pub fn now() -> Civil {
    let seconds = web_time::SystemTime::now()
        .duration_since(web_time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    Civil::from_unix(seconds)
}

impl Civil {
    /// Howard Hinnant's days-to-civil algorithm.
    fn from_unix(seconds: u64) -> Self {
        let (days, rest) = ((seconds / 86_400) as i64, (seconds % 86_400) as u32);
        let z = days + 719_468;
        let era = z.div_euclid(146_097);
        let doe = z.rem_euclid(146_097);
        let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
        let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
        let year = (yoe + era * 400 + i64::from(month <= 2)) as u32;
        Self([year, month, day, rest / 3600, rest / 60 % 60, rest % 60])
    }

    fn iso(&self) -> String {
        let [y, mo, d, h, mi, s] = self.0;
        format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}Z")
    }

    /// Falls back to the zip epoch outside zip's 1980–2107 range.
    pub fn zip(&self) -> DateTime {
        let [year, rest @ ..] = self.0;
        let [mo, d, h, mi, s] = rest.map(|x| x as u8);
        let year = u16::try_from(year).unwrap_or(0);
        DateTime::from_date_and_time(year, mo, d, h, mi, s).unwrap_or_default()
    }
}
