//! Many-body trajectory: positions and orientations only.
//!
//! Bodies are rigid, so poses plus the reference beads in the header give every
//! bead coordinate; offline analysis can apply any form factors or hydration
//! model without rerunning MC.
//!
//! Layout, all little-endian:
//! - magic `DUELLO-TRAJ\0`, then `u32` format version
//! - `u32` header length, then the header as UTF-8 JSON
//! - fixed-size records: `u32` copy, `u64` sweep, `f64` box length, then per
//!   body `f64` x, y, z, qw, qx, qy, qz
//!
//! f64, not f32: rounding could move a pair sampled just outside contact
//! inside it, so offline energies would see an overlap the run never had.
//! Fixed records let readers such as numpy map frames without parsing.

use super::{Frame, Pose};
use crate::archive::{CgBody, ScanSettings};
use crate::{UnitQuaternion, Vector3};
use anyhow::{ensure, Result};
use faunus::topology::io::ANGSTROM_TO_NM;
use nalgebra::Quaternion;
use serde::{Deserialize, Serialize};
use std::io::{ErrorKind, Read, Write};

/// Run description stored once at the start of the file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryHeader {
    pub n_bodies: usize,
    /// Protein concentration in mol/L (the salt is in `settings.ionic_strength`).
    pub protein_molarity: f64,
    pub sweeps_per_frame: u64,
    pub equilibration_sweeps: u64,
    /// False if equilibration hit its sweep cap without converging.
    pub equilibrated: bool,
    /// Beads in the body frame. All bodies are this one species: runs
    /// accept only homo-dimer scans.
    pub reference: CgBody,
    /// The scan the table came from, including its temperature.
    pub settings: ScanSettings,
    /// Production move steps (Å, rad); absent in files from before tuning.
    #[serde(default)]
    pub translation: Option<f64>,
    #[serde(default)]
    pub rotation: Option<f64>,
    /// Present only in dynamic runs (format 2), whose positions are
    /// unwrapped: continuous across the box, for displacements.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dynamics: Option<DynamicHeader>,
}

/// How a dynamic run's sweeps map to time. All times are on the proposal
/// clock: a sweep is one attempted move per body and lasts `time_step`. The
/// stride and burn-in are the header's `sweeps_per_frame` and
/// `equilibration_sweeps`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DynamicHeader {
    /// δt, ns per sweep.
    pub time_step: f64,
    /// Å²/ns and 1/ns at infinite dilution.
    pub d_t: f64,
    pub d_r: f64,
    /// Pa·s, if known.
    pub viscosity: Option<f64>,
    /// Where D_t and D_r came from.
    pub model: String,
    /// The table's precision on the GPU, "F32" or "F16".
    pub precision: String,
}

const MAGIC: &[u8; 12] = b"DUELLO-TRAJ\0";
/// Bumped on any layout change, so old readers fail rather than misread.
/// Version 2 is a dynamic run: same records, unwrapped positions, and a
/// `dynamics` header; equilibrium runs still write version 1.
const FORMAT_VERSION: u32 = 1;
const DYNAMIC_FORMAT_VERSION: u32 = 2;

fn version(header: &TrajectoryHeader) -> u32 {
    if header.dynamics.is_some() {
        DYNAMIC_FORMAT_VERSION
    } else {
        FORMAT_VERSION
    }
}
/// A header is a few kB; a larger length means a damaged or foreign file.
const MAX_HEADER_BYTES: u32 = 64 << 20;
/// Far above any run; a larger count means a damaged or foreign header.
pub const MAX_BODIES: usize = 1 << 20;

/// copy, sweep, box, then seven f64 per body.
fn record_size(n_bodies: usize) -> usize {
    4 + 8 + 8 + 56 * n_bodies
}

pub struct TrajectoryWriter<W: Write> {
    sink: W,
    n_bodies: usize,
    /// Reused for every record, as the size is fixed.
    record: Vec<u8>,
    /// Set after a failed write, which may have left a partial record; a
    /// later record would land misaligned and corrupt every frame after it.
    failed: bool,
}

impl<W: Write> TrajectoryWriter<W> {
    pub fn new(header: &TrajectoryHeader, mut sink: W) -> Result<Self> {
        ensure!(
            header.n_bodies <= MAX_BODIES,
            "too many bodies for a trajectory"
        );
        let json = serde_json::to_vec(header)?;
        sink.write_all(MAGIC)?;
        sink.write_all(&version(header).to_le_bytes())?;
        sink.write_all(&u32::try_from(json.len())?.to_le_bytes())?;
        sink.write_all(&json)?;
        Ok(Self {
            sink,
            n_bodies: header.n_bodies,
            record: Vec::with_capacity(record_size(header.n_bodies)),
            failed: false,
        })
    }

    /// Writes one record in a single call, so an interrupted run leaves at
    /// most one partial record, which readers skip.
    pub fn append(&mut self, frame: &Frame) -> Result<()> {
        ensure!(
            !self.failed,
            "an earlier write failed; the trajectory ends there"
        );
        ensure!(
            frame.poses.len() == self.n_bodies,
            "frame has {} bodies, header says {}",
            frame.poses.len(),
            self.n_bodies
        );
        self.encode(frame)?;
        let written = self.sink.write_all(&self.record);
        self.failed = written.is_err();
        Ok(written?)
    }

    fn encode(&mut self, frame: &Frame) -> Result<()> {
        let record = &mut self.record;
        record.clear();
        record.extend(u32::try_from(frame.copy)?.to_le_bytes());
        record.extend(frame.sweep.to_le_bytes());
        record.extend(frame.box_length.to_le_bytes());
        for pose in &frame.poses {
            let (p, q) = (pose.position, pose.orientation.quaternion());
            for value in [p.x, p.y, p.z, q.w, q.i, q.j, q.k] {
                record.extend(value.to_le_bytes());
            }
        }
        Ok(())
    }

    pub fn into_inner(self) -> W {
        self.sink
    }

    /// What has been written so far, e.g. to offer a download mid-run.
    pub fn sink(&self) -> &W {
        &self.sink
    }

    /// Bytes each `append` adds, for callers enforcing a size cap.
    pub fn record_bytes(&self) -> usize {
        record_size(self.n_bodies)
    }
}

/// Streams frames one at a time, so trajectories larger than memory work.
/// Iteration stops at a trailing partial record, as left by a stopped run.
pub struct TrajectoryReader<R: Read> {
    header: TrajectoryHeader,
    source: R,
    record: Vec<u8>,
}

impl<R: Read> TrajectoryReader<R> {
    pub fn new(mut source: R) -> Result<Self> {
        let header = read_header(&mut source)?;
        let record = vec![0u8; record_size(header.n_bodies)];
        Ok(Self {
            header,
            source,
            record,
        })
    }

    pub fn header(&self) -> &TrajectoryHeader {
        &self.header
    }
}

impl<R: Read> Iterator for TrajectoryReader<R> {
    type Item = Result<Frame>;

    fn next(&mut self) -> Option<Self::Item> {
        match self.source.read_exact(&mut self.record) {
            Ok(()) => Some(Ok(decode_record(&self.record, self.header.n_bodies))),
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => None,
            Err(e) => Some(Err(e.into())),
        }
    }
}

fn read_header(source: &mut impl Read) -> Result<TrajectoryHeader> {
    let mut magic = [0u8; 12];
    source.read_exact(&mut magic)?;
    ensure!(&magic == MAGIC, "not a duello trajectory");
    let found = read_u32(source)?;
    ensure!(
        (FORMAT_VERSION..=DYNAMIC_FORMAT_VERSION).contains(&found),
        "trajectory format version {found} is not supported (expected {FORMAT_VERSION} or {DYNAMIC_FORMAT_VERSION})"
    );
    let length = read_u32(source)?;
    ensure!(length <= MAX_HEADER_BYTES, "trajectory header too large");
    let mut json = vec![0u8; length as usize];
    source.read_exact(&mut json)?;
    let header: TrajectoryHeader = serde_json::from_slice(&json)?;
    ensure!(
        version(&header) == found,
        "trajectory version {found} doesn't match its header"
    );
    ensure!(
        header.n_bodies <= MAX_BODIES,
        "implausible body count {}",
        header.n_bodies
    );
    Ok(header)
}

fn read_u32(source: &mut impl Read) -> Result<u32> {
    let mut bytes = [0u8; 4];
    source.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn decode_record(record: &[u8], n_bodies: usize) -> Frame {
    let f64_at = |offset: usize| f64::from_le_bytes(record[offset..offset + 8].try_into().unwrap());
    let pose = |body: usize| {
        let v = |k: usize| f64_at(20 + 56 * body + 8 * k);
        Pose {
            position: Vector3::new(v(0), v(1), v(2)),
            orientation: UnitQuaternion::new_unchecked(Quaternion::new(v(3), v(4), v(5), v(6))),
        }
    };
    Frame {
        copy: u32::from_le_bytes(record[0..4].try_into().unwrap()) as usize,
        sweep: u64::from_le_bytes(record[4..12].try_into().unwrap()),
        box_length: f64_at(12),
        poses: (0..n_bodies).map(pose).collect(),
    }
}

/// Lab-frame bead positions of one body: R + q·r for each reference bead.
pub fn expand(reference: &CgBody, pose: &Pose) -> Vec<Vector3> {
    reference
        .positions
        .iter()
        .map(|&r| pose.apply(r.into()))
        .collect()
}

pub struct XtcSummary {
    pub frames: usize,
    /// First written frame as XYZ (Å); viewers need it as topology.
    pub topology_xyz: String,
}

/// Expand a trajectory into bead coordinates as XTC (nm), for tools such as
/// pripps, VMD or MDAnalysis. Copies are independent runs, so viewing
/// needs `copy` set; scattering may average over all.
pub fn to_xtc(trajectory: impl Read, xtc: impl Write, copy: Option<usize>) -> Result<XtcSummary> {
    let reader = TrajectoryReader::new(trajectory)?;
    let reference = reader.header().reference.clone();
    let sweep_time = reader.header().dynamics.as_ref().map(|d| d.time_step);
    let mut writer = molly::XTCWriter::new(xtc);
    let mut topology_xyz = None;
    let mut frames = 0;
    for frame in reader {
        let frame = frame?;
        if copy.is_some_and(|c| c != frame.copy) {
            continue;
        }
        let beads: Vec<Vector3> = frame
            .poses
            .iter()
            .flat_map(|p| expand(&reference, p))
            .collect();
        topology_xyz.get_or_insert_with(|| xyz(&reference.kinds, &beads));
        writer.write_frame(&xtc_frame(&frame, &beads, sweep_time))?;
        frames += 1;
    }
    let topology_xyz = topology_xyz.ok_or_else(|| anyhow::anyhow!("no frames to expand"))?;
    Ok(XtcSummary {
        frames,
        topology_xyz,
    })
}

/// Gromacs default, i.e. 0.001 nm coordinate resolution.
pub(crate) const XTC_PRECISION: f32 = 1000.0;

/// XTC box vectors (nm) of a cubic box given in Å.
pub(crate) fn cubic_boxvec(side: f64) -> [f32; 9] {
    let side = (side * ANGSTROM_TO_NM) as f32;
    [side, 0.0, 0.0, 0.0, side, 0.0, 0.0, 0.0, side]
}

/// Time is the sweep, or for dynamic runs (`sweep_time` in ns) the
/// proposal-clock time in ps, as XTC readers expect.
fn xtc_frame(frame: &Frame, beads: &[Vector3], sweep_time: Option<f64>) -> molly::Frame {
    let time = sweep_time.map_or(frame.sweep as f64, |dt| frame.sweep as f64 * dt * 1000.0);
    molly::Frame {
        step: frame.sweep as u32,
        time: time as f32,
        boxvec: cubic_boxvec(frame.box_length),
        precision: XTC_PRECISION,
        positions: beads
            .iter()
            .flat_map(|p| [p.x, p.y, p.z].map(|x| (x * ANGSTROM_TO_NM) as f32))
            .collect(),
    }
}

/// Kinds repeat per body, as all bodies are the reference species.
fn xyz(kinds: &[String], beads: &[Vector3]) -> String {
    crate::archive::xyz_string(
        beads.len(),
        kinds
            .iter()
            .cycle()
            .zip(beads.iter().map(|p| [p.x, p.y, p.z])),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(n_bodies: usize) -> TrajectoryHeader {
        TrajectoryHeader {
            n_bodies,
            protein_molarity: 0.005,
            sweeps_per_frame: 700,
            equilibration_sweeps: 5000,
            equilibrated: true,
            reference: CgBody {
                positions: vec![[1.0, 0.0, 0.0]],
                masses: vec![110.0],
                charges: vec![1.0],
                radii: vec![3.0],
                kinds: vec!["LYS".into()],
                multipole: None,
            },
            translation: None,
            rotation: None,
            dynamics: None,
            settings: ScanSettings {
                ph: 7.0,
                model: "calvados3".into(),
                single_bead: true,
                rmin: 20.0,
                rmin_auto: false,
                rmax: 60.0,
                dr: 0.5,
                ionic_strength: 0.05,
                temperature: 298.15,
                max_ndiv: 2,
                gradient_threshold: 0.5,
                grid_size: 200,
                homo_dimer: true,
                subdivision: Default::default(),
                coulomb_cutoff: None,
            },
        }
    }

    /// 0.1 and 404.98 are not exact in f32, so the round trip shows the
    /// sampler's f64 state survives unchanged.
    fn frame(copy: usize, sweep: u64) -> Frame {
        let pose = |x: f64| Pose {
            position: Vector3::new(x, 0.1, 100.25),
            orientation: UnitQuaternion::from_euler_angles(0.1, -0.7, 2.3),
        };
        Frame {
            copy,
            sweep,
            box_length: 404.98,
            poses: vec![pose(1.0), pose(-3.75)],
        }
    }

    fn write(frames: &[Frame]) -> Vec<u8> {
        let mut writer = TrajectoryWriter::new(&header(2), Vec::new()).unwrap();
        frames.iter().for_each(|f| writer.append(f).unwrap());
        writer.into_inner()
    }

    fn read_all(bytes: &[u8]) -> (TrajectoryHeader, Vec<Frame>) {
        let reader = TrajectoryReader::new(bytes).unwrap();
        let header = reader.header().clone();
        (header, reader.collect::<Result<_>>().unwrap())
    }

    #[test]
    fn round_trip_is_exact() {
        let frames = [frame(0, 700), frame(3, 1400)];
        let (restored_header, restored) = read_all(&write(&frames));
        assert_eq!(restored_header, header(2));
        assert_eq!(restored, frames);
    }

    /// Written field by field from the documented layout, independently of
    /// the writer, so it pins the format that external readers rely on.
    fn golden_bytes() -> Vec<u8> {
        golden_bytes_with("ionic_strength")
    }

    /// `salt_key` names the ionic strength; older headers call it `molarity`.
    fn golden_bytes_with(salt_key: &str) -> Vec<u8> {
        let json = format!(
            r#"{{"n_bodies":1,"protein_molarity":0.005,
            "sweeps_per_frame":700,"equilibration_sweeps":5000,"equilibrated":true,
            "reference":{{"positions":[[1.0,0.0,0.0]],"masses":[110.0],"charges":[1.0],
            "radii":[3.0],"kinds":["LYS"]}},
            "settings":{{"ph":7.0,"model":"calvados3","single_bead":true,"rmin":20.0,
            "rmax":60.0,"dr":0.5,"{salt_key}":0.05,"temperature":298.15,"max_ndiv":2,
            "gradient_threshold":0.5,"cutoff":30.0,"grid_size":200,"homo_dimer":true}}}}"#
        );
        let mut bytes = b"DUELLO-TRAJ\0".to_vec();
        bytes.extend(1u32.to_le_bytes());
        bytes.extend((json.len() as u32).to_le_bytes());
        bytes.extend(json.as_bytes());
        bytes.extend(2u32.to_le_bytes()); // copy
        bytes.extend(1400u64.to_le_bytes()); // sweep
        bytes.extend(50.0f64.to_le_bytes()); // box
        for value in [1.0f64, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0] {
            bytes.extend(value.to_le_bytes()); // x y z qw qx qy qz
        }
        bytes
    }

    #[test]
    fn golden_bytes_decode() {
        let (restored_header, frames) = read_all(&golden_bytes());
        assert_eq!(restored_header, header(1));
        let frame = &frames[0];
        assert_eq!((frame.copy, frame.sweep, frame.box_length), (2, 1400, 50.0));
        assert_eq!(frame.poses[0].position, Vector3::new(1.0, 2.0, 3.0));
        // qz = 1: a half turn about z.
        let half_turn = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), std::f64::consts::PI);
        assert!(frame.poses[0].orientation.angle_to(&half_turn) < 1e-12);
    }

    #[test]
    fn headers_naming_the_ionic_strength_molarity_still_read() {
        let (restored_header, _) = read_all(&golden_bytes_with("molarity"));
        assert_eq!(restored_header.settings.ionic_strength, 0.05);
    }

    /// A run stopped mid-write leaves a partial record; earlier frames survive.
    #[test]
    fn trailing_partial_record_is_ignored() {
        let mut bytes = write(&[frame(0, 700), frame(0, 1400)]);
        bytes.truncate(bytes.len() - 5);
        assert_eq!(read_all(&bytes).1, [frame(0, 700)]);
    }

    #[test]
    fn foreign_file_is_rejected() {
        assert!(TrajectoryReader::new(b"DUELLO-SCAN\0\x01\0\0\0".as_slice()).is_err());
    }

    /// The header is untrusted: a huge count must not overflow the record size.
    #[test]
    fn implausible_body_count_is_rejected() {
        let mut huge = header(1);
        huge.n_bodies = usize::MAX / 2;
        let json = serde_json::to_vec(&huge).unwrap();
        let mut file = b"DUELLO-TRAJ\0".to_vec();
        file.extend(1u32.to_le_bytes());
        file.extend((json.len() as u32).to_le_bytes());
        file.extend(json);
        assert!(TrajectoryReader::new(file.as_slice()).is_err());
    }

    /// Fails on the first record write, then would accept anything.
    struct FailOnce {
        bytes: Vec<u8>,
        failed: bool,
    }

    impl Write for FailOnce {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let header_written = self.bytes.len() > 20;
            if header_written && !self.failed {
                self.failed = true;
                return Err(std::io::Error::other("disk full"));
            }
            self.bytes.extend(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// After a failed write a later record would land misaligned.
    #[test]
    fn writer_refuses_to_continue_after_a_failed_write() {
        let sink = FailOnce {
            bytes: Vec::new(),
            failed: false,
        };
        let mut writer = TrajectoryWriter::new(&header(2), sink).unwrap();
        assert!(writer.append(&frame(0, 700)).is_err());
        assert!(writer.append(&frame(0, 1400)).is_err());
    }

    /// Unrotated, beads only shift: (1, 0, 0) on a body at (1, 2, 3) is at (2, 2, 3).
    #[test]
    fn unrotated_beads_shift_with_the_body() {
        let pose = Pose {
            position: Vector3::new(1.0, 2.0, 3.0),
            orientation: UnitQuaternion::identity(),
        };
        let beads = expand(&header(1).reference, &pose);
        assert_eq!(beads[0], Vector3::new(2.0, 2.0, 3.0));
    }

    /// Bead at r = (1, 0, 0) on a body at (10, 0, 0) turned 90° about z sits
    /// at (10, 1, 0).
    #[test]
    fn expanded_beads_follow_the_pose() {
        let pose = Pose {
            position: Vector3::new(10.0, 0.0, 0.0),
            orientation: UnitQuaternion::from_axis_angle(
                &Vector3::z_axis(),
                std::f64::consts::FRAC_PI_2,
            ),
        };
        let beads = expand(&header(1).reference, &pose);
        approx::assert_relative_eq!(beads[0], Vector3::new(10.0, 1.0, 0.0), epsilon = 1e-12);
    }

    fn dynamic_header() -> DynamicHeader {
        DynamicHeader {
            time_step: 0.03,
            d_t: 10.98,
            d_r: 0.02,
            viscosity: Some(0.89e-3),
            model: "given".into(),
            precision: "F16".into(),
        }
    }

    /// Unwrapped positions may lie far outside the box; they come back
    /// exactly, with the dynamics header (I9).
    #[test]
    fn dynamic_round_trip_is_exact() {
        let header = TrajectoryHeader {
            dynamics: Some(dynamic_header()),
            equilibrated: false,
            ..header(2)
        };
        let mut far = frame(1, 13);
        far.poses[0].position.x = -3.5 * far.box_length;
        let mut writer = TrajectoryWriter::new(&header, Vec::new()).unwrap();
        writer.append(&far).unwrap();
        let bytes = writer.into_inner();
        assert_eq!(&bytes[12..16], &2u32.to_le_bytes());
        let (restored_header, restored) = read_all(&bytes);
        assert_eq!(restored_header, header);
        assert_eq!(restored, [far]);
    }

    /// Equilibrium runs keep writing v1, with no trace of dynamics.
    #[test]
    fn equilibrium_runs_still_write_version_one() {
        let bytes = write(&[frame(0, 700)]);
        assert_eq!(&bytes[12..16], &1u32.to_le_bytes());
        assert!(!String::from_utf8_lossy(&bytes).contains("dynamics"));
    }

    /// A v2 file built from the documented layout, as `golden_bytes`.
    fn dynamic_golden_bytes() -> Vec<u8> {
        let v1 = golden_bytes();
        let length = u32::from_le_bytes(v1[16..20].try_into().unwrap()) as usize;
        let json = std::str::from_utf8(&v1[20..20 + length]).unwrap();
        let json = format!(
            r#"{},"dynamics":{{"time_step":0.03,"d_t":10.98,"d_r":0.02,
            "viscosity":0.00089,"model":"given","precision":"F16"}}}}"#,
            json.trim_end().strip_suffix('}').unwrap()
        );
        let mut bytes = b"DUELLO-TRAJ\0".to_vec();
        bytes.extend(2u32.to_le_bytes());
        bytes.extend((json.len() as u32).to_le_bytes());
        bytes.extend(json.as_bytes());
        bytes.extend(&v1[20 + length..]);
        bytes
    }

    #[test]
    fn dynamic_golden_bytes_decode() {
        let (restored_header, frames) = read_all(&dynamic_golden_bytes());
        assert_eq!(restored_header.dynamics, Some(dynamic_header()));
        assert_eq!((frames[0].copy, frames[0].sweep), (2, 1400));
    }

    /// XTC times: sweeps for equilibrium runs, proposal-clock ps for
    /// dynamic ones (sweep 1400 × 0.03 ns = 42 000 ps).
    #[test]
    fn xtc_time_is_in_picoseconds_only_for_dynamics() {
        let time = |bytes: &[u8]| {
            let mut xtc = Vec::new();
            to_xtc(bytes, &mut xtc, None).unwrap();
            xtc_frames(&xtc)[0].time
        };
        assert_eq!(time(&golden_bytes()), 1400.0);
        assert_eq!(time(&dynamic_golden_bytes()), 42_000.0);
    }

    fn python_reader(bytes: &[u8]) -> Option<String> {
        let script = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/scripts/read_nbody_trajectory.py"
        );
        let path = std::env::temp_dir().join(format!(
            "duello_golden_{}_{}.traj",
            std::process::id(),
            bytes.len()
        ));
        std::fs::write(&path, bytes).unwrap();
        let output = std::process::Command::new("python3")
            .arg("-I")
            .arg(script)
            .arg(&path)
            .output();
        std::fs::remove_file(&path).ok();
        let Ok(output) = output else {
            eprintln!("python3 not found; skipping");
            return None;
        };
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        Some(String::from_utf8(output.stdout).unwrap().trim().to_string())
    }

    #[test]
    fn python_reader_decodes_dynamic_trajectories() {
        let Some(stdout) = python_reader(&dynamic_golden_bytes()) else {
            return;
        };
        assert_eq!(
            stdout,
            "frames=1 bodies=1 copy=2 sweep=1400 box=50.0 first=1.0,2.0,3.0,0.0,0.0,0.0,1.0 time_ps=42000.0"
        );
    }

    /// The documented Python reader must agree with the Rust one.
    #[test]
    fn python_reader_decodes_the_golden_bytes() {
        let Some(stdout) = python_reader(&golden_bytes()) else {
            return;
        };
        assert_eq!(
            stdout,
            "frames=1 bodies=1 copy=2 sweep=1400 box=50.0 first=1.0,2.0,3.0,0.0,0.0,0.0,1.0"
        );
    }

    /// One body at (1, 2, 3) Å turned 90° about z, the other unturned at
    /// the origin; the reference bead sits at (1, 0, 0) Å.
    fn turned_frame(copy: usize, sweep: u64) -> Frame {
        let turn = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), std::f64::consts::FRAC_PI_2);
        Frame {
            copy,
            sweep,
            box_length: 50.0,
            poses: vec![
                Pose {
                    position: Vector3::new(1.0, 2.0, 3.0),
                    orientation: turn,
                },
                Pose {
                    position: Vector3::zeros(),
                    orientation: UnitQuaternion::identity(),
                },
            ],
        }
    }

    fn xtc_frames(xtc: &[u8]) -> Vec<molly::Frame> {
        molly::XTCReader::new(xtc).read_all_frames().unwrap().into()
    }

    #[test]
    fn xtc_holds_lab_frame_beads_in_nm() {
        let mut xtc = Vec::new();
        to_xtc(&write(&[turned_frame(0, 700)])[..], &mut xtc, None).unwrap();
        let frames = xtc_frames(&xtc);
        assert_eq!(frames.len(), 1);
        let p = &frames[0].positions;
        let expected = [0.1, 0.3, 0.3, 0.1, 0.0, 0.0];
        assert_eq!(p.len(), expected.len());
        p.iter()
            .zip(expected)
            .for_each(|(&got, want)| assert!((got - want).abs() < 1e-3, "{p:?}"));
        assert!((frames[0].boxvec[0] - 5.0).abs() < 1e-4);
        assert_eq!(frames[0].step, 700);
    }

    #[test]
    fn xtc_keeps_only_the_chosen_copy() {
        let frames = [turned_frame(0, 1), turned_frame(1, 1), turned_frame(0, 2)];
        let mut xtc = Vec::new();
        let summary = to_xtc(&write(&frames)[..], &mut xtc, Some(0)).unwrap();
        assert_eq!(summary.frames, 2);
        assert_eq!(xtc_frames(&xtc).len(), 2);
    }

    /// VMD and MDAnalysis need a structure with matching atom count.
    #[test]
    fn xtc_comes_with_a_matching_topology() {
        let mut xtc = Vec::new();
        let summary = to_xtc(&write(&[turned_frame(0, 1)])[..], &mut xtc, None).unwrap();
        assert_eq!(
            summary.topology_xyz,
            "2\nGenerated by Duello\nLYS 1.000 3.000 3.000\nLYS 1.000 0.000 0.000\n"
        );
    }

    #[test]
    fn xtc_of_no_frames_is_an_error() {
        let mut xtc = Vec::new();
        assert!(to_xtc(&write(&[turned_frame(1, 1)])[..], &mut xtc, Some(0)).is_err());
    }
}
