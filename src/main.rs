// Copyright 2024 Mikael Lund
//
// Licensed under the Apache license, version 2.0 (the "license");
// you may not use this file except in compliance with the license.
// You may obtain a copy of the license at
//
//     http://www.apache.org/licenses/license-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the license is distributed on an "as is" basis,
// without warranties or conditions of any kind, either express or implied.
// See the license for the specific language governing permissions and
// limitations under the license.

mod contact_args;
mod modes_cmd;
mod nbody_cmd;

use anyhow::{anyhow, bail, Context, Result};
use cgkitten::{residue::PkaOverrides, CgSystem};
use clap::{Parser, Subcommand};
use duello::{
    backend::{
        self,
        grid::{GridBackend, GridSpec, DEFAULT_ENERGY_CAP, DEFAULT_GRID_SPACING},
        GpuBackend, SimdBackend,
    },
    energy::{self, CoulombParams, SplinedPotentials},
    icoscan, report,
    structure::{pqr_write_atom, Structure},
    system::{CgOptions, PairSpec, PairSystem, Source},
    Adaptive3DBuilder, IcoTable2D, Sample, SphericalCoord, UnitQuaternion, Vector3,
};
use faunus::interatomic::coulomb::{pairwise::Plain, permittivity, DebyeLength, Medium, Salt};
use faunus::interatomic::twobody::{GridTrim, GridType, SplineConfig};
use faunus::topology::{FindByName, Topology};
use itertools::Itertools;
use std::process::ExitCode;
use std::{f64::consts::PI, fs::File, io::Write, ops::Neg, path::PathBuf};
extern crate pretty_env_logger;
#[macro_use]
extern crate log;
use iter_num_tools::arange;
use rand::Rng;

/// Coarse-graining policy for PDB/CIF input
#[derive(Clone, clap::ValueEnum)]
enum CgPolicy {
    Single,
    Multi,
}

/// Coarse-graining options, shared by the commands that accept PDB/CIF input
#[derive(clap::Args)]
#[command(next_help_heading = "Coarse-graining (PDB/CIF input only)")]
struct CgArgs {
    /// pH for coarse-graining
    #[arg(long, default_value = "7.0")]
    ph: f64,
    /// Force field model for coarse-graining
    #[arg(long, default_value = "calvados3")]
    model: String,
    /// Coarse-graining policy: "single" or "multi"
    #[arg(long, default_value = "single")]
    cg: CgPolicy,
    /// Hydrophobic scaling, e.g. "lambda:1.2" or "epsilon:0.8"
    #[arg(long)]
    scale_hydrophobic: Option<String>,
    /// Include only these chain IDs. Repeat for multiple: --chain A --chain B
    #[arg(long)]
    chain: Vec<String>,
    /// Override a pKa value (side-chain name, NTR or CTR).
    /// Repeatable: --pka HIS=6.0 --pka CTR=3.1
    #[arg(long, value_name = "NAME=PKA", value_parser = parse_pka)]
    pka: Vec<(String, f64)>,
}

impl CgArgs {
    fn options(&self) -> Result<CgOptions> {
        let scale_hydrophobic = self
            .scale_hydrophobic
            .as_deref()
            .map(|s| {
                s.parse()
                    .map_err(|e| anyhow!("invalid --scale-hydrophobic value: {e}"))
            })
            .transpose()?
            .unwrap_or_default();
        let mut pka = PkaOverrides::default();
        for (name, value) in &self.pka {
            pka.insert(name, *value).map_err(anyhow::Error::msg)?;
        }
        Ok(CgOptions {
            ph: self.ph,
            model: self.model.clone(),
            single_bead: matches!(self.cg, CgPolicy::Single),
            scale_hydrophobic,
            pka,
        })
    }
}

/// Parse NAME=PKA, checking the name here so clap reports it with usage help.
/// Repeated names can only be caught once all values are collected, in `CgArgs::options`.
fn parse_pka(arg: &str) -> Result<(String, f64), String> {
    let (name, value) = arg
        .split_once('=')
        .ok_or_else(|| format!("expected NAME=PKA, got '{arg}'"))?;
    let value = value
        .trim()
        .parse()
        .map_err(|_| format!("invalid pKa value '{value}'"))?;
    PkaOverrides::default().insert(name, value)?;
    Ok((name.to_string(), value))
}

/// Spline grid type selection
#[derive(Clone, Copy, Debug, Default)]
pub enum SplineGrid {
    /// PowerLaw2 grid: denser at short range, uses 2 sqrts for index (default)
    #[default]
    Powerlaw2,
    /// InverseRsq grid: denser at short range, uses only division for index
    InvR2,
}

impl From<SplineGrid> for GridType {
    fn from(grid: SplineGrid) -> Self {
        match grid {
            SplineGrid::Powerlaw2 => Self::PowerLaw2,
            SplineGrid::InvR2 => Self::InverseRsq,
        }
    }
}

/// Grid interpolation options parsed from "type=X,size=Y" format
#[derive(Clone, Copy, Debug)]
pub struct GridOptions {
    pub grid_type: SplineGrid,
    pub size: usize,
    /// If set, cap |U(r_min)| to reduce f32 precision loss on GPU/SIMD. Tables
    /// then start where |U| = cap, and pairs inside them count as overlaps.
    pub energy_cap: Option<f64>,
}

impl Default for GridOptions {
    fn default() -> Self {
        Self {
            grid_type: SplineGrid::Powerlaw2,
            size: 200,
            energy_cap: None,
        }
    }
}

impl std::str::FromStr for GridOptions {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let mut opts = Self::default();
        for part in s.split(',') {
            let (key, value) = part
                .split_once('=')
                .ok_or_else(|| format!("expected key=value, got '{part}'"))?;
            match key.trim() {
                "type" => {
                    opts.grid_type = match value.trim().to_lowercase().as_str() {
                        "powerlaw2" => SplineGrid::Powerlaw2,
                        "invr2" | "inversersq" => SplineGrid::InvR2,
                        _ => return Err(format!("unknown grid type '{value}'")),
                    };
                }
                "size" => {
                    opts.size = value
                        .trim()
                        .parse()
                        .map_err(|_| format!("invalid size '{value}'"))?;
                }
                "energy_cap" => {
                    let v = value.trim();
                    opts.energy_cap = match v.to_lowercase().as_str() {
                        "none" | "off" | "false" => None,
                        _ => Some(v.parse().map_err(|_| format!("invalid energy_cap '{v}'"))?),
                    };
                }
                _ => return Err(format!("unknown option '{key}'")),
            }
        }
        Ok(opts)
    }
}

/// Compute backend selection
#[derive(Clone, Copy, Debug, Default, clap::ValueEnum)]
pub enum Backend {
    /// Auto-detect: grid if a GPU is available, otherwise SIMD
    #[default]
    Auto,
    /// Reference backend using exact (non-splined) pair potentials
    Reference,
    /// GPU backend using wgpu compute shaders
    Gpu,
    /// SIMD backend (AVX2 on x86_64, NEON on aarch64)
    Simd,
    /// GPU with precomputed short-range maps: several times faster, B₂ within
    /// a few percent at the default --grid-spacing
    Grid,
}

/// Angular subdivision/lookup scheme for the icosphere meshes.
#[derive(Clone, Copy, Debug, Default, clap::ValueEnum)]
pub enum LocatorArg {
    /// Geodesic icosphere (near-uniform vertices), located by spatial search.
    #[default]
    Geodesic,
    /// Regular planar lattice, located in closed form (no search).
    Lattice,
}

impl From<LocatorArg> for icotable::Subdivision {
    fn from(arg: LocatorArg) -> Self {
        match arg {
            LocatorArg::Geodesic => icotable::Subdivision::Geodesic,
            LocatorArg::Lattice => icotable::Subdivision::Lattice,
        }
    }
}

#[derive(Parser)]
#[command(version, about, long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    Dipole {
        /// Path to first XYZ file
        #[arg(short = 'o', long)]
        output: PathBuf,
        /// Dipole moment strength
        #[arg(short = 'm')]
        mu: f64,
        /// Angular resolution in radians
        #[arg(short = 'r', long, default_value = "0.1")]
        resolution: f64,
        /// Minimum mass center distance
        #[arg(long)]
        rmin: f64,
        /// Maximum mass center distance
        #[arg(long)]
        rmax: f64,
        /// Mass center distance step
        #[arg(long)]
        dr: f64,
    },

    Potential {
        /// Path to first XYZ file
        #[arg(short = '1', long)]
        mol1: PathBuf,
        /// Angular resolution in radians
        #[arg(short = 'r', long, default_value = "0.1")]
        resolution: f64,
        /// Radius around center of mass to scan to calc. potentil (angstroms)
        #[arg(long)]
        radius: f64,
        /// YAML file with atom definitions (names, charges, etc.)
        #[arg(short = 'p', long = "top")]
        topology: PathBuf,
        /// Ionic strength (mol/L) setting the Debye length for titration, the
        /// pair energy and the HSY reference; estimate it yourself, e.g. from free salt.
        #[arg(short = 'M', long, visible_alias = "molarity", default_value = "0.1")]
        ionic_strength: f64,
        /// Temperature in K
        #[arg(short = 'T', long, default_value = "298.15")]
        temperature: f64,
    },

    /// Scan angles and tabulate energy between a rigid body and a single atom
    AtomScan {
        /// Path to structure file (XYZ, PDB, or mmCIF)
        #[arg(short = '1', long)]
        mol1: PathBuf,
        /// Name of atom type to scan (looked up in topology)
        #[arg(long)]
        atom: String,
        /// Max icosphere subdivision level (0=12, 1=42, 2=92, 3=162 vertices)
        #[arg(long, default_value = "3")]
        max_ndiv: usize,
        /// Boltzmann-weight gradient threshold for adaptive resolution (1/rad)
        #[arg(long, default_value = "0.5")]
        gradient_threshold: f64,
        /// Angular lookup scheme: geodesic (search) or lattice (closed-form)
        #[arg(long, value_enum, default_value = "geodesic")]
        locator: LocatorArg,
        /// Minimum mass center distance
        #[arg(long)]
        rmin: f64,
        /// Maximum mass center distance
        #[arg(long)]
        rmax: f64,
        /// Mass center distance step
        #[arg(long)]
        dr: f64,
        /// YAML file with atom definitions (required for XYZ input, generated for PDB/CIF; inputs must not mix the two)
        #[arg(short = 'a', long = "top")]
        topology: Option<PathBuf>,
        /// Ionic strength (mol/L) setting the Debye length for titration, the
        /// pair energy and the HSY reference; estimate it yourself, e.g. from free salt.
        #[arg(short = 'M', long, visible_alias = "molarity", default_value = "0.1")]
        ionic_strength: f64,
        /// Temperature in K
        #[arg(short = 'T', long, default_value = "298.15")]
        temperature: f64,
        /// Output binary table path (.gz suffix enables gzip compression)
        #[arg(short = 'o', long, default_value = "atom_table.bin.gz")]
        output: PathBuf,
        /// Output file for PMF
        #[arg(long = "pmf", default_value = "pmf.dat")]
        pmf_file: PathBuf,
        #[command(flatten)]
        cg: CgArgs,
        /// Validate the input and stop before scanning (dry run; writes no files)
        #[arg(long)]
        check: bool,
    },

    /// Scan angles and tabulate energy between two rigid bodies
    Scan {
        /// Path to first structure file (XYZ, PDB, or mmCIF)
        #[arg(short = '1', long)]
        mol1: PathBuf,
        /// Path to second structure file (XYZ, PDB, or mmCIF)
        #[arg(short = '2', long)]
        mol2: PathBuf,
        /// Minimum mass center distance; by default where every orientation overlaps
        #[arg(long)]
        rmin: Option<f64>,
        /// Maximum mass center distance
        #[arg(long)]
        rmax: f64,
        /// Mass center distance step
        #[arg(long)]
        dr: f64,
        /// YAML file with atom definitions (required for XYZ input, generated for PDB/CIF; inputs must not mix the two)
        #[arg(short = 'a', long = "top")]
        topology: Option<PathBuf>,
        /// Ionic strength (mol/L) setting the Debye length for titration, the
        /// pair energy and the HSY reference; estimate it yourself, e.g. from free salt.
        #[arg(short = 'M', long, visible_alias = "molarity", default_value = "0.1")]
        ionic_strength: f64,
        /// Temperature in K
        #[arg(short = 'T', long, default_value = "298.15")]
        temperature: f64,
        /// Optionally use fixed dielectric constant
        #[arg(long)]
        fixed_dielectric: Option<f64>,
        /// Output file for PMF
        #[arg(long = "pmf", default_value = "pmf.dat")]
        pmf_file: PathBuf,
        /// Save binary 6D table for Faunus lookup (.gz suffix enables gzip compression)
        #[arg(long)]
        savetable: Option<PathBuf>,
        /// Save a self-contained session (.duello.zip: table, CG bodies, PMF and
        /// readable extracts) for duello-web or `duello nbody --scan`
        #[arg(long)]
        savescan: Option<PathBuf>,
        /// Export every table pose to an XTC trajectory, with energies and pose
        /// indices in a companion .energy.csv.gz and atom names in a .xyz
        #[arg(long)]
        xtcfile: Option<PathBuf>,
        /// Max icosphere subdivision level (0=12, 1=42, 2=92, 3=162 vertices)
        #[arg(long, default_value = "3")]
        max_ndiv: usize,
        /// Boltzmann-weight gradient threshold for adaptive resolution (1/rad)
        #[arg(long, default_value = "0.5")]
        gradient_threshold: f64,
        /// Angular lookup scheme: geodesic (search) or lattice (closed-form)
        #[arg(long, value_enum, default_value = "geodesic")]
        locator: LocatorArg,
        /// Compute backend
        #[arg(long, value_enum, default_value = "auto")]
        backend: Backend,
        /// Spline grid: type=powerlaw2|invr2,size=N,energy_cap=none|kJ/mol.
        /// Each pair is tabulated over its own range from the topology.
        #[arg(long, default_value = "type=powerlaw2,size=200,energy_cap=none")]
        grid: GridOptions,
        /// Map node spacing of the grid backend (used by `auto` on a GPU), in
        /// angstroms; its error scales as the square. Ignored by gpu/simd/reference
        #[arg(long, default_value_t = DEFAULT_GRID_SPACING)]
        grid_spacing: f64,
        /// Cap on large repulsive energies of the grid backend (kJ/mol); keep the
        /// default unless changing it leaves your results unchanged
        #[arg(long, default_value_t = DEFAULT_ENERGY_CAP)]
        grid_cap: f64,
        /// Truncate Yukawa at this distance (angstroms), shifted to vanish there,
        /// to match a cutoff simulation
        #[arg(long)]
        coulomb_cutoff: Option<f64>,
        /// Also tabulate cosolute contact areas per pose, in a second pass, so
        /// duello-web and `nbody` can add −ε·C₃·A (needs --savescan)
        #[arg(long)]
        contact: bool,
        /// Beads carrying the contact term; atom-kind keywords only
        #[arg(long, default_value = "hydrophobic", requires = "contact")]
        contact_selection: String,
        /// Probe radius for the contact tessellation (angstroms)
        #[arg(long, default_value_t = 1.4, requires = "contact")]
        contact_probe: f64,
        /// Finest icosphere level the contact areas are evaluated on; finer
        /// scan meshes interpolate from it. Each level up costs ~16× more
        #[arg(long, default_value_t = 2, requires = "contact")]
        contact_ndiv: usize,
        /// Skip contact areas of poses whose energy exceeds this (kT); raise it
        /// for a cosolute term of more than half this, which the scan warns of
        #[arg(long, default_value_t = 20.0, requires = "contact")]
        contact_skip_above: f64,
        #[command(flatten)]
        cg: CgArgs,
        /// Validate the input and stop before scanning (dry run; writes no files)
        #[arg(long)]
        check: bool,
    },

    /// Estimate rotational diffusion from a saved 6D energy table
    Diffusion {
        /// Path to saved Table6DAdaptive (.bin or .bin.gz)
        table: PathBuf,
        /// Temperature in K
        #[arg(short = 'T', long, default_value = "298.15")]
        temperature: f64,
        /// Output CSV file for diffusion results
        #[arg(short = 'o', long, default_value = "diffusion.csv")]
        output: PathBuf,
        /// Minimum molarity for cell-model concentration scan (mol/L)
        #[arg(long)]
        cmin: Option<f64>,
        /// Maximum molarity for cell-model concentration scan (mol/L)
        #[arg(long)]
        cmax: Option<f64>,
        /// Number of concentration points
        #[arg(long, default_value = "20")]
        cn: usize,
        /// Output CSV for cell-model D(c) results
        #[arg(long, default_value = "cell_diffusion.csv")]
        cell_output: PathBuf,
        /// Export generator matrices as Matrix Market files for Python postprocessing
        #[arg(long)]
        export_matrices: Option<PathBuf>,
        /// Number of threads (0 = all cores)
        #[arg(short = 'j', long, default_value = "0")]
        threads: usize,
    },
    /// Metropolis MC of N rigid proteins from a homo-dimer scan; writes I(q),
    /// MC statistics and a pose trajectory
    Nbody(nbody_cmd::NBodyArgs),
    /// Expand an nbody trajectory to bead coordinates (XTC plus XYZ topology)
    NbodyExpand(nbody_cmd::ExpandArgs),
    /// Rank a saved scan's poses by their B₂ contribution, grouped into
    /// binding modes; writes a table, CG poses and all-atom models
    Modes(modes_cmd::ModesArgs),
}

/// Mirrors faunus `--check`, so scripts can validate inputs cheaply.
fn input_ok() -> Result<()> {
    info!("✓ input valid (dry run — no scan performed)");
    Ok(())
}

/// Keep coarse-grained input as `{stem}.xyz` per molecule plus one shared
/// `{stem}_topology.yaml` (named after molecule 1), so the run can be reproduced from XYZ.
/// `inputs` are the molecules actually loaded, one per generated XYZ.
fn save_generated(inputs: &[&PathBuf], generated: Option<&CgSystem>) -> Result<()> {
    let Some(cg) = generated else {
        return Ok(());
    };
    let stems = inputs
        .iter()
        .map(|input| input.file_stem().map(|s| s.to_string_lossy()))
        .collect::<Option<Vec<_>>>()
        .context("input file has no stem")?;
    anyhow::ensure!(
        stems.iter().all_unique(),
        "inputs share the file name '{}'; rename one so their XYZ output doesn't collide",
        stems[0]
    );
    for (stem, xyz) in stems.iter().zip(&cg.xyz) {
        std::fs::write(format!("{stem}.xyz"), xyz)?;
    }
    let top = format!("{}_topology.yaml", stems[0]);
    std::fs::write(&top, &cg.topology)?;
    info!("Coarse-grained → {}.xyz + {top}", stems.join(".xyz, "));
    Ok(())
}

/// Archive contents for `--savescan`; see `ScanSettings` for what isn't recorded.
fn save_scan_request(
    cmd: &Commands,
    path: PathBuf,
    (rmin, rmin_auto): (f64, bool),
    homo_dimer: bool,
    generated: Option<&cgkitten::CgSystem>,
    multipoles: [Option<duello::archive::Multipole>; 2],
) -> Result<icoscan::SaveScan> {
    let Commands::Scan {
        rmax,
        dr,
        topology: top_file,
        ionic_strength,
        temperature,
        max_ndiv,
        gradient_threshold,
        grid,
        cg,
        locator,
        coulomb_cutoff,
        ..
    } = cmd
    else {
        bail!("Unknown command");
    };
    let cg = cg.options()?;
    // Without generated CG, a --top file defined the system, not cg.model.
    let model = match generated {
        Some(_) => cg.model,
        None => "custom topology".to_string(),
    };
    let settings = duello::archive::ScanSettings {
        ph: cg.ph,
        model,
        single_bead: cg.single_bead,
        rmin,
        rmin_auto,
        rmax: *rmax,
        dr: *dr,
        ionic_strength: *ionic_strength,
        temperature: *temperature,
        max_ndiv: *max_ndiv,
        gradient_threshold: *gradient_threshold,
        grid_size: grid.size,
        homo_dimer,
        subdivision: (*locator).into(),
        coulomb_cutoff: *coulomb_cutoff,
    };
    // A given --top file replaces CG generation, so it is the topology to keep.
    let topology_yaml = match (generated, top_file) {
        (Some(cg), _) => cg.topology.clone(),
        (None, Some(file)) => std::fs::read_to_string(file)?,
        (None, None) => String::new(),
    };
    Ok(icoscan::SaveScan {
        path,
        settings,
        topology_yaml,
        multipoles,
        contact: contact_settings(cmd),
    })
}

/// `Some` with `--contact`.
fn contact_settings(cmd: &Commands) -> Option<duello::contact::ContactSettings> {
    match cmd {
        Commands::Scan {
            contact: true,
            contact_selection,
            contact_probe,
            contact_ndiv,
            contact_skip_above,
            ..
        } => Some(duello::contact::ContactSettings {
            selection: contact_selection.clone(),
            probe_radius: *contact_probe,
            max_ndiv: *contact_ndiv,
            skip_above: *contact_skip_above,
        }),
        _ => None,
    }
}

/// Calculate energy of all two-body poses
fn do_scan(cmd: &Commands) -> Result<()> {
    let Commands::Scan {
        mol1,
        mol2,
        rmin,
        rmax,
        dr,
        topology: top_file,
        ionic_strength,
        temperature,
        fixed_dielectric,
        pmf_file,
        savetable,
        savescan,
        xtcfile,
        max_ndiv,
        gradient_threshold,
        locator,
        backend: backend_type,
        grid,
        grid_spacing,
        grid_cap,
        coulomb_cutoff,
        // Read by `contact_settings`.
        contact: _,
        contact_selection: _,
        contact_probe: _,
        contact_ndiv: _,
        contact_skip_above: _,
        cg,
        check,
    } = cmd
    else {
        bail!("Unknown command");
    };
    // Explicit ranges fail before coarse-graining, so `--check` catches them.
    anyhow::ensure!(
        rmin.is_none_or(|rmin| rmin < *rmax),
        "R_min ({:.1} Å) must be below R_max ({rmax:.1} Å)",
        rmin.unwrap_or_default()
    );

    // Canonical paths, so `x.cif` and `./x.cif` count as the same molecule.
    let canonical = |p: &PathBuf| std::fs::canonicalize(p).unwrap_or_else(|_| p.clone());
    let homo_dimer = canonical(mol1) == canonical(mol2);
    let loaded: &[&PathBuf] = if homo_dimer { &[mol1] } else { &[mol1, mol2] };
    if homo_dimer {
        info!("Homo-dimer detected (same input files); reusing single coarse-graining");
    }

    // Either use fixed dielectric constant or calculate it from the medium
    let medium = fixed_dielectric.map_or_else(
        || Medium::salt_water(*temperature, Salt::SodiumChloride, *ionic_strength),
        |dielectric_const| {
            Medium::new(
                *temperature,
                permittivity::Permittivity::Fixed(dielectric_const),
                Some((Salt::SodiumChloride, *ionic_strength)),
            )
        },
    );

    let PairSystem {
        ref_a,
        ref_b,
        topology,
        pair_matrix,
        generated,
        multipoles,
    } = PairSystem::load(PairSpec {
        a: Source::File(mol1),
        b: (!homo_dimer).then_some(Source::File(mol2)),
        top: top_file.as_deref(),
        chains: [&cg.chain, &cg.chain],
        cg: cg.options()?,
        medium: &medium,
    })?;
    let pair_matrix = pair_matrix.with_coulomb_cutoff(*coulomb_cutoff)?;
    let rmin_auto = rmin.is_none();
    let rmin = duello::steric::resolve_rmin(*rmin, [&ref_a, &ref_b], *dr, *rmax)?;

    info!("{medium}");
    info!(
        "Molecular net-charges:    [{:.2}e, {:.2}e]",
        ref_a.net_charge(),
        ref_b.net_charge(),
    );

    const ELECTRON_ANGSTROM_TO_DEBYE: f64 = 4.803_204_25;
    info! {
        "Molecular dipole moments: [{:.2} D, {:.2} D]",
        ref_a.dipole_moment().norm() * ELECTRON_ANGSTROM_TO_DEBYE,
        ref_b.dipole_moment().norm() * ELECTRON_ANGSTROM_TO_DEBYE,
    };

    info!(
        "Molecular masses (g/mol): [{:.2}, {:.2}]",
        ref_a.total_mass(),
        ref_b.total_mass(),
    );

    info!("COM range: [{rmin:.1}, {rmax:.1}) in {dr:.1} Å steps 🐾");

    let scan_config = icoscan::ScanConfig {
        params: icoscan::ScanParams {
            rmin,
            rmax: *rmax,
            dr: *dr,
            temperature: *temperature,
            charges: [ref_a.net_charge(), ref_b.net_charge()],
            dipole_moments: [ref_a.dipole_moment().norm(), ref_b.dipole_moment().norm()],
            kappa: medium.debye_length().map(|dl| 1.0 / dl),
            permittivity: medium.permittivity(),
            max_n_div: *max_ndiv,
            gradient_threshold: *gradient_threshold,
            subdivision: (*locator).into(),
            homo_dimer,
            reach: pair_matrix.reach(&ref_a, &ref_b),
        },
        pmf_file: pmf_file.clone(),
        save_table: savetable.clone(),
        trajectory: xtcfile.clone(),
        atom_kinds: topology.atomkinds().to_vec(),
        save_scan: savescan
            .clone()
            .map(|path| {
                save_scan_request(
                    cmd,
                    path,
                    (rmin, rmin_auto),
                    homo_dimer,
                    generated.as_ref(),
                    multipoles,
                )
            })
            .transpose()?,
    };
    icoscan::validate(&scan_config.params)?;
    // The contact pass runs after the scan, so its inputs are checked now.
    if let Some(settings) = contact_settings(cmd) {
        anyhow::ensure!(
            savescan.is_some(),
            "--contact stores its table in the session, so it needs --savescan"
        );
        let kinds = topology.atomkinds();
        duello::contact::ContactSurface::new(&ref_a, &ref_b, kinds, &settings)?;
    }
    if *check {
        return input_ok();
    }
    save_generated(loaded, generated.as_ref())?;

    if let Backend::Reference = backend_type {
        let backend = backend::cpu::CpuBackend::new(ref_a, ref_b, pair_matrix);
        return icoscan::do_icoscan(&scan_config, &backend);
    }
    info!("Split path: SR splines over each pair's range + analytical Coulomb");
    // Safe to cap: Coulomb is evaluated analytically, outside the splines.
    let spline_config = SplineConfig {
        n_points: grid.size,
        grid_type: grid.grid_type.into(),
        grid_trim: grid
            .energy_cap
            .map_or(GridTrim::NoTrim, |cap| GridTrim::RepulsiveDecay {
                energy_cap: cap,
            }),
        ..Default::default()
    };
    let splined = pair_matrix.create_sr_splines(spline_config)?;
    let split = SplitPath {
        ref_a,
        ref_b,
        splined: &splined,
        coulomb: pair_matrix.coulomb_params(),
        grid: GridSpec {
            spacing: *grid_spacing,
            energy_cap: *grid_cap,
        },
    };
    split.scan(&scan_config, *backend_type)
}

/// Inputs of the backends that spline short range and sum Yukawa exactly.
struct SplitPath<'a> {
    ref_a: Structure,
    ref_b: Structure,
    splined: &'a SplinedPotentials,
    coulomb: &'a CoulombParams,
    grid: GridSpec,
}

impl SplitPath<'_> {
    fn scan(self, config: &icoscan::ScanConfig, backend: Backend) -> Result<()> {
        let (a, b, splined, coulomb) = (self.ref_a, self.ref_b, self.splined, self.coulomb);
        match backend {
            Backend::Gpu => icoscan::do_icoscan(config, &GpuBackend::new(a, b, splined, coulomb)?),
            Backend::Simd => icoscan::do_icoscan(config, &SimdBackend::new(a, b, splined, coulomb)),
            Backend::Grid => {
                let grid = GridBackend::new(a, b, splined, coulomb, self.grid)?;
                icoscan::do_icoscan(config, &grid)
            }
            Backend::Auto => SplitPath {
                ref_a: a,
                ref_b: b,
                ..self
            }
            .scan_auto(config),
            Backend::Reference => unreachable!("exact potentials aren't splined"),
        }
    }

    /// The grid on a GPU, the GPU pair kernel if its maps don't fit, else SIMD:
    /// auto promises a scan, so it doesn't fail where a slower backend works.
    fn scan_auto(self, config: &icoscan::ScanConfig) -> Result<()> {
        if !GpuBackend::is_available() {
            info!("No GPU available, using SIMD backend");
            return self.scan(config, Backend::Simd);
        }
        info!("Auto-detected GPU; using the grid backend");
        let (a, b) = (self.ref_a.clone(), self.ref_b.clone());
        match GridBackend::try_new(a, b, self.splined, self.coulomb, self.grid) {
            Some(grid) => icoscan::do_icoscan(config, &grid),
            None => self.scan(config, Backend::Gpu),
        }
    }
}

/// Compute radial+angular energy table between a rigid body and a single test atom
fn do_atom_scan(cmd: &Commands) -> Result<()> {
    let Commands::AtomScan {
        mol1,
        atom,
        max_ndiv,
        gradient_threshold,
        locator,
        rmin,
        rmax,
        dr,
        topology: top_file,
        ionic_strength,
        temperature,
        output,
        pmf_file,
        cg,
        check,
    } = cmd
    else {
        bail!("Unknown command");
    };
    anyhow::ensure!(rmin < rmax, "rmin ({rmin}) must be less than rmax ({rmax})");

    let medium = Medium::salt_water(*temperature, Salt::SodiumChloride, *ionic_strength);
    let PairSystem {
        ref_a,
        topology,
        pair_matrix,
        generated,
        ..
    } = PairSystem::load(PairSpec {
        a: Source::File(mol1),
        b: None,
        top: top_file.as_deref(),
        chains: [&cg.chain, &cg.chain],
        cg: cg.options()?,
        medium: &medium,
    })?;

    let test_atom_id = topology
        .atomkinds()
        .find_name(atom)
        .ok_or_else(|| anyhow::anyhow!("Unknown atom type: {atom}"))?
        .id();
    if *check {
        return input_ok();
    }
    save_generated(&[mol1], generated.as_ref())?;

    info!("{medium}");
    info!("Rigid body net-charge: {:.2}e", ref_a.net_charge());
    info!("Test atom: {atom} (id={test_atom_id})");

    // β = 1/kT in mol/kJ — needed by the adaptive builder to detect
    // repulsive slabs where all Boltzmann weights are negligible
    let thermal_energy = duello::thermal_energy(*temperature);
    let beta = 1.0 / thermal_energy;

    let subdivision: icotable::Subdivision = (*locator).into();
    let mut builder = Adaptive3DBuilder::with_subdivision(
        subdivision,
        *rmin,
        *rmax,
        *dr,
        *max_ndiv,
        *gradient_threshold,
        beta,
    );

    let n_r = builder.n_r();
    let max_vertices = subdivision.n_vertices(*max_ndiv);
    info!(
        "Adaptive 3D ({subdivision:?}): {} R-bins, max {} vertices (n_div={})",
        n_r, max_vertices, max_ndiv
    );
    info!("COM range: [{rmin:.1}, {rmax:.1}) in {dr:.1} Å steps");

    // Scan from short range outward; finish_r_slice may lower the mesh
    // level when gradients are small, so later (larger-R) slabs use fewer vertices
    let mut energies = Vec::with_capacity(max_vertices);
    let mut samples = Vec::with_capacity(n_r);
    for ri in 0..n_r {
        let r = builder.r_value(ri);
        let level = builder.current_level();
        let verts = builder.vertex_directions(level);
        let weights = builder.vertex_weights(level);

        energies.clear();
        energies.extend(verts.iter().map(|v| {
            let test_pos = Vector3::from(*v).scale(r);
            pair_matrix.energy_with_atom(&ref_a, test_atom_id, &test_pos)
        }));

        // Accumulate Boltzmann-weighted samples for PMF using quadrature weights
        let r_sample: Sample = energies
            .iter()
            .zip(weights)
            .map(|(&e, &w)| Sample::new(e, *temperature, w))
            .sum();
        samples.push((Vector3::new(r, 0.0, 0.0), r_sample));

        builder.set_slab(ri, &energies);
        builder.finish_r_slice(ri);
    }

    let table = builder.build();
    let n_data = table.data.len();
    table.save(output)?;
    info!(
        "Saved adaptive 3D table ({} R-bins, {} data values) to {}",
        n_r,
        n_data,
        output.display()
    );

    let test_atom = Structure::single_bead(&topology.atomkinds()[test_atom_id]);
    report::report_pmf(
        &samples,
        [&ref_a, &test_atom],
        false, // an atom is never its protein's twin
        *temperature,
        pmf_file,
    )?;
    Ok(())
}

fn do_dipole(cmd: &Commands) -> Result<()> {
    let Commands::Dipole {
        output,
        mu: dipole_moment,
        resolution,
        rmin,
        rmax,
        dr,
    } = cmd
    else {
        panic!("Unexpected command");
    };
    let distances: Vec<f64> = iter_num_tools::arange(*rmin..*rmax, *dr).collect();
    let n_points = (4.0 * PI / resolution.powi(2)).round() as usize;
    let mut icotable = IcoTable2D::<f64>::from_min_points(n_points)?;
    let resolution = (4.0 * PI / icotable.len() as f64).sqrt();
    log::info!(
        "Requested {} points on a sphere; got {} -> new resolution = {:.3}",
        n_points,
        icotable.len(),
        resolution
    );

    let mut dipole_file = File::create(output)?;
    writeln!(dipole_file, "# R/Å w_vertex w_exact w_interpolated")?;

    let charge = 1.0;
    let bjerrum_len = 7.0;

    // for each ion-dipole separation, calculate the partition function and free energy
    for radius in distances {
        // exact exp. energy at a given point, exp(-βu)
        let exact_exp_energy = |_, p: &Vector3| {
            let (_r, theta, _phi) = SphericalCoord::from_cartesian(*p).into();
            let field = bjerrum_len * charge / radius.powi(2);
            let energy_in_kt = field * dipole_moment * theta.cos();
            energy_in_kt.neg().exp()
        };
        icotable.clear_vertex_data();
        icotable.set_vertex_data(exact_exp_energy)?;

        // Q summed from exact data at each vertex
        let partition_function = icotable.vertex_data().sum::<f64>() / icotable.len() as f64;

        // analytical solution to angular average of exp(-βu)
        let field = -bjerrum_len * charge / radius.powi(2);
        let exact_free_energy = ((field * dipole_moment).sinh() / (field * dipole_moment))
            .ln()
            .neg();

        // rotations to apply to vertices of a new icosphere used for sampling interpolated points
        let mut rng = rand::thread_rng();
        let quaternions: Vec<UnitQuaternion> = (0..20)
            .map(|_| {
                let point = faunus::transform::random_unit_vector(&mut rng);
                UnitQuaternion::from_axis_angle(
                    &nalgebra::Unit::new_normalize(point),
                    rng.gen_range(0.0..PI),
                )
            })
            .collect();

        // Sample interpolated points using a randomly rotate icospheres
        let mut rotated_icosphere = IcoTable2D::<f64>::from_min_points(1000)?;
        let mut partition_func_interpolated = 0.0;

        for q in &quaternions {
            rotated_icosphere.transform_vertex_positions(|v| q.transform_vector(v));
            partition_func_interpolated += rotated_icosphere
                .iter()
                .map(|(pos, _)| icotable.interpolate(pos))
                .sum::<f64>()
                / rotated_icosphere.len() as f64;
        }
        partition_func_interpolated /= quaternions.len() as f64;

        writeln!(
            dipole_file,
            "{:.5} {:.5} {:.5} {:.5}",
            radius,
            partition_function.ln().neg(),
            exact_free_energy,
            partition_func_interpolated.ln().neg(),
        )?;
    }
    Ok(())
}

// Calculate electric potential at points on a sphere around a molecule
fn do_potential(cmd: &Commands) -> Result<()> {
    let Commands::Potential {
        mol1,
        resolution,
        radius,
        topology,
        ionic_strength,
        temperature,
    } = cmd
    else {
        panic!("Unexpected command");
    };
    let mut topology = Topology::from_file_partial(topology)?;
    faunus::topology::set_missing_epsilon(topology.atomkinds_mut(), 2.479);

    let structure = Structure::from_xyz(mol1, topology.atomkinds())?;

    let n_points = (4.0 * PI / resolution.powi(2)).round() as usize;
    let vertices = duello::make_icosphere_vertices(n_points)?;
    let resolution = (4.0 * PI / vertices.len() as f64).sqrt();
    log::info!(
        "Requested {} points on a sphere; got {} -> new resolution = {:.2}",
        n_points,
        vertices.len(),
        resolution
    );

    // Electrolyte background
    let medium = Medium::salt_water(*temperature, Salt::SodiumChloride, *ionic_strength);
    let multipole = Plain::new(f64::INFINITY, medium.debye_length());

    let icotable = IcoTable2D::<f64>::from_min_points(n_points)?;
    icotable.set_vertex_data(|_, v| {
        energy::electric_potential(&structure, &v.scale(*radius), &multipole)
    })?;

    File::create("pot_at_vertices.dat")?.write_fmt(format_args!("{icotable}"))?;

    // Make PQR file illustrating the electric potential at each vertex
    let mut pqr_file = File::create("potential.pqr")?;
    for (vertex_pos, data) in std::iter::zip(icotable.iter_positions(), icotable.vertex_data()) {
        pqr_write_atom(&mut pqr_file, 1, &vertex_pos.scale(*radius), *data, 2.0)?;
    }

    // Compare interpolated and exact potential linearly in angular space
    let mut pot_angles_file = File::create("pot_at_angles.dat")?;
    let mut pqr_file = File::create("potential_angles.pqr")?;
    writeln!(pot_angles_file, "# theta phi interpolated exact relerr")?;
    for theta in arange(0.0001..PI, resolution) {
        for phi in arange(0.0001..2.0 * PI, resolution) {
            let point: Vector3 = SphericalCoord::new(1.0, theta, phi).into();
            let interpolated = icotable.interpolate(&point);
            let exact = energy::electric_potential(&structure, &point.scale(*radius), &multipole);
            pqr_write_atom(&mut pqr_file, 1, &point.scale(*radius), exact, 2.0)?;
            let rel_err = (interpolated - exact) / exact;
            let abs_err = (interpolated - exact).abs();
            if abs_err > 0.05 {
                log::debug!(
                    "Potential at theta={theta:.3} phi={phi:.3} is {interpolated:.4} (exact: {exact:.4}) abs. error {abs_err:.4}"
                );
                let face = icotable.nearest_face(&point);
                let bary = icotable.naive_barycentric(&point, &face);
                log::debug!("Face: {face:?} Barycentric: {bary:?}\n");
            }
            writeln!(
                pot_angles_file,
                "{theta:.3} {phi:.3} {interpolated:.4} {exact:.4} {rel_err:.4}"
            )?;
        }
    }
    Ok(())
}

fn do_diffusion(cmd: &Commands) -> Result<()> {
    let Commands::Diffusion {
        table: table_path,
        temperature,
        output,
        cmin,
        cmax,
        cn,
        cell_output,
        export_matrices,
        threads,
    } = cmd
    else {
        bail!("expected Diffusion command");
    };

    if *threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(*threads)
            .build_global()
            .ok();
    }

    info!("Loading table from {}", table_path.display());
    let table = icotable::Table6DAdaptive::<f32>::load(table_path)?;

    let temp = *temperature;

    let beta = 1.0 / duello::thermal_energy(temp);
    info!(
        "T = {temp:.2} K, β = {beta:.4} mol/kJ, R range = {:.1}–{:.1} Å, dr = {:.2} Å",
        table.rmin, table.rmax, table.dr
    );

    if table
        .metadata
        .as_ref()
        .is_some_and(|m| m.point_group.is_exchange())
    {
        info!("Homo-dimer table detected");
    }

    if let Some(dir) = export_matrices {
        duello::diffusion::export_generator_matrices(&table, beta, dir)?;
        info!("Matrix export complete. Use Python for eigenvalue analysis.");
        return Ok(());
    }

    let results = duello::diffusion::diffusion_scan(&table, beta);

    if results.is_empty() {
        bail!("No R-slices yielded diffusion results");
    }

    let mut file = File::create(output)?;

    // Build header: each eigenmode gets λ, f_A, f_B, f_ω columns
    let max_modes = results
        .iter()
        .map(|r| r.eigenmodes.len())
        .max()
        .unwrap_or(0);
    let max_free = results
        .iter()
        .map(|r| r.eigenmodes_free.len())
        .max()
        .unwrap_or(0);
    let mut header = "R,D/D⁰,D_A/D_A⁰,D_B/D_B⁰,D_ω/D_ω⁰,separability".to_string();
    for i in 1..=max_modes {
        header.push_str(&format!(",λ{i},f_A{i},f_B{i},f_ω{i}"));
    }
    for i in 1..=max_free {
        header.push_str(&format!(",λ{i}_free,f_A{i}_free,f_B{i}_free,f_ω{i}_free"));
    }
    header.push_str(",n_active,n_components");
    writeln!(file, "{header}")?;

    for r in &results {
        // Coupling index: 1 = fully separable, <1 = coordinates are coupled
        let product = r.dr_mol_a * r.dr_mol_b * r.dr_omega;
        let separability = if product > 0.0 {
            r.dr_normalized / product
        } else {
            0.0
        };
        write!(
            file,
            "{:.2},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e}",
            r.r, r.dr_normalized, r.dr_mol_a, r.dr_mol_b, r.dr_omega, separability
        )?;
        for i in 0..max_modes {
            if let Some(m) = r.eigenmodes.get(i) {
                write!(
                    file,
                    ",{:.6e},{:.4},{:.4},{:.4}",
                    m.eigenvalue, m.frac_mol_a, m.frac_mol_b, m.frac_omega
                )?;
            } else {
                write!(file, ",,,,")?;
            }
        }
        for i in 0..max_free {
            if let Some(m) = r.eigenmodes_free.get(i) {
                write!(
                    file,
                    ",{:.6e},{:.4},{:.4},{:.4}",
                    m.eigenvalue, m.frac_mol_a, m.frac_mol_b, m.frac_omega
                )?;
            } else {
                write!(file, ",,,,")?;
            }
        }
        writeln!(file, ",{},{}", r.n_active, r.n_components)?;
    }

    info!("Wrote {} R-slices to {}", results.len(), output.display());

    // Cell-model concentration scan
    if let (Some(cmin), Some(cmax)) = (cmin, cmax) {
        let dc = (cmax - cmin) / (*cn - 1).max(1) as f64;
        let molarities: Vec<f64> = (0..*cn).map(|i| cmin + i as f64 * dc).collect();
        let cell_results = duello::diffusion::cell_model_scan(&results, &molarities);

        let mut cfile = File::create(cell_output)?;
        writeln!(
            cfile,
            "c/M,R_cell/\u{c5},\u{27e8}D/D\u{2070}\u{27e9},\u{27e8}D_A/D_A\u{2070}\u{27e9},\u{27e8}D_B/D_B\u{2070}\u{27e9},\u{27e8}D_\u{03c9}/D_\u{03c9}\u{2070}\u{27e9},separability,\u{27e8}\u{03bb}\u{2081}/\u{03bb}\u{2081}_free\u{27e9}"
        )?;
        for cr in &cell_results {
            writeln!(
                cfile,
                "{:.6e},{:.2},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e}",
                cr.molarity,
                cr.r_cell,
                cr.dr_normalized,
                cr.dr_mol_a,
                cr.dr_mol_b,
                cr.dr_omega,
                cr.separability,
                cr.spectral_ratio
            )?;
        }
        info!(
            "Wrote {} concentration points to {}",
            cell_results.len(),
            cell_output.display()
        );
    }

    Ok(())
}

// Wrapper for main function to handle errors
fn do_main() -> Result<()> {
    if std::env::var("RUST_LOG").is_err() {
        std::env::set_var("RUST_LOG", "info");
    }
    pretty_env_logger::init();

    let cli = Cli::parse();
    match cli.command {
        Some(cmd) => match cmd {
            Commands::AtomScan { .. } => do_atom_scan(&cmd)?,
            Commands::Diffusion { .. } => do_diffusion(&cmd)?,
            Commands::Dipole { .. } => do_dipole(&cmd)?,
            Commands::Scan { .. } => do_scan(&cmd)?,
            Commands::Potential { .. } => do_potential(&cmd)?,
            Commands::Nbody(args) => nbody_cmd::run_nbody(&args)?,
            Commands::NbodyExpand(args) => nbody_cmd::run_expand(&args)?,
            Commands::Modes(args) => modes_cmd::run_modes(&args)?,
        },
        None => {
            bail!("No command given");
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    if let Err(err) = do_main() {
        eprintln!("Error: {err:#}");
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `--molarity` stays as an alias, so old scripts scan at the same salt.
    #[test]
    fn molarity_is_the_ionic_strength_by_its_old_name() {
        for flag in ["--molarity", "--ionic-strength"] {
            let args = [
                "duello",
                "potential",
                "-1",
                "a.xyz",
                "--radius",
                "5",
                "--top",
                "t.yaml",
                flag,
                "0.03",
            ];
            let Some(Commands::Potential { ionic_strength, .. }) =
                Cli::try_parse_from(args).unwrap().command
            else {
                unreachable!()
            };
            assert_eq!(ionic_strength, 0.03, "{flag}");
        }
    }
}
