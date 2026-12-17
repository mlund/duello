//! `duello export`: a saved scan with its cosolute contact term baked in,
//! for loaders that cannot add the term themselves.

use crate::contact_args::ContactArgs;
use crate::scan_outputs::{save_scan, save_table};
use anyhow::{ensure, Context, Result};
use duello::contact::CosoluteContact;
use std::path::{Path, PathBuf};

#[derive(clap::Args)]
#[command(group(
    clap::ArgGroup::new("outputs")
        .required(true)
        .multiple(true)
        .args(["output", "table", "pmf"])
))]
pub struct ExportArgs {
    /// Session (.duello.zip) with a two-body scan
    scan: PathBuf,
    // The term to bake in; none exports the scan as stored.
    #[command(flatten)]
    contact: ContactArgs,
    /// Session (.duello.zip) with the term applied; it then takes no further term
    #[arg(short = 'o', long)]
    output: Option<PathBuf>,
    /// Plain 6D table (.bin or .bin.gz), as Faunus `!Tabulated6d` reads it
    #[arg(long)]
    table: Option<PathBuf>,
    /// PMF as CSV: R/Å, F/kT, U/kT, C/k
    #[arg(long)]
    pmf: Option<PathBuf>,
}

pub fn run_export(args: &ExportArgs) -> Result<()> {
    check_outputs(args)?;
    let (scan, session) = crate::scan_input::load_scan(&args.scan)?;
    let cosolute = args.contact.or(CosoluteContact::default())?;
    let exported = scan.with_contact(cosolute)?;
    scan.log_cosolute(cosolute);
    info!(
        "B₂₂ = {:.4e} → {:.4e} Å³",
        scan.virial.b2(),
        exported.virial.b2()
    );
    if let Some(path) = &args.table {
        save_table(&exported.table, path)?;
    }
    if let Some(path) = &args.output {
        save_scan(&exported, &session, path)?;
    }
    if let Some(path) = &args.pmf {
        info!("Saving PMF to {}", path.display());
        std::fs::write(path, duello::report::pmf_csv(&exported.points))?;
    }
    Ok(())
}

/// Before any write: no output is the input, and no two share a path, as
/// the last would silently replace the others.
fn check_outputs(args: &ExportArgs) -> Result<()> {
    let outputs = [&args.output, &args.table, &args.pmf];
    let mut seen = std::collections::HashSet::new();
    for path in outputs.into_iter().flatten() {
        ensure!(
            !crate::same_file(&args.scan, path),
            "{} would overwrite the input scan; choose another path",
            path.display()
        );
        ensure!(
            seen.insert(destination(path)?),
            "two outputs share the same path, {}",
            path.display()
        );
    }
    Ok(())
}

/// Where `path` writes, so spellings of one file compare equal even
/// before it exists.
fn destination(path: &Path) -> Result<PathBuf> {
    if let Ok(existing) = path.canonicalize() {
        return Ok(existing);
    }
    let name = path
        .file_name()
        .with_context(|| format!("{} is not a file path", path.display()))?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let parent = parent
        .canonicalize()
        .with_context(|| format!("no directory {}", parent.display()))?;
    Ok(parent.join(name))
}
