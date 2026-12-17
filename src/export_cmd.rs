//! `duello export`: a saved scan with its cosolute contact term baked in,
//! for loaders that cannot add the term themselves.

use crate::contact_args::ContactArgs;
use crate::scan_outputs::{save_scan, save_table};
use anyhow::Result;
use std::path::PathBuf;

#[derive(clap::Args)]
#[command(group(
    clap::ArgGroup::new("outputs")
        .required(true)
        .multiple(true)
        .args(["output", "table", "pmf"])
))]
pub struct ExportArgs {
    /// Session (.duello.zip) with a two-body scan; the cosolute term saved
    /// in it is baked in unless the contact flags give another
    scan: PathBuf,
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
    let outputs = [&args.output, &args.table, &args.pmf];
    crate::check_outputs(&args.scan, outputs.into_iter().flatten())?;
    let (scan, mut session) = crate::scan_input::load_scan(&args.scan)?;
    let cosolute = args.contact.resolve(&scan, session.contact)?;
    let exported = scan.with_contact(cosolute)?;
    info!(
        "B₂₂ = {:.4e} → {:.4e} Å³",
        scan.virial.b2(),
        exported.virial.b2()
    );
    if let Some(path) = &args.table {
        save_table(&exported.table, path)?;
    }
    if let Some(path) = &args.output {
        // The term chosen here, not the one saved, so a term switched off
        // or skipped is not added back when the session is reopened.
        session.contact = cosolute;
        save_scan(&exported, &session, path)?;
    }
    if let Some(path) = &args.pmf {
        info!("Saving PMF to {}", path.display());
        std::fs::write(path, duello::report::pmf_csv(&exported.points))?;
    }
    Ok(())
}
