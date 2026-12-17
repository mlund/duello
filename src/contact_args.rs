//! The cosolute contact term's flags, alike for every command reading a scan.

use anyhow::Result;
use duello::archive::ScanArchive;
use duello::contact::CosoluteContact;

#[derive(clap::Args)]
pub struct ContactArgs {
    /// Cosolute transfer free energy per contact area and molarity, ε
    /// (kJ·mol⁻¹·Å⁻²·M⁻¹); adds −ε·C₃·A per pose (needs a `scan --contact`).
    /// Positive for an excluded cosolute, which attracts
    #[arg(long, requires = "contact_molarity", allow_hyphen_values = true)]
    contact_epsilon: Option<f64>,
    /// Cosolute molarity C₃ (mol/L) for the contact term
    #[arg(long, requires = "contact_epsilon")]
    contact_molarity: Option<f64>,
}

impl ContactArgs {
    /// The term to add to `scan`: the flags', else the one saved in the
    /// session, so a session behaves as it was shown. Logs which, and the
    /// term's caveats on this scan.
    pub fn resolve(&self, scan: &ScanArchive, saved: CosoluteContact) -> Result<CosoluteContact> {
        let term = match self.given()? {
            Some(term) => {
                info!("Cosolute contact term from the flags: {term}");
                if saved.is_active() && saved != term {
                    info!("It replaces the term saved in the session ({saved})");
                }
                term
            }
            None => saved_term(scan, saved),
        };
        if term.is_active() {
            scan.contact_warnings(term)
                .iter()
                .for_each(|w| warn!("{w}"));
        }
        Ok(term)
    }

    /// The term, if the flags give one.
    pub fn given(&self) -> Result<Option<CosoluteContact>> {
        match (self.contact_epsilon, self.contact_molarity) {
            (Some(epsilon), Some(molarity)) => Ok(Some(CosoluteContact::new(epsilon, molarity)?)),
            _ => Ok(None),
        }
    }
}

/// The session's saved term, unless the scan cannot take it: it already
/// holds one, or has no contact areas. Such a term is skipped, not refused,
/// as no flags asked for it.
fn saved_term(scan: &ScanArchive, saved: CosoluteContact) -> CosoluteContact {
    if let Some(applied) = scan.contact.applied() {
        info!("The scan already includes the cosolute contact term {applied}");
        if saved.is_active() {
            warn!("Skipping the term saved in the session ({saved}), which would count twice");
        }
        return CosoluteContact::default();
    }
    if !saved.is_active() {
        info!("No cosolute contact term");
        return saved;
    }
    if scan.contact.areas().is_none() {
        warn!(
            "Skipping the cosolute contact term saved in the session ({saved}): \
             the scan has no contact areas; re-run scan --contact to use it"
        );
        return CosoluteContact::default();
    }
    info!("Cosolute contact term saved in the session: {saved} (--contact-epsilon/--contact-molarity override it)");
    saved
}
