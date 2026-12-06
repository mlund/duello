//! The cosolute contact term's flags, alike for every command reading a scan.

use anyhow::Result;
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
    /// The term as given, else `default`.
    pub fn or(&self, default: CosoluteContact) -> Result<CosoluteContact> {
        match (self.contact_epsilon, self.contact_molarity) {
            (Some(epsilon), Some(molarity)) => Ok(CosoluteContact::new(epsilon, molarity)?),
            _ => Ok(default),
        }
    }
}
