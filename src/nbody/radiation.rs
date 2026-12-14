//! Which radiation a run's I(q) and P(q) describe. Mirrors `pripps::Radiation`
//! so a run record can save it.

use anyhow::Result;
use serde::{Deserialize, Serialize};

/// X-rays, or neutrons in an H₂O/D₂O mixture. Picks the run's form-factor
/// table, so a table can't be paired with the wrong radiation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Radiation {
    #[default]
    Xray,
    /// Fractions in [0, 1]: `d2o` of the solvent (x_D), `exchange` of the
    /// labile H that swaps with it (φ).
    Neutron { d2o: f64, exchange: f64 },
}

impl Radiation {
    /// `exchange` defaults to pripps' typical φ = 0.9.
    ///
    /// # Errors
    /// If a fraction is outside [0, 1] or NaN.
    pub fn neutron(d2o: f64, exchange: Option<f64>) -> Result<Self> {
        let neutron = Self::Neutron {
            d2o,
            exchange: exchange.unwrap_or(pripps::DEFAULT_EXCHANGE),
        };
        neutron.to_pripps()?;
        Ok(neutron)
    }

    /// X-ray runs are saved without a radiation, as before it existed.
    pub fn is_xray(&self) -> bool {
        *self == Self::Xray
    }

    /// The built-in residue form factors for this radiation.
    pub fn form_factors(self) -> &'static str {
        match self {
            Self::Xray => pripps::RESIDUE_FORM_FACTORS,
            Self::Neutron { .. } => pripps::NEUTRON_RESIDUE_FORM_FACTORS,
        }
    }

    /// Lines for a report header, so a curve says what it was computed for.
    pub(super) fn describe(self) -> Vec<String> {
        match self {
            Self::Xray => vec!["radiation: xray".into()],
            Self::Neutron { d2o, exchange } => vec![
                "radiation: neutron".into(),
                format!("D2O fraction: {d2o}"),
                format!("exchange: {exchange}"),
            ],
        }
    }

    /// Checked again here, as fields can be set, or deserialized, directly.
    pub(super) fn to_pripps(self) -> Result<pripps::Radiation> {
        Ok(match self {
            Self::Xray => pripps::Radiation::Xray,
            Self::Neutron { d2o, exchange } => pripps::Radiation::neutron(d2o, Some(exchange))?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Invariant I3: fractions are finite and in [0, 1].
    #[test]
    fn neutron_fractions_outside_unit_interval_are_errors() {
        for bad in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
            assert!(Radiation::neutron(bad, None).is_err(), "d2o {bad}");
            assert!(
                Radiation::neutron(0.5, Some(bad)).is_err(),
                "exchange {bad}"
            );
        }
        for ok in [0.0, 0.42, 1.0] {
            assert!(Radiation::neutron(ok, Some(ok)).is_ok(), "{ok}");
        }
    }

    #[test]
    fn neutron_exchange_defaults_to_pripps() {
        let expected = Radiation::Neutron {
            d2o: 1.0,
            exchange: pripps::DEFAULT_EXCHANGE,
        };
        assert_eq!(Radiation::neutron(1.0, None).unwrap(), expected);
    }

    // Invariant I3: a value built around `neutron` is still checked.
    #[test]
    fn hand_built_bad_fraction_is_refused_by_pripps_conversion() {
        let bad = Radiation::Neutron {
            d2o: 2.0,
            exchange: 0.9,
        };
        assert!(bad.to_pripps().is_err());
        assert_eq!(
            Radiation::Xray.to_pripps().unwrap(),
            pripps::Radiation::Xray
        );
    }

    // Invariant I2: the table follows from the radiation.
    #[test]
    fn each_radiation_has_its_own_table() {
        assert_eq!(Radiation::Xray.form_factors(), pripps::RESIDUE_FORM_FACTORS);
        let neutron = Radiation::neutron(1.0, None).unwrap();
        assert_eq!(neutron.form_factors(), pripps::NEUTRON_RESIDUE_FORM_FACTORS);
    }

    #[test]
    fn neutron_round_trips_through_json() {
        let neutron = Radiation::neutron(0.3, Some(0.7)).unwrap();
        let json = serde_json::to_string(&neutron).unwrap();
        assert_eq!(serde_json::from_str::<Radiation>(&json).unwrap(), neutron);
    }
}
