//! Which radiation a run's I(q) and P(q) describe. The type is pripps'; this
//! adds only what duello needs: the built-in table and the report header.

pub use pripps::Radiation;

/// The built-in residue form factors for `radiation`, so a table can't be
/// paired with the wrong radiation.
pub fn form_factors(radiation: Radiation) -> &'static str {
    match radiation {
        Radiation::Xray => pripps::RESIDUE_FORM_FACTORS,
        Radiation::Neutron { .. } => pripps::NEUTRON_RESIDUE_FORM_FACTORS,
    }
}

/// X-ray runs are saved without a radiation, as before it existed.
pub(crate) fn is_xray(radiation: &Radiation) -> bool {
    *radiation == Radiation::Xray
}

/// Lines for a report header, so a curve says what it was computed for.
pub(super) fn describe(radiation: Radiation) -> Vec<String> {
    match radiation {
        Radiation::Xray => vec!["radiation: xray".into()],
        Radiation::Neutron { d2o, exchange } => vec![
            "radiation: neutron".into(),
            format!("D2O fraction: {}", d2o.get()),
            format!("exchange: {}", exchange.get()),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Invariant I2: the table follows from the radiation.
    #[test]
    fn each_radiation_has_its_own_table() {
        assert_eq!(form_factors(Radiation::Xray), pripps::RESIDUE_FORM_FACTORS);
        let neutron = Radiation::neutron(1.0, None).unwrap();
        assert_eq!(form_factors(neutron), pripps::NEUTRON_RESIDUE_FORM_FACTORS);
    }

    // Invariant D2: saved runs keep their JSON, in both directions.
    #[test]
    fn saved_json_is_unchanged() {
        for (radiation, json) in [
            (Radiation::Xray, r#"{"kind":"xray"}"#),
            (
                Radiation::neutron(0.3, Some(0.7)).unwrap(),
                r#"{"kind":"neutron","d2o":0.3,"exchange":0.7}"#,
            ),
        ] {
            assert_eq!(serde_json::to_string(&radiation).unwrap(), json);
            assert_eq!(serde_json::from_str::<Radiation>(json).unwrap(), radiation);
        }
    }

    // Invariant D1: a saved run can't bring in a fraction outside [0, 1].
    #[test]
    fn saved_bad_fraction_is_refused() {
        let json = r#"{"kind":"neutron","d2o":1.5,"exchange":0.9}"#;
        assert!(serde_json::from_str::<Radiation>(json).is_err());
    }
}
