//! Bead kinds as a form-factor table names them. Topologies name beads more
//! finely than residue tables: titration variants (ASP1…), disulfide CYX,
//! neutral HIF, and charge sites (N, O, and massless virtual sites).

use anyhow::Result;

/// Charge sites in duello's coarse-grained force field (cgkitten names them
/// by element: N for amines, O for carboxylates; numbered when titration
/// gives several). Their atoms belong to the residue whose form factor
/// already covers them, so they scatter nothing here, mass or not.
const CHARGE_SITE_KINDS: [&str; 2] = ["N", "O"];

/// The one kind for beads that scatter nothing. `!Constant 0.0` without
/// excluded solvent is zero under both radiations.
const ZERO_KIND: &str = "_ZERO";

/// The table, with a zero entry if any bead needs it, and each bead's kind
/// renamed to the entry it scatters as. Renaming kinds, rather than adding
/// `!Alias` entries, keeps a neutron entry's excluded solvent, which an
/// alias wouldn't copy (mlund/pripps#28). A kind with no match is left as
/// is, so pripps names it in an error instead of scattering nothing.
///
/// # Errors
/// If `yaml` is not a mapping.
pub(super) fn resolve(
    yaml: &str,
    kinds: &[String],
    masses: &[f64],
) -> Result<(String, Vec<String>)> {
    let defined = defined_kinds(yaml)?;
    let is_defined = |kind: &str| defined.iter().any(|d| d == kind);
    let renamed: Vec<String> = kinds
        .iter()
        .zip(masses)
        .map(|(kind, &mass)| table_name(kind, mass, &is_defined).to_string())
        .collect();
    let mut yaml = yaml.to_string();
    if renamed.iter().any(|k| k == ZERO_KIND) && !is_defined(ZERO_KIND) {
        yaml += &format!("\n{ZERO_KIND}: {{ formfactor: !Constant 0.0 }}\n");
    }
    Ok((yaml, renamed))
}

/// Top-level keys, so quoted ones count too.
fn defined_kinds(yaml: &str) -> Result<Vec<String>> {
    let table: yaml_serde::Mapping = yaml_serde::from_str(yaml)?;
    Ok(table
        .keys()
        .filter_map(|key| key.as_str().map(str::to_string))
        .collect())
}

/// Exact name first; then nothing for a massless (virtual) site or a charge
/// site; then the residue without its variant number, with cgkitten's
/// protonation and disulfide labels (HIE, ASH, CYX…) and neutral HIF
/// scattering as their parent residue.
fn table_name<'a>(kind: &'a str, mass: f64, is_defined: &impl Fn(&str) -> bool) -> &'a str {
    if is_defined(kind) {
        return kind;
    }
    let base = kind.trim_end_matches(|c: char| c.is_ascii_digit());
    if mass == 0.0 || CHARGE_SITE_KINDS.contains(&base) {
        return ZERO_KIND;
    }
    let residue = match base {
        "HIF" => "HIS",
        label => cgkitten::residue::parent_residue(label),
    };
    if is_defined(residue) {
        residue
    } else {
        kind
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TABLE: &str = "ASP: { formfactor: !Constant 1.0 }\n\
        HIS: { formfactor: !Constant 1.0 }\n\
        CYS: { formfactor: !Constant 1.0 }\n";

    fn resolved(yaml: &str, beads: &[(&str, f64)]) -> (String, Vec<String>) {
        let kinds: Vec<String> = beads.iter().map(|(k, _)| k.to_string()).collect();
        let masses: Vec<f64> = beads.iter().map(|&(_, m)| m).collect();
        resolve(yaml, &kinds, &masses).unwrap()
    }

    /// Kinds of beads with mass, the common case.
    fn names(yaml: &str, kinds: &[&str]) -> Vec<String> {
        let beads: Vec<(&str, f64)> = kinds.iter().map(|&k| (k, 1.0)).collect();
        resolved(yaml, &beads).1
    }

    // Invariant I5: variants scatter as their residue.
    #[test]
    fn variants_are_renamed_to_their_residue() {
        let kinds = ["ASP3", "ASP12", "HIF", "HIF2", "CYX", "CYS1", "HIE", "ASH2"];
        let expected = ["ASP", "ASP", "HIS", "HIS", "CYS", "CYS", "HIS", "ASP"];
        assert_eq!(names(TABLE, &kinds), expected);
    }

    // Invariant I6: a kind the table defines is used as is.
    #[test]
    fn defined_kinds_are_kept() {
        let table = format!("{TABLE}ASP1: {{ formfactor: !Constant 2.0 }}\n\"CYX\": {{ formfactor: !Constant 3.0 }}\n");
        assert_eq!(
            names(&table, &["ASP1", "ASP2", "CYX"]),
            ["ASP1", "ASP", "CYX"]
        );
    }

    // Invariant I5: no match means an error later, never a silent zero.
    #[test]
    fn unknown_kinds_are_left_for_pripps_to_refuse() {
        let kinds = ["FOO1", "GLU2", "NA", "OH2"];
        assert_eq!(names(TABLE, &kinds), kinds);
    }

    /// Virtual sites (no mass, so no atoms), whatever their name, and charge
    /// sites N and O, numbered or not and with the mass of their group (as
    /// in trp-cage: N1 14.01, O1 32.00), scatter nothing.
    #[test]
    fn virtual_sites_and_charge_sites_scatter_nothing() {
        let beads = [
            ("N2", 0.0),
            ("X7", 0.0),
            ("N", 1.0),
            ("O", 1.0),
            ("N1", 14.01),
            ("O1", 32.0),
        ];
        let (yaml, renamed) = resolved(TABLE, &beads);
        assert_eq!(renamed, [ZERO_KIND; 6]);
        let entry = format!("{ZERO_KIND}: {{ formfactor: !Constant 0.0 }}");
        assert_eq!(yaml.matches(&entry).count(), 1, "{yaml}");
    }

    #[test]
    fn the_zero_entry_is_added_only_when_needed() {
        let (yaml, _) = resolved(TABLE, &[("ASP", 1.0)]);
        assert_eq!(yaml, TABLE);
        let table = format!("{TABLE}{ZERO_KIND}: {{ formfactor: !Constant 0.0 }}\n");
        let (yaml, _) = resolved(&table, &[("N", 1.0)]);
        assert_eq!(yaml, table);
    }

    // Invariant I6: a table that defines N keeps it.
    #[test]
    fn terminal_beads_the_table_defines_are_kept() {
        let table = format!("{TABLE}\"N\": {{ formfactor: !Constant 2.0 }}\n");
        let (yaml, renamed) = resolved(&table, &[("N", 1.0)]);
        assert_eq!((yaml, renamed), (table, vec!["N".to_string()]));
    }

    #[test]
    fn table_that_is_not_a_mapping_is_an_error() {
        let kinds = ["ASP".to_string()];
        assert!(resolve("- a\n- b\n", &kinds, &[1.0]).is_err());
    }
}
