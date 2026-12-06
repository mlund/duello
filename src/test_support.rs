//! PDB fixtures shared by unit tests across modules.

/// One chain A; see [`pdb_chains`].
pub(crate) fn pdb(residues: &[&str]) -> Vec<u8> {
    pdb_chains(&[("A", residues)])
}

/// Chain A: ALA GLY SER; chain B: ALA GLY.
pub(crate) fn two_chains() -> Vec<u8> {
    pdb_chains(&[("A", &["ALA", "GLY", "SER"]), ("B", &["ALA", "GLY"])])
}

/// Fixed-column PDB with backbone + CB per residue; residues are spaced along x,
/// chains along z so they don't overlap.
pub(crate) fn pdb_chains(chains: &[(&str, &[&str])]) -> Vec<u8> {
    let atoms = [
        ("N", -1.2),
        ("CA", 0.0),
        ("C", 1.2),
        ("O", 1.8),
        ("CB", 0.4),
    ];
    let mut out = String::new();
    let mut serial = 1;
    for (c, (chain, residues)) in chains.iter().enumerate() {
        for (i, res) in residues.iter().enumerate() {
            for (name, dx) in atoms {
                let (x, y) = (3.8 * i as f64 + dx, if name == "CB" { 1.5 } else { 0.0 });
                let element = &name[..1];
                out += &format!(
                    "ATOM  {serial:>5}  {name:<3} {res:>3} {chain}{seq:>4}    {x:>8.3}{y:>8.3}{z:>8.3}  1.00  0.00          {element:>2}\n",
                    seq = i + 1,
                    z = 10.0 * c as f64,
                );
                serial += 1;
            }
        }
    }
    out.into_bytes()
}
