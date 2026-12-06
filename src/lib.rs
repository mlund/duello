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

#[cfg(test)]
mod adversarial;
pub mod allatom;
pub mod archive;
pub mod backend;
pub mod bundle;
pub mod contact;
#[cfg(feature = "cli")]
pub mod diffusion;
pub mod dmc;
pub mod energy;
pub mod hydro;
pub mod icoscan;
pub mod modes;
pub mod molecule;
pub mod nbody;
pub mod pair_scan;
pub mod poses;
pub mod report;
mod sample;
pub mod solution;
pub mod steric;
pub mod structure;
pub mod system;
#[cfg(test)]
mod test_support;
#[cfg(feature = "cli")]
pub mod trajectory;
mod virial;
pub mod web_api;

pub use sample::Sample;
/// Shown by front-ends so a result can be traced to the library that produced it.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub use virial::{
    open_at_sigma, weight_at_sigma, Association, MolarAssociation, VirialCoeff, OPEN_AT_SIGMA,
};

/// Converts number densities in Å⁻³ to and from mol/L.
pub(crate) const LITER_PER_CUBIC_ANGSTROM: f64 = 1e-27;

/// Particles per Å³ at `molarity` mol/L.
pub(crate) fn number_density(molarity: f64) -> f64 {
    molarity * physical_constants::AVOGADRO_CONSTANT * LITER_PER_CUBIC_ANGSTROM
}

/// Shoemake's method: uniform on SO(3).
pub(crate) fn random_orientation(rng: &mut impl rand::Rng) -> UnitQuaternion {
    use std::f64::consts::TAU;
    let (u1, u2, u3): (f64, f64, f64) = (rng.gen(), rng.gen(), rng.gen());
    let (a, b) = ((1.0 - u1).sqrt(), u1.sqrt());
    let q = nalgebra::Quaternion::new(
        b * (TAU * u3).cos(),
        a * (TAU * u2).sin(),
        a * (TAU * u2).cos(),
        b * (TAU * u3).sin(),
    );
    UnitQuaternion::new_normalize(q)
}

/// `items.map(f)` in order: threaded in the CLI build, serial otherwise
/// (WASM has no threads here).
pub(crate) fn par_map<T: Send, R: Send>(items: Vec<T>, f: impl Fn(T) -> R + Sync + Send) -> Vec<R> {
    #[cfg(feature = "cli")]
    {
        use rayon::iter::{IntoParallelIterator, ParallelIterator};
        items.into_par_iter().map(f).collect()
    }
    #[cfg(not(feature = "cli"))]
    {
        items.into_iter().map(f).collect()
    }
}

/// kT in kJ/mol, the energy unit of all tables.
pub fn thermal_energy(temperature: f64) -> f64 {
    physical_constants::MOLAR_GAS_CONSTANT * temperature * 1e-3
}

#[macro_use]
extern crate log;

// Icosphere table types, coordinate transforms, and nalgebra aliases live in
// the shared `icotable` crate to avoid duplication with Faunus.
pub use icotable::{
    make_icosphere_vertices, Adaptive3DBuilder, AdaptiveBuilder, IcoTable2D, PaddedTable,
    PointGroup, SphericalCoord, Subdivision, Table3DAdaptive, Table6D, Table6DAdaptive,
    UnitQuaternion, Vector3,
};
