//! Dynamic Monte Carlo: diffusion in crowded solutions from small,
//! symmetric moves whose sizes follow from infinite-dilution D_t and D_r.

mod clock;
mod correlator;
mod engine;
mod report;
mod run;
mod spec;

pub use crate::hydro::HydroContext;
pub use correlator::WindowCheck;
#[cfg(test)]
pub(crate) use report::sample_record;
pub use report::{DynamicRecord, DynamicReport, Estimate, ExperimentalView, Rescaled};
pub use run::{estimate_upload, DynamicProgress, DynamicRun, Gpu, GpuStatus, Phase, Precision};
pub use spec::{reference, DynamicReference, DynamicSpec};
#[cfg(test)]
mod philox;
mod propagator;

// Shared with hydro; `?` converts through `From<HydroError>`.
use crate::hydro::{positive, within, HydroError};

/// What can stop a dynamic run, worded for experimentalists.
#[derive(Clone, Debug, thiserror::Error, PartialEq)]
pub enum DynamicsError {
    #[error("{what} must be positive and finite, got {value}")]
    NonPositive { what: &'static str, value: f64 },
    #[error("{what} {value} is outside {min}–{max}")]
    OutOfRange {
        what: &'static str,
        value: f64,
        min: f64,
        max: f64,
    },
    #[error("the structure doesn't match the scanned molecule: {0}")]
    StructureMismatch(String),
    #[error("D_t and D_r need the scanned structure: load its PDB or mmCIF file, or give the diffusion coefficients")]
    NoStructure,
    #[error("dynamics needs a GPU: use a browser with WebGPU, or a machine with a GPU driver")]
    NoGpu,
    #[error("hydrodynamics failed: {0}")]
    Hydro(String),
    #[error(
        "water viscosity is known from −8 to 150 °C, not at {:.1} °C; give the viscosity",
        temperature - 273.15
    )]
    ViscosityRange { temperature: f64 },
    #[error(
        "steps of {sigma:.2} Å are too large for a {box_length:.1} Å box less two contact distances; use a shorter time step"
    )]
    StepTooLarge { sigma: f64, box_length: f64 },
    #[error(
        "rotation steps of {sigma:.2} rad are too large to be diffusive; use a shorter time step"
    )]
    RotationTooLarge { sigma: f64 },
    #[error(
        "{what}: this run needs {needed}{unit}, the GPU allows {allowed}{unit}; {remedy}",
        unit = unit(what),
        remedy = remedy(what)
    )]
    Budget {
        needed: u64,
        allowed: u64,
        what: String,
    },
    #[error("GPU error: {0}")]
    Gpu(String),
    #[error("the start configuration can't be used: {0}")]
    BadStart(String),
    #[error("a frame doesn't match the run: {0}")]
    FrameMismatch(String),
}

/// Keeps the variants a DMC caller already matches on.
impl From<HydroError> for DynamicsError {
    fn from(e: HydroError) -> Self {
        match e {
            HydroError::NonPositive { what, value } => Self::NonPositive { what, value },
            HydroError::OutOfRange {
                what,
                value,
                min,
                max,
            } => Self::OutOfRange {
                what,
                value,
                min,
                max,
            },
            HydroError::ViscosityRange { temperature } => Self::ViscosityRange { temperature },
            HydroError::Failed(why) => Self::Hydro(why),
        }
    }
}

/// Counts are plain; everything else is memory.
fn unit(what: &str) -> &'static str {
    match what {
        "copies" | "storage bindings" => "",
        _ => " bytes",
    }
}

/// What a user can change when a GPU limit is exceeded, by the limit's name
/// in [`DynamicsError::Budget`].
fn remedy(what: &str) -> &'static str {
    match what {
        "copies" => "use fewer copies",
        "poses" | "images" | "counters" | "readback" => "use fewer copies or bodies",
        "table" | "storage bindings" => "rescan with fewer subdivisions",
        _ => "this GPU can't run dynamics",
    }
}

#[cfg(test)]
mod tests {
    use super::DynamicsError;

    /// Each message says what to do, not just what went wrong.
    #[test]
    fn errors_name_their_remedy() {
        let table = DynamicsError::Budget {
            needed: 210 << 20,
            allowed: 128 << 20,
            what: "table".into(),
        };
        for (error, remedy) in [
            (DynamicsError::NoGpu, "WebGPU"),
            (DynamicsError::NoStructure, "load its PDB or mmCIF"),
            (table, "rescan with fewer subdivisions"),
        ] {
            let message = error.to_string();
            assert!(message.contains(remedy), "{message}");
        }
    }
}
