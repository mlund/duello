//! Dynamic Monte Carlo: diffusion in crowded solutions from small,
//! symmetric moves whose sizes follow from infinite-dilution D_t and D_r.

mod clock;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "wired in by the facade, Stage 5")
)]
mod correlator;
mod hydro;
#[cfg(test)]
mod philox;
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "wired in by the facade, Stage 5")
)]
mod propagator;

/// What can stop a dynamic run, worded for experimentalists.
#[derive(Debug, thiserror::Error, PartialEq)]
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

/// Within `[min, max]`; NaN is outside.
fn within(what: &'static str, value: f64, min: f64, max: f64) -> Result<f64, DynamicsError> {
    if (min..=max).contains(&value) {
        Ok(value)
    } else {
        Err(DynamicsError::OutOfRange {
            what,
            value,
            min,
            max,
        })
    }
}

/// Phrased so NaN fails too.
fn positive(what: &'static str, value: f64) -> Result<f64, DynamicsError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(DynamicsError::NonPositive { what, value })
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
