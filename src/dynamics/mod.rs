//! Brick 4 — Pure-Integer Dynamical Physics Engine
//!
//! - `hawkes`: Continuous-time `Q1.28` inhibitory multivariate Hawkes process, buffer-erosion
//!   hysteresis ODE, OLS detrended CSD, continuous-time R-tipping, and Stepanov convexity jet.
//! - `rmt`: Residual-conditioned Random Matrix Theory (`(I + A_base)^{-1}` structural whitening),
//!   finite-sample Marchenko-Pastur + Tracy-Widom edges, Sylvester-bisection BBP spectral gap,
//!   Bendixson reactivity, and active-subspace CMS 2nd/3rd-moment certificates.

pub mod hawkes;
pub mod rmt;

pub use hawkes::{
    CSD_WINDOW, CsdMetrics, HawkesEngine, HawkesInput, HawkesStasisState, HawkesStepOutput,
    TAU0_SECS,
};
pub use rmt::{
    RMT_MIN_ACTIVE_FIELDS, RMT_MIN_WINDOW, SpectralRmtSnapshot, compute_residual_rmt_spectrum,
    compute_rmt_from_hawkes_step,
};
