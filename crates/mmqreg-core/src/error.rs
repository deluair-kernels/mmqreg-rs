//! Error types for `mmqreg-core`.

use std::fmt;

/// Result alias for `mmqreg-core`.
pub type Result<T> = std::result::Result<T, MmqregError>;

/// Errors returned by `mmqreg`, `ivqreg2`, `qregpd`, HDFE, and I/O routines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MmqregError {
    /// Input dimensions are empty, mismatched, or invalid.
    InvalidInput(String),
    /// Invalid statistical parameter (e.g. quantile outside (0,1), non-positive bandwidth).
    InvalidParameter(String),
    /// Data contains NaN, Inf, or violates model positivity constraints (e.g. scale <= 0).
    NonFiniteData(String),
    /// Linear system, interior-point QR, GMM, or MCMC failed to converge or was singular.
    NumericalFailure(String),
    /// Binary or CSV parsing error.
    ParseError(String),
}

impl fmt::Display for MmqregError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
            Self::NonFiniteData(msg) => write!(f, "non-finite or invalid data: {msg}"),
            Self::NumericalFailure(msg) => write!(f, "numerical failure: {msg}"),
            Self::ParseError(msg) => write!(f, "parse error: {msg}"),
        }
    }
}

impl std::error::Error for MmqregError {}
