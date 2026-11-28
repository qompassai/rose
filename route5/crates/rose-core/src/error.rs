//! Transport-agnostic error type for the core.
//!
//! The codes mirror gRPC status codes by design (GRPC-SPEC §3.2:
//! "no core error may cross the adapter as UNKNOWN"), but the core
//! itself names no transport: an adapter maps `Code` onto its own
//! status type one-to-one.

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Code {
    InvalidArgument,
    NotFound,
    FailedPrecondition,
    ResourceExhausted,
    Unavailable,
    Unimplemented,
    Internal,
    Cancelled,
    DeadlineExceeded,
}

#[derive(Debug, Clone)]
pub struct CoreError {
    pub code: Code,
    pub message: String,
}

impl CoreError {
    pub fn new(code: Code, message: impl Into<String>) -> Self {
        CoreError {
            code,
            message: message.into(),
        }
    }
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::new(Code::InvalidArgument, message)
    }
    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(Code::NotFound, message)
    }
    pub fn internal(message: impl Into<String>) -> Self {
        Self::new(Code::Internal, message)
    }
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.code, self.message)
    }
}

impl std::error::Error for CoreError {}

impl From<anyhow::Error> for CoreError {
    fn from(e: anyhow::Error) -> Self {
        CoreError::internal(format!("{e:#}"))
    }
}

pub type Result<T> = std::result::Result<T, CoreError>;
