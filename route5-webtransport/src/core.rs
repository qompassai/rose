//! The core seam the adapter registers against.
//!
//! This mirrors the seam the tonic adapter consumes (GRPC-SPEC.md
//! §3.1: the adapter is a translation layer; no serving semantics
//! live in it). The pilot lane's core is the implementation of
//! record when it lands; until then this trait is the contract
//! and [`crate::fake::FakeCore`] is the deterministic stand-in the
//! transport proofs run against.
//!
//! If the pilot core's seam differs from this trait, the delta is
//! a named finding in WEBTRANSPORT-RECORD.md — the adapter adapts
//! to the seam, never the other way round.

use std::future::Future;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use tokio::sync::mpsc;

use crate::pb::{
    ChatChunk, ChatRequest, GetVersionRequest, GetVersionResponse, ListModelsRequest,
    ListModelsResponse, ShowModelRequest, ShowModelResponse,
};

/// Core error, mapped across the wire with a canonical code name
/// (GRPC-SPEC.md §3.5: no core error crosses as UNKNOWN).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreError {
    NotFound(String),
    InvalidArgument(String),
    Internal(String),
}

impl CoreError {
    /// Canonical code name carried in the error frame.
    pub fn code(&self) -> &'static str {
        match self {
            CoreError::NotFound(_) => "NOT_FOUND",
            CoreError::InvalidArgument(_) => "INVALID_ARGUMENT",
            CoreError::Internal(_) => "INTERNAL",
        }
    }

    /// Human-readable cause.
    pub fn message(&self) -> &str {
        match self {
            CoreError::NotFound(m) | CoreError::InvalidArgument(m) | CoreError::Internal(m) => m,
        }
    }
}

impl std::fmt::Display for CoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code(), self.message())
    }
}

impl std::error::Error for CoreError {}

/// The route-5 core surface this adapter serves: the read-only
/// model catalogue (unary) and streaming chat.
pub trait Core: Send + Sync + 'static {
    fn list_models(
        &self,
        req: ListModelsRequest,
    ) -> impl Future<Output = Result<ListModelsResponse, CoreError>> + Send;

    fn show_model(
        &self,
        req: ShowModelRequest,
    ) -> impl Future<Output = Result<ShowModelResponse, CoreError>> + Send;

    fn get_version(
        &self,
        req: GetVersionRequest,
    ) -> impl Future<Output = Result<GetVersionResponse, CoreError>> + Send;

    /// Streaming chat. Chunks are pushed into `tx` until the final
    /// chunk (done = true). `cancel` is set by the adapter when the
    /// client resets or drops the stream (GRPC-SPEC.md §3.3: a
    /// cancelled generation is a normal outcome, never an error);
    /// implementations stop at the next token boundary when it is
    /// set, release the sequence, and return `Ok(())`.
    fn chat(
        &self,
        req: ChatRequest,
        cancel: Arc<AtomicBool>,
        tx: mpsc::Sender<ChatChunk>,
    ) -> impl Future<Output = Result<(), CoreError>> + Send;
}
