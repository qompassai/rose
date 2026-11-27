//! Deterministic stand-in core for the transport proofs.
//!
//! NOT a serving core: fixed model catalogue, fixed version, and
//! chat chunks derived by a pure function of the request bytes,
//! so the same call made directly against the core and made over
//! WebTransport must produce byte-identical protobuf payloads —
//! that equality is the transport-identity gate.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::sync::mpsc;

use crate::core::{Core, CoreError};
use crate::pb::{
    ChatChunk, ChatRequest, DoneReason, GetVersionRequest, GetVersionResponse, ListModelsRequest,
    ListModelsResponse, ModelTag, ShowModelRequest, ShowModelResponse, Usage,
};

/// Observable chat statistics, so the cancellation proof can
/// assert the generation actually stopped early.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ChatStats {
    /// Chunks pushed before returning.
    pub produced: usize,
    /// True if the run ended because `cancel` was set.
    pub cancelled: bool,
}

/// The deterministic fake core.
#[derive(Debug, Default)]
pub struct FakeCore {
    stats: Mutex<ChatStats>,
}

impl FakeCore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Snapshot of the most recent chat run's statistics.
    pub fn chat_stats(&self) -> ChatStats {
        *self.stats.lock().expect("stats lock")
    }
}

/// FNV-1a over the request's salient bytes — deterministic across
/// processes and transports, no external dependencies.
fn request_hash(req: &ChatRequest) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |bytes: &[u8]| {
        for b in bytes {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    mix(req.model.as_bytes());
    for msg in &req.messages {
        mix(msg.content.as_bytes());
    }
    h
}

/// Total chunks a chat run produces: `max_tokens` when set
/// (clamped 1..=256), else 16.
fn total_chunks(req: &ChatRequest) -> usize {
    match req.options.as_ref().and_then(|o| o.max_tokens) {
        Some(n) if n > 0 => (n as usize).clamp(1, 256),
        _ => 16,
    }
}

/// Per-chunk delay so a mid-stream cancel is observable.
const CHUNK_DELAY: Duration = Duration::from_millis(15);

impl Core for FakeCore {
    async fn list_models(&self, _req: ListModelsRequest) -> Result<ListModelsResponse, CoreError> {
        Ok(ListModelsResponse {
            models: vec![
                ModelTag {
                    name: "seat-alpha".to_string(),
                    size_bytes: 4_096_000_000,
                    digest: "sha256:aaaa".to_string(),
                    parameter_summary: "4B Q4_K_M".to_string(),
                },
                ModelTag {
                    name: "seat-beta".to_string(),
                    size_bytes: 8_192_000_000,
                    digest: "sha256:bbbb".to_string(),
                    parameter_summary: "8B Q4_K_M".to_string(),
                },
            ],
        })
    }

    async fn show_model(&self, req: ShowModelRequest) -> Result<ShowModelResponse, CoreError> {
        let models = self.list_models(ListModelsRequest {}).await?.models;
        let tag = models
            .into_iter()
            .find(|m| m.name == req.name)
            .ok_or_else(|| CoreError::NotFound(format!("unknown seat: {}", req.name)))?;
        Ok(ShowModelResponse {
            details_json: format!("{{\"name\":\"{}\"}}", tag.name),
            tag: Some(tag),
        })
    }

    async fn get_version(&self, _req: GetVersionRequest) -> Result<GetVersionResponse, CoreError> {
        Ok(GetVersionResponse {
            version: "route5-webtransport-pilot/0.1.0".to_string(),
        })
    }

    async fn chat(
        &self,
        req: ChatRequest,
        cancel: Arc<AtomicBool>,
        tx: mpsc::Sender<ChatChunk>,
    ) -> Result<(), CoreError> {
        if req.top_logprobs > 20 {
            return Err(CoreError::InvalidArgument("top_logprobs > 20".to_string()));
        }
        let total = total_chunks(&req);
        let hash = request_hash(&req);
        let prompt_len = req
            .messages
            .last()
            .map(|m| m.content.len() as i32)
            .unwrap_or(0);
        {
            let mut s = self.stats.lock().expect("stats lock");
            *s = ChatStats::default();
        }
        for i in 0..total {
            if cancel.load(Ordering::SeqCst) {
                let mut s = self.stats.lock().expect("stats lock");
                s.cancelled = true;
                return Ok(());
            }
            tokio::time::sleep(CHUNK_DELAY).await;
            let last = i + 1 == total;
            let chunk = ChatChunk {
                content: format!("tok{i}:{:08x}", (hash >> (8 * (i % 8))) & 0xffff_ffff),
                done: last,
                done_reason: if last {
                    DoneReason::Stop as i32
                } else {
                    DoneReason::Unspecified as i32
                },
                usage: last.then_some(Usage {
                    prompt_eval_count: prompt_len,
                    eval_count: total as i32,
                }),
                ..Default::default()
            };
            {
                let mut s = self.stats.lock().expect("stats lock");
                s.produced += 1;
            }
            if tx.send(chunk).await.is_err() {
                // Receiver gone: same outcome as a cancel.
                let mut s = self.stats.lock().expect("stats lock");
                s.cancelled = true;
                return Ok(());
            }
        }
        Ok(())
    }
}
