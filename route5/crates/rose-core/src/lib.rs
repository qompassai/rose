//! Route-5 owned core (GRPC-SPEC §3.1): engine glue, seat manager,
//! prompt machinery, decision engine. No serving semantics live in
//! any adapter; adapters are translation layers over this crate.

use llama_cpp_2::llama_backend::LlamaBackend;

/// Smoke entry for the skeleton build: initialise the llama.cpp
/// backend once. Replaced by the real core surface as the build
/// proceeds.
pub fn backend_smoke() -> anyhow::Result<LlamaBackend> {
    Ok(LlamaBackend::init()?)
}
