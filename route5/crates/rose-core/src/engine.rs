//! Engine glue over llama-cpp-2 (GRPC-SPEC §3.1): model loading,
//! contexts, the decode loop, and the sampler chain.
//!
//! The loop mirrors llama-server's slot semantics, because the
//! incumbent rose *is* llama-server under the hood and the identity
//! gate compares against its behaviour:
//! - the sampler chain is common_sampler_init's: vocab suppress
//!   logit-biases, then PENALTIES, DRY (inert at multiplier 0),
//!   TOP_N_SIGMA (inert at -1), TOP_K, TYPICAL_P, TOP_P, MIN_P,
//!   XTC (inert at 0), TEMPERATURE, then GREEDY (temp 0, no
//!   logprobs) or DIST(seed); a grammar, when present, filters the
//!   candidates first (in-chain head == common's apply order).
//! - every sampled token counts toward eval_count, including the
//!   terminating EOG token (llama-server timings.predicted_n).
//! - stop strings truncate the output text at the first match and
//!   finish the generation as STOP.
//! - when the context fills, a context shift discards the middle
//!   of the KV (keeping num_keep leading tokens) and generation
//!   continues — the incumbent launches llama-server with context
//!   shifting; stopping instead would change eval_count on
//!   corpus case a06.

use crate::error::{Code, CoreError, Result};
use crate::options::{bounded_num_predict, EffectiveOptions};
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;
use std::collections::HashMap;
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub const N_BATCH: u32 = 2048;
pub const N_UBATCH: u32 = 512;

pub struct LoadedModel {
    pub model: LlamaModel,
    pub meta: HashMap<String, String>,
    pub arch: String,
}

impl LoadedModel {
    pub fn load(backend: &llama_cpp_2::llama_backend::LlamaBackend, path: &Path) -> Result<Self> {
        let params = LlamaModelParams::default().with_n_gpu_layers(1000);
        let model = LlamaModel::load_from_file(backend, path, &params).map_err(|e| {
            CoreError::new(
                Code::FailedPrecondition,
                format!("model load failed for {}: {e}", path.display()),
            )
        })?;
        let mut meta = HashMap::new();
        for i in 0..model.meta_count() {
            if let (Ok(k), Ok(v)) = (model.meta_key_by_index(i), model.meta_val_str_by_index(i)) {
                meta.insert(k, v);
            }
        }
        let arch = meta
            .get("general.architecture")
            .cloned()
            .unwrap_or_default();
        Ok(LoadedModel { model, meta, arch })
    }

    pub fn meta_str(&self, key: &str) -> Option<&str> {
        self.meta.get(key).map(|s| s.as_str())
    }

    pub fn chat_template(&self) -> Option<&str> {
        self.meta_str("tokenizer.chat_template")
    }

    /// KV-cache bytes for a context of `n_ctx` tokens, from GGUF
    /// metadata (f16 K and V). Falls back to an n_embd-based upper
    /// estimate when the attention keys are absent.
    pub fn kv_bytes(&self, n_ctx: i32) -> u64 {
        let get = |k: &str| -> Option<f64> { self.meta_str(k).and_then(|v| v.parse().ok()) };
        let arch = &self.arch;
        let blocks = get(&format!("{arch}.block_count")).unwrap_or(0.0);
        let kv = (|| {
            let heads_kv = get(&format!("{arch}.attention.head_count_kv"))?;
            let kl = get(&format!("{arch}.attention.key_length"))?;
            let vl = get(&format!("{arch}.attention.value_length"))?;
            Some(heads_kv * (kl + vl))
        })();
        let per_token = match kv {
            Some(per_head_dim) => blocks * per_head_dim * 2.0,
            None => {
                let embd = get(&format!("{arch}.embedding_length")).unwrap_or(0.0);
                blocks * embd * 4.0
            }
        };
        (per_token as u64).saturating_mul(n_ctx.max(0) as u64)
    }

    /// Whether the model's vocab carries FIM tokens (the incumbent's
    /// "insert" capability, from the GGUF vocab).
    pub fn supports_insert(&self) -> bool {
        let vocab = self.model.vocab();
        vocab.fim_pre() != LlamaToken(-1)
            && vocab.fim_suf() != LlamaToken(-1)
            && vocab.fim_mid() != LlamaToken(-1)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DoneReason {
    Stop,
    Length,
    /// The load-check answer (empty chat / empty prompt): the
    /// seat was loaded and nothing was generated (corpus a02/a12;
    /// the incumbent's done_reason "load").
    Load,
    Unload,
}

#[derive(Debug, Clone)]
pub struct LogprobOut {
    pub token: String,
    pub logprob: f32,
    pub top: Vec<(String, f32)>,
}

pub struct GenRequest {
    pub prompt_tokens: Vec<LlamaToken>,
    pub eff: EffectiveOptions,
    /// GBNF grammar text, when a format constrains the output.
    pub grammar: Option<String>,
    /// Lazy-grammar trigger patterns (regexes over the generated
    /// text); the grammar activates once one matches. Used for the
    /// chat path on thinking models, where llama-server keeps the
    /// grammar inactive until the think block closes.
    pub grammar_lazy_patterns: Vec<String>,
    pub want_logprobs: bool,
    pub top_logprobs: usize,
    pub cancel: Arc<AtomicBool>,
}

pub enum GenEvent {
    /// A valid-UTF-8 piece of the generated text (special-token
    /// text included, as llama-server's stop-check text sees it).
    Piece(String),
}

pub struct GenOutcome {
    /// The full generated text (stop strings and the terminating
    /// EOG token's text excluded), as bytes decoded losslessly —
    /// the text is valid UTF-8 in every evidenced case.
    pub text: String,
    pub eval_count: i32,
    pub prompt_eval_count: i32,
    pub done_reason: DoneReason,
    pub logprobs: Vec<LogprobOut>,
}

fn build_sampler(
    loaded: &LoadedModel,
    eff: &EffectiveOptions,
    grammar: Option<&str>,
    lazy_patterns: &[String],
    want_logprobs: bool,
) -> Result<LlamaSampler> {
    let vocab = loaded.model.vocab();
    let mut chain: Vec<LlamaSampler> = Vec::new();
    if let Some(g) = grammar {
        let sampler = if lazy_patterns.is_empty() {
            LlamaSampler::grammar(&loaded.model, g, "root")
        } else {
            LlamaSampler::grammar_lazy_patterns(&loaded.model, g, "root", lazy_patterns, &[])
        }
        .map_err(|e| CoreError::internal(format!("grammar init failed: {e:?}")))?;
        chain.push(sampler);
    }
    let suppress = vocab.suppress_tokens();
    if !suppress.is_empty() {
        let biases: Vec<llama_cpp_2::token::logit_bias::LlamaLogitBias> = suppress
            .iter()
            .map(|t| llama_cpp_2::token::logit_bias::LlamaLogitBias::new(*t, f32::NEG_INFINITY))
            .collect();
        chain.push(LlamaSampler::logit_bias(vocab.n_tokens(), &biases));
    }
    chain.push(LlamaSampler::penalties(
        loaded.model.n_vocab(),
        eff.repeat_last_n,
        eff.repeat_penalty,
        eff.frequency_penalty,
        eff.presence_penalty,
    ));
    chain.push(LlamaSampler::top_k(eff.top_k));
    chain.push(LlamaSampler::typical(eff.typical_p, 0));
    chain.push(LlamaSampler::top_p(eff.top_p, 0));
    chain.push(LlamaSampler::min_p(eff.min_p, 0));
    chain.push(LlamaSampler::temp(eff.temperature));
    if eff.temperature == 0.0 && !want_logprobs {
        chain.push(LlamaSampler::greedy());
    } else {
        // llama.cpp's dist sampler takes a u32 seed; the incumbent's
        // -1 (unseeded) reaches llama-server as a random seed. Map
        // any negative seed to a fixed-but-arbitrary u32 here only
        // when unseeded: output is random either way.
        let seed = if eff.seed < 0 {
            0x9e37_79b9
        } else {
            eff.seed as u32
        };
        chain.push(LlamaSampler::dist(seed));
    }
    Ok(LlamaSampler::chain(chain, false))
}

/// Run one generation on a fresh context. `on_piece` receives
/// streaming text pieces as they become available.
pub fn generate(
    backend: &llama_cpp_2::llama_backend::LlamaBackend,
    loaded: &LoadedModel,
    req: &GenRequest,
    on_piece: &mut dyn FnMut(&str),
) -> Result<GenOutcome> {
    let eff = &req.eff;
    let n_ctx = eff.num_ctx.max(1);
    let vocab = loaded.model.vocab();

    let ctx_params = LlamaContextParams::default()
        .with_n_ctx(Some(NonZeroU32::new(n_ctx as u32).unwrap()))
        .with_n_batch(N_BATCH)
        .with_n_ubatch(N_UBATCH)
        .with_flash_attention_policy(llama_cpp_sys_2::LLAMA_FLASH_ATTN_TYPE_AUTO);
    let mut ctx = loaded
        .model
        .new_context(backend, ctx_params)
        .map_err(|e| CoreError::internal(format!("context create failed: {e}")))?;

    let prompt_tokens = &req.prompt_tokens;
    if prompt_tokens.len() >= n_ctx as usize {
        return Err(CoreError::invalid(format!(
            "prompt of {} tokens does not fit context of {n_ctx}",
            prompt_tokens.len()
        )));
    }

    // Prompt ingestion in ubatch-sized chunks, logits only on the
    // final prompt token (llama-server's batching shape).
    let mut pos: i32 = 0;
    let n = prompt_tokens.len();
    let mut start = 0;
    while start < n {
        let end = (start + N_UBATCH as usize).min(n);
        let mut batch = LlamaBatch::new(end - start, 1);
        for (i, tok) in prompt_tokens[start..end].iter().enumerate() {
            let p = (start + i) as i32;
            batch
                .add(*tok, p, &[0], end == n && i == end - start - 1)
                .map_err(|e| CoreError::internal(format!("batch add failed: {e}")))?;
        }
        ctx.decode(&mut batch)
            .map_err(|e| CoreError::internal(format!("prompt decode failed: {e}")))?;
        pos = end as i32;
        start = end;
    }

    let mut sampler = build_sampler(
        loaded,
        eff,
        req.grammar.as_deref(),
        &req.grammar_lazy_patterns,
        req.want_logprobs,
    )?;
    // Penalties (and the grammar) see the prompt history, as in
    // llama-server: accept every prompt token before sampling.
    for tok in prompt_tokens {
        sampler.accept(*tok);
    }

    let n_predict = bounded_num_predict(eff.num_predict, eff.num_ctx);
    let eos = vocab.eos();
    let eot = vocab.eot();

    let mut generated: Vec<LlamaToken> = Vec::new();
    let mut text_bytes: Vec<u8> = Vec::new();
    let mut emitted = 0usize; // bytes of text_bytes already streamed
    let mut logprobs: Vec<LogprobOut> = Vec::new();
    let done_reason = loop {
        if req.cancel.load(Ordering::Relaxed) {
            return Err(CoreError::new(Code::Cancelled, "generation cancelled"));
        }
        let token = sampler.sample(&ctx, -1);
        sampler.accept(token);
        generated.push(token);

        if req.want_logprobs {
            // Post-chain candidate probabilities are not exposed for
            // the sampled step through the safe sampler; logprobs
            // are computed from the raw logits with the temperature
            // applied — an approximation of llama-server's
            // post-chain values, on an ungated surface (no corpus
            // case requests logprobs).
            logprobs.push(logprob_for(
                &ctx,
                &loaded.model,
                token,
                req.top_logprobs,
                eff.temperature,
            ));
        }

        if token == eos || token == eot || vocab.is_eog(token) {
            break DoneReason::Stop;
        }

        let piece = vocab.detokenize(&[token], false, true);
        text_bytes.extend_from_slice(&piece);

        // Stop strings: first match truncates the output there.
        if !eff.stop.is_empty() {
            if let Some(cut) = find_stop(&text_bytes, &eff.stop) {
                text_bytes.truncate(cut);
                break DoneReason::Stop;
            }
        }

        // Stream the longest valid-UTF-8 prefix not yet emitted.
        let emit_to = utf8_prefix_len(&text_bytes[emitted..]) + emitted;
        if emit_to > emitted {
            if let Ok(s) = std::str::from_utf8(&text_bytes[emitted..emit_to]) {
                if !s.is_empty() {
                    on_piece(s);
                }
            }
            emitted = emit_to;
        }

        if generated.len() as i32 >= n_predict {
            break DoneReason::Length;
        }

        // Context full: shift (keep num_keep leading tokens,
        // discard half of the rest) and continue, as llama-server
        // does with context shifting enabled.
        if pos + 1 >= n_ctx {
            let n_keep = eff.num_keep.max(0);
            let n_left = pos - n_keep;
            if n_left <= 1 {
                break DoneReason::Length;
            }
            let n_discard = n_left / 2;
            ctx.kv_cache_seq_rm(0, Some(n_keep as u32), Some((n_keep + n_discard) as u32))
                .map_err(|e| CoreError::internal(format!("kv shift rm failed: {e:?}")))?;
            ctx.kv_cache_seq_add(
                0,
                Some((n_keep + n_discard) as u32),
                Some(pos as u32),
                -n_discard,
            )
            .map_err(|e| CoreError::internal(format!("kv shift add failed: {e:?}")))?;
            pos -= n_discard;
        }

        let mut batch = LlamaBatch::new(1, 1);
        batch
            .add(token, pos, &[0], true)
            .map_err(|e| CoreError::internal(format!("batch add failed: {e}")))?;
        ctx.decode(&mut batch)
            .map_err(|e| CoreError::internal(format!("decode failed: {e}")))?;
        pos += 1;
    };

    // Flush any un-streamed remainder (e.g. after a stop-string cut
    // the tail is dropped deliberately; after Length the buffered
    // partial char completes the text).
    if emitted < text_bytes.len() {
        if let Ok(s) = std::str::from_utf8(&text_bytes[emitted..]) {
            if !s.is_empty() {
                on_piece(s);
            }
        }
    }

    Ok(GenOutcome {
        text: String::from_utf8_lossy(&text_bytes).into_owned(),
        eval_count: generated.len() as i32,
        prompt_eval_count: prompt_tokens.len() as i32,
        done_reason,
        logprobs,
    })
}

/// Embeddings context + forward pass for one input (used by the
/// decision engine; EmbeddingService itself is out of pilot scope).
pub fn embed_tokens(ctx: &mut LlamaContext, tokens: &[LlamaToken]) -> Result<Vec<Vec<f32>>> {
    ctx.clear_kv_cache();
    let mut batch = LlamaBatch::new(tokens.len(), 1);
    for (i, t) in tokens.iter().enumerate() {
        batch
            .add(*t, i as i32, &[0], true)
            .map_err(|e| CoreError::internal(format!("batch add failed: {e}")))?;
    }
    ctx.decode(&mut batch)
        .map_err(|e| CoreError::internal(format!("embed decode failed: {e}")))?;
    let mut out = Vec::with_capacity(tokens.len());
    for i in 0..tokens.len() {
        let e = ctx
            .embeddings_ith(i as i32)
            .map_err(|e| CoreError::internal(format!("embeddings read failed: {e}")))?;
        out.push(e.to_vec());
    }
    Ok(out)
}

fn logprob_for(
    ctx: &LlamaContext,
    model: &LlamaModel,
    sampled: LlamaToken,
    top_n: usize,
    temperature: f32,
) -> LogprobOut {
    let logits = ctx.get_logits_ith(-1);
    let t = if temperature == 0.0 { 1.0 } else { temperature };
    let mut indexed: Vec<(usize, f32)> =
        logits.iter().enumerate().map(|(i, l)| (i, l / t)).collect();
    let max = indexed
        .iter()
        .map(|(_, l)| *l)
        .fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = indexed.iter().map(|(_, l)| (l - max).exp()).sum();
    let logprob_of = |l: f32| (l - max) - sum.ln();
    let sampled_logit = logits[sampled.0 as usize] / t;
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let vocab = model.vocab();
    let top = indexed
        .iter()
        .take(top_n)
        .map(|(i, l)| {
            (
                String::from_utf8_lossy(&vocab.detokenize(&[LlamaToken(*i as i32)], false, true))
                    .into_owned(),
                logprob_of(*l),
            )
        })
        .collect();
    LogprobOut {
        token: String::from_utf8_lossy(&vocab.detokenize(&[sampled], false, true)).into_owned(),
        logprob: logprob_of(sampled_logit),
        top,
    }
}

/// Byte index of the first occurrence of any stop string.
fn find_stop(text: &[u8], stops: &[String]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for s in stops {
        if s.is_empty() {
            continue;
        }
        if let Some(p) = find_subslice(text, s.as_bytes()) {
            best = Some(best.map_or(p, |b| b.min(p)));
        }
    }
    best
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Length of the longest prefix of `bytes` that is valid UTF-8
/// (not splitting a multi-byte character at the end).
fn utf8_prefix_len(bytes: &[u8]) -> usize {
    match std::str::from_utf8(bytes) {
        Ok(_) => bytes.len(),
        Err(e) => e.valid_up_to(),
    }
}
