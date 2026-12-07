//! Route-5 owned core (GRPC-SPEC §3.1): engine glue, seat
//! manager, prompt machinery, decision engine.
//!
//! All engine state lives on one engine thread (llama contexts
//! are single-owner); adapters submit jobs over a channel and
//! receive events back. The core is transport-agnostic: adapters
//! translate between their wire types and these domain types.
//! Adding an adapter is a registration against this surface,
//! never core surgery.

pub mod decision;
pub mod engine;
pub mod error;
pub mod options;
pub mod parse;
pub mod prompt;
pub mod sidecar;
pub mod store;

pub use decision::{DecisionEngine, QuestionIn};
use engine::GenRequest;
pub use engine::{DoneReason, LoadedModel};
use error::{Code, CoreError, Result};
use llama_cpp_2::llama_backend::LlamaBackend;
use options::{
    overlay_generation_defaults, overlay_request, overlay_seat_params, EffectiveOptions, OptionsIn,
};
use prompt::{ChatMessageIn, ToolCallIn, ToolDefIn};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};
use store::{SeatInfo, Store};

pub use decision::{AnswerOut, QuestionKind};
pub use engine::LogprobOut;

/// The vendored llama.cpp commit the bindings pin carries:
/// ggml-org/llama.cpp 631109b3 = tag b11351, swapped into the
/// vendored llama-cpp-sys-2 (bindings rev feebf11b) for the
/// STUDY §4 parity phase — the build the replay corpus was
/// recorded against.
pub const ENGINE_COMMIT: &str = "631109b34da437a3c4a5ebd75091d677671392e3";
pub const CORE_VERSION: &str = "0.1.0";

/// Fixed compute allowance per resident seat in the fit
/// arithmetic (CUDA context + compute buffers), stated in the
/// pilot record.
pub const COMPUTE_ALLOWANCE_BYTES: u64 = 768 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct CoreConfig {
    pub store_root: PathBuf,
    /// Seat context size when neither seat nor request sets one
    /// (the incumbent's envconfig default tier on the gate GPU).
    pub default_num_ctx: i32,
    pub keep_alive: Duration,
    pub device_total_bytes: u64,
    pub decision_model_path: Option<PathBuf>,
    pub decision_model_name: String,
}

impl Default for CoreConfig {
    fn default() -> Self {
        CoreConfig {
            store_root: PathBuf::from(std::env::var("ROSE_MODELS").unwrap_or_else(|_| {
                let home = std::env::var("HOME").unwrap_or_default();
                format!("{home}/.local/share/rose/models")
            })),
            default_num_ctx: 4096,
            keep_alive: Duration::from_secs(1800),
            device_total_bytes: 0,
            decision_model_path: None,
            decision_model_name: String::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    None,
    Json,
    JsonSchema,
}

#[derive(Debug, Clone)]
pub struct ChatRequestIn {
    pub model: String,
    pub messages: Vec<ChatMessageIn>,
    pub tools: Vec<ToolDefIn>,
    pub options: OptionsIn,
    pub think: Option<bool>,
    pub format: Format,
    pub format_schema_json: String,
    pub logprobs: bool,
    pub top_logprobs: i32,
}

#[derive(Debug, Clone)]
pub struct GenerateRequestIn {
    pub model: String,
    pub prompt: String,
    pub suffix: String,
    pub options: OptionsIn,
    pub format: Format,
    pub format_schema_json: String,
}

#[derive(Debug, Clone)]
pub struct ChatOutcome {
    pub model: String,
    pub content: String,
    pub thinking: String,
    pub tool_calls: Vec<ToolCallIn>,
    pub done_reason: DoneReason,
    pub usage: Option<(i32, i32)>, // (prompt_eval_count, eval_count)
    pub logprobs: Vec<LogprobOut>,
}

#[derive(Debug, Clone)]
pub struct GenerateOutcome {
    pub model: String,
    pub response: String,
    pub done_reason: DoneReason,
    pub usage: Option<(i32, i32)>,
}

pub enum ChatEvent {
    Piece(String),
    Final(Result<ChatOutcome>),
}

pub enum GenerateEvent {
    Piece(String),
    Final(Result<GenerateOutcome>),
}

#[derive(Debug, Clone)]
pub struct SeatStatusOut {
    pub model: String,
    pub state: &'static str,
    pub vram_bytes: u64,
    pub fit_detail: String,
}

#[derive(Debug, Clone)]
pub struct ResidentSeatOut {
    pub model: String,
    pub state: &'static str,
    pub size_bytes: u64,
    pub vram_bytes: u64,
    pub expires_at_unix_ms: i64,
}

/// What `describe_decision` reports: (model name, arch, dtype,
/// temperature table, output embedding width).
pub type DecisionDescription = (String, String, String, Vec<(String, f64)>, i32);

enum Job {
    Chat {
        req: ChatRequestIn,
        cancel: Arc<AtomicBool>,
        events: mpsc::Sender<ChatEvent>,
    },
    Generate {
        req: GenerateRequestIn,
        cancel: Arc<AtomicBool>,
        events: mpsc::Sender<GenerateEvent>,
    },
    LoadSeat {
        model: String,
        num_ctx: Option<i32>,
        reply: mpsc::Sender<Result<SeatStatusOut>>,
    },
    UnloadSeat {
        model: String,
        reply: mpsc::Sender<Result<SeatStatusOut>>,
    },
    Residency {
        reply: mpsc::Sender<Result<(Vec<ResidentSeatOut>, u64, u64)>>,
    },
    ListModels {
        reply: mpsc::Sender<Vec<SeatInfo>>,
    },
    ShowModel {
        model: String,
        reply: mpsc::Sender<Result<(SeatInfo, String, String)>>,
    },
    Score {
        state: serde_json::Value,
        questions: Vec<QuestionIn>,
        reply: mpsc::Sender<Result<(String, Vec<AnswerOut>, i32)>>,
    },
    DescribeDecision {
        reply: mpsc::Sender<Result<DecisionDescription>>,
    },
}

/// The adapter-facing core handle.
pub struct Core {
    tx: mpsc::Sender<Job>,
}

impl Core {
    pub fn start(config: CoreConfig) -> Result<Core> {
        let (tx, rx) = mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name("rose5-engine".into())
            .spawn(move || {
                let mut engine = match Engine::new(config) {
                    Ok(e) => e,
                    Err(err) => {
                        tracing::error!("engine init failed: {err}");
                        return;
                    }
                };
                loop {
                    match rx.recv_timeout(Duration::from_secs(5)) {
                        Ok(job) => engine.handle(job),
                        Err(mpsc::RecvTimeoutError::Timeout) => engine.maintenance(),
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                }
            })
            .map_err(|e| CoreError::internal(format!("engine thread spawn failed: {e}")))?;
        Ok(Core { tx })
    }

    pub fn chat(&self, req: ChatRequestIn, cancel: Arc<AtomicBool>) -> mpsc::Receiver<ChatEvent> {
        let (events, rx) = mpsc::channel();
        let _ = self.tx.send(Job::Chat {
            req,
            cancel,
            events,
        });
        rx
    }

    pub fn generate(
        &self,
        req: GenerateRequestIn,
        cancel: Arc<AtomicBool>,
    ) -> mpsc::Receiver<GenerateEvent> {
        let (events, rx) = mpsc::channel();
        let _ = self.tx.send(Job::Generate {
            req,
            cancel,
            events,
        });
        rx
    }

    fn call<T>(&self, job: impl FnOnce(mpsc::Sender<Result<T>>) -> Job) -> Result<T> {
        let (reply, rx) = mpsc::channel();
        self.tx
            .send(job(reply))
            .map_err(|_| CoreError::new(Code::Unavailable, "engine thread is gone"))?;
        rx.recv()
            .map_err(|_| CoreError::new(Code::Unavailable, "engine thread dropped the request"))?
    }

    pub fn load_seat(&self, model: &str, num_ctx: Option<i32>) -> Result<SeatStatusOut> {
        let model = model.to_string();
        self.call(|reply| Job::LoadSeat {
            model,
            num_ctx,
            reply,
        })
    }

    pub fn unload_seat(&self, model: &str) -> Result<SeatStatusOut> {
        let model = model.to_string();
        self.call(|reply| Job::UnloadSeat { model, reply })
    }

    pub fn residency(&self) -> Result<(Vec<ResidentSeatOut>, u64, u64)> {
        self.call(|reply| Job::Residency { reply })
    }

    pub fn list_models(&self) -> Vec<SeatInfo> {
        let (reply, rx) = mpsc::channel();
        if self.tx.send(Job::ListModels { reply }).is_err() {
            return Vec::new();
        }
        rx.recv().unwrap_or_default()
    }

    pub fn show_model(&self, model: &str) -> Result<(SeatInfo, String, String)> {
        let model = model.to_string();
        self.call(|reply| Job::ShowModel { model, reply })
    }

    pub fn score(
        &self,
        state: serde_json::Value,
        questions: Vec<QuestionIn>,
    ) -> Result<(String, Vec<AnswerOut>, i32)> {
        self.call(|reply| Job::Score {
            state,
            questions,
            reply,
        })
    }

    pub fn describe_decision(&self) -> Result<DecisionDescription> {
        self.call(|reply| Job::DescribeDecision { reply })
    }
}

struct ResidentSeat {
    info: SeatInfo,
    loaded: LoadedModel,
    vram_bytes: u64,
    last_used: Instant,
    expires_at: Option<Instant>,
}

struct Engine {
    backend: LlamaBackend,
    store: Store,
    config: CoreConfig,
    seats: HashMap<(String, i32), ResidentSeat>,
    decision: Option<DecisionEngine>,
}

impl Engine {
    fn new(config: CoreConfig) -> Result<Engine> {
        let backend = LlamaBackend::init()
            .map_err(|e| CoreError::internal(format!("llama backend init failed: {e}")))?;
        let store = Store::open(&config.store_root)?;
        let mut engine = Engine {
            backend,
            store,
            config,
            seats: HashMap::new(),
            decision: None,
        };
        if let Some(path) = engine.config.decision_model_path.clone() {
            let loaded = LoadedModel::load(&engine.backend, &path)?;
            let name = engine.config.decision_model_name.clone();
            engine.decision = Some(DecisionEngine::load(&engine.backend, loaded, name)?);
        }
        Ok(engine)
    }

    fn maintenance(&mut self) {
        let now = Instant::now();
        self.seats
            .retain(|_, s| s.expires_at.map(|e| e > now).unwrap_or(true));
    }

    fn handle(&mut self, job: Job) {
        match job {
            Job::Chat {
                req,
                cancel,
                events,
            } => {
                let result = self.run_chat(&req, &cancel, &events);
                let _ = events.send(ChatEvent::Final(result));
            }
            Job::Generate {
                req,
                cancel,
                events,
            } => {
                let result = self.run_generate(&req, &cancel, &events);
                let _ = events.send(GenerateEvent::Final(result));
            }
            Job::LoadSeat {
                model,
                num_ctx,
                reply,
            } => {
                let _ = reply.send(self.load_seat(&model, num_ctx));
            }
            Job::UnloadSeat { model, reply } => {
                let _ = reply.send(self.unload_seat(&model));
            }
            Job::Residency { reply } => {
                let _ = reply.send(Ok(self.residency()));
            }
            Job::ListModels { reply } => {
                let _ = reply.send(self.store.list().into_iter().cloned().collect());
            }
            Job::ShowModel { model, reply } => {
                let _ = reply.send(self.show_model(&model));
            }
            Job::Score {
                state,
                questions,
                reply,
            } => {
                let _ = reply.send(self.score(state, &questions));
            }
            Job::DescribeDecision { reply } => {
                let _ = reply.send(self.describe_decision());
            }
        }
    }

    /// Resolve the effective options up to the seat variant's
    /// num_ctx (defaults → seat params → request), the part of the
    /// chain that does not need the loaded model.
    fn pre_options(&self, info: &SeatInfo, req: &OptionsIn) -> EffectiveOptions {
        let mut eff = options::default_options();
        overlay_seat_params(&mut eff, &info.params);
        overlay_request(&mut eff, req);
        if eff.num_ctx <= 0 {
            eff.num_ctx = self.config.default_num_ctx;
        }
        eff
    }

    /// The full chain once the model is loaded: generation
    /// defaults slide in under seat params and request options.
    fn full_options(
        &self,
        info: &SeatInfo,
        loaded: &LoadedModel,
        req: &OptionsIn,
    ) -> EffectiveOptions {
        let mut eff = options::default_options();
        overlay_generation_defaults(&mut eff, &|k| loaded.meta_str(k).map(str::to_string));
        overlay_seat_params(&mut eff, &info.params);
        overlay_request(&mut eff, req);
        if eff.num_ctx <= 0 {
            eff.num_ctx = self.config.default_num_ctx;
        }
        eff
    }

    fn fit_detail(&self, info: &SeatInfo, num_ctx: i32, kv: u64, needed: u64) -> String {
        format!(
            "weights {} B + KV(ctx {num_ctx}) {} B + compute allowance {} B = {needed} B against device total {} B (resident seats hold {} B)",
            info.size_bytes,
            kv,
            COMPUTE_ALLOWANCE_BYTES,
            self.config.device_total_bytes,
            self.resident_vram(),
        )
    }

    fn resident_vram(&self) -> u64 {
        self.seats.values().map(|s| s.vram_bytes).sum()
    }

    /// Ensure the (tag, num_ctx) variant is resident; returns the
    /// seat key. Loading a variant evicts other variants of the
    /// same tag (the incumbent's reload semantics). A load that
    /// cannot fit fails FAILED_PRECONDITION with the arithmetic —
    /// never a silent CPU offload.
    fn ensure_seat(&mut self, info: &SeatInfo, num_ctx: i32) -> Result<(String, i32)> {
        self.maintenance();
        let key = (info.tag.clone(), num_ctx);
        if self.seats.contains_key(&key) {
            self.touch(&key);
            return Ok(key);
        }
        // Reload semantics: other variants of this tag go.
        let others: Vec<(String, i32)> = self
            .seats
            .keys()
            .filter(|k| k.0 == info.tag && k.1 != num_ctx)
            .cloned()
            .collect();
        for k in others {
            self.seats.remove(&k);
        }
        let loaded = LoadedModel::load(&self.backend, &info.blob_path)?;
        let kv = loaded.kv_bytes(num_ctx);
        let needed = info.size_bytes + kv + COMPUTE_ALLOWANCE_BYTES;
        if self.config.device_total_bytes > 0
            && self.resident_vram() + needed > self.config.device_total_bytes
        {
            return Err(CoreError::new(
                Code::FailedPrecondition,
                format!(
                    "seat {} does not fit: {}",
                    info.tag,
                    self.fit_detail(info, num_ctx, kv, needed)
                ),
            ));
        }
        let vram = needed;
        let now = Instant::now();
        self.seats.insert(
            key.clone(),
            ResidentSeat {
                info: info.clone(),
                loaded,
                vram_bytes: vram,
                last_used: now,
                expires_at: Some(now + self.config.keep_alive),
            },
        );
        Ok(key)
    }

    fn touch(&mut self, key: &(String, i32)) {
        if let Some(seat) = self.seats.get_mut(key) {
            seat.last_used = Instant::now();
            seat.expires_at = Some(seat.last_used + self.config.keep_alive);
        }
    }

    fn load_seat(&mut self, model: &str, num_ctx: Option<i32>) -> Result<SeatStatusOut> {
        let info = self.store.lookup(model)?.clone();
        let nctx = num_ctx.unwrap_or_else(|| {
            let mut eff = options::default_options();
            overlay_seat_params(&mut eff, &info.params);
            if eff.num_ctx <= 0 {
                self.config.default_num_ctx
            } else {
                eff.num_ctx
            }
        });
        let key = self.ensure_seat(&info, nctx)?;
        let seat = &self.seats[&key];
        Ok(SeatStatusOut {
            model: info.tag.clone(),
            state: "RESIDENT",
            vram_bytes: seat.vram_bytes,
            fit_detail: self.fit_detail(&info, nctx, seat.loaded.kv_bytes(nctx), seat.vram_bytes),
        })
    }

    fn unload_seat(&mut self, model: &str) -> Result<SeatStatusOut> {
        let info = self.store.lookup(model)?.clone();
        let keys: Vec<(String, i32)> = self
            .seats
            .keys()
            .filter(|k| k.0 == info.tag)
            .cloned()
            .collect();
        for k in keys {
            self.seats.remove(&k);
        }
        Ok(SeatStatusOut {
            model: info.tag.clone(),
            state: "UNLOADED",
            vram_bytes: 0,
            fit_detail: String::new(),
        })
    }

    fn residency(&mut self) -> (Vec<ResidentSeatOut>, u64, u64) {
        self.maintenance();
        let mut out: Vec<ResidentSeatOut> = self
            .seats
            .values()
            .map(|s| ResidentSeatOut {
                model: s.info.tag.clone(),
                state: "RESIDENT",
                size_bytes: s.info.size_bytes,
                vram_bytes: s.vram_bytes,
                expires_at_unix_ms: s
                    .expires_at
                    .map(|e| {
                        let now = Instant::now();
                        let delta = e.saturating_duration_since(now).as_millis() as i64;
                        unix_now_ms() + delta
                    })
                    .unwrap_or(0),
            })
            .collect();
        out.sort_by(|a, b| a.model.cmp(&b.model));
        let held = self.resident_vram();
        (
            out,
            self.config.device_total_bytes,
            self.config.device_total_bytes.saturating_sub(held),
        )
    }

    fn show_model(&mut self, model: &str) -> Result<(SeatInfo, String, String)> {
        let info = self.store.lookup(model)?.clone();
        // Template + full metadata from rose's metadata cache when
        // present (the incumbent's own cache of the GGUF kv set);
        // the loaded model, when resident, is authoritative.
        if let Some(seat) = self.seats.values().find(|s| s.info.tag == info.tag) {
            let template = seat.loaded.chat_template().unwrap_or_default().to_string();
            let metadata = serde_json::to_string(&seat.loaded.meta).unwrap_or_else(|_| "{}".into());
            return Ok((info, template, metadata));
        }
        let hex = info.digest.trim_start_matches("sha256:");
        let cached = std::fs::read_dir(self.store.root().join("metadata"))
            .ok()
            .and_then(|rd| {
                rd.flatten().find_map(|e| {
                    let name = e.file_name().to_string_lossy().into_owned();
                    if name.contains(hex) {
                        std::fs::read_to_string(e.path()).ok()
                    } else {
                        None
                    }
                })
            });
        let (mut template, mut metadata) = (String::new(), "{}".to_string());
        if let Some(text) = cached {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                if let Some(kv) = v.get("kv") {
                    template = kv
                        .get("tokenizer.chat_template")
                        .and_then(|t| t.as_str())
                        .unwrap_or_default()
                        .to_string();
                    metadata = serde_json::to_string(kv).unwrap_or_else(|_| "{}".into());
                }
            }
        }
        Ok((info, template, metadata))
    }

    fn score(
        &mut self,
        state: serde_json::Value,
        questions: &[QuestionIn],
    ) -> Result<(String, Vec<AnswerOut>, i32)> {
        let decision = self.decision.as_mut().ok_or_else(|| {
            CoreError::new(
                Code::Unavailable,
                "no decision model is bound to this instance",
            )
        })?;
        let (answers, input_tokens) = decision.score(&state, questions)?;
        Ok((decision.model_name.clone(), answers, input_tokens))
    }

    fn describe_decision(&mut self) -> Result<DecisionDescription> {
        let decision = self.decision.as_ref().ok_or_else(|| {
            CoreError::new(
                Code::Unavailable,
                "no decision model is bound to this instance",
            )
        })?;
        let (arch, dtype, temps, n_embd_out) = decision.describe();
        Ok((decision.model_name.clone(), arch, dtype, temps, n_embd_out))
    }

    fn run_chat(
        &mut self,
        req: &ChatRequestIn,
        cancel: &Arc<AtomicBool>,
        events: &mpsc::Sender<ChatEvent>,
    ) -> Result<ChatOutcome> {
        if req.top_logprobs > 20 {
            return Err(CoreError::invalid(
                "top_logprobs must be <= 20 (the incumbent's evidenced maximum)",
            ));
        }
        let info = self.store.lookup(&req.model)?.clone();
        // Empty messages: the incumbent's load check — load the
        // seat and answer done_reason "load" with no counts.
        if req.messages.is_empty() {
            let pre = self.pre_options(&info, &req.options);
            self.ensure_seat(&info, pre.num_ctx)?;
            return Ok(ChatOutcome {
                model: req.model.clone(),
                content: String::new(),
                thinking: String::new(),
                tool_calls: Vec::new(),
                done_reason: DoneReason::Load,
                usage: None,
                logprobs: Vec::new(),
            });
        }
        let pre = self.pre_options(&info, &req.options);
        let key = self.ensure_seat(&info, pre.num_ctx)?;
        if cancel.load(Ordering::Relaxed) {
            return Err(CoreError::new(
                Code::Unavailable,
                "request cancelled during load",
            ));
        }
        let seat = self.seats.get(&key).expect("seat just ensured");
        let loaded = &seat.loaded;
        let eff = self.full_options(&info, loaded, &req.options);

        let window = prompt::truncate_chat_messages(
            loaded,
            &req.messages,
            &req.tools,
            req.think,
            eff.num_ctx,
            true,
        )?;
        let rendered = prompt::apply_chat_template(loaded, &window, &req.tools, req.think)?;
        let starts_in_thinking = rendered.trim_end().ends_with("<think>");
        let prompt_tokens = prompt::tokenize_prompt(loaded, &rendered);

        let (grammar, lazy) = self.chat_grammar(req, starts_in_thinking, loaded)?;
        let gen_req = GenRequest {
            prompt_tokens,
            eff: eff.clone(),
            grammar,
            grammar_lazy_patterns: lazy,
            want_logprobs: req.logprobs,
            top_logprobs: req.top_logprobs.max(0) as usize,
            cancel: cancel.clone(),
        };
        let mut on_piece = |piece: &str| {
            let _ = events.send(ChatEvent::Piece(piece.to_string()));
        };
        let outcome = engine::generate(&self.backend, loaded, &gen_req, &mut on_piece)?;
        self.touch(&key);

        let parsed = parse::parse_output(&outcome.text, starts_in_thinking, &req.tools);
        let mut tool_calls = parsed.tool_calls;
        if !req.tools.is_empty() && tool_calls.is_empty() {
            tool_calls = parse::fenced_calls(&req.tools, &parsed.content);
            for tc in &mut tool_calls {
                tc.id = promoted_call_id();
            }
        } else {
            for tc in &mut tool_calls {
                tc.id = native_call_id();
            }
        }
        Ok(ChatOutcome {
            model: req.model.clone(),
            content: parsed.content,
            thinking: parsed.thinking,
            tool_calls,
            done_reason: outcome.done_reason,
            usage: Some((outcome.prompt_eval_count, outcome.eval_count)),
            logprobs: outcome.logprobs,
        })
    }

    fn run_generate(
        &mut self,
        req: &GenerateRequestIn,
        cancel: &Arc<AtomicBool>,
        events: &mpsc::Sender<GenerateEvent>,
    ) -> Result<GenerateOutcome> {
        let info = self.store.lookup(&req.model)?.clone();
        // The incumbent validates capabilities at schedule time,
        // before the load check: a suffix request against a seat
        // without the insert capability is refused even then.
        if !req.suffix.is_empty() && !store::supports_insert(&info) {
            return Err(CoreError::invalid(format!(
                "{} does not support insert",
                info.tag
            )));
        }
        if req.prompt.is_empty() {
            let pre = self.pre_options(&info, &req.options);
            self.ensure_seat(&info, pre.num_ctx)?;
            return Ok(GenerateOutcome {
                model: req.model.clone(),
                response: String::new(),
                done_reason: DoneReason::Load,
                usage: None,
            });
        }
        let pre = self.pre_options(&info, &req.options);
        let key = self.ensure_seat(&info, pre.num_ctx)?;
        if cancel.load(Ordering::Relaxed) {
            return Err(CoreError::new(
                Code::Unavailable,
                "request cancelled during load",
            ));
        }
        let seat = self.seats.get(&key).expect("seat just ensured");
        let loaded = &seat.loaded;
        let eff = self.full_options(&info, loaded, &req.options);

        let prompt_tokens = if !req.suffix.is_empty() {
            // Insert capability was validated above, before the
            // load check, as the incumbent does at schedule time.
            let vocab = loaded.model.vocab();
            let mut toks = vec![vocab.fim_pre()];
            toks.extend(vocab.tokenize(req.prompt.as_bytes(), true, true));
            toks.push(vocab.fim_suf());
            toks.extend(vocab.tokenize(req.suffix.as_bytes(), false, true));
            toks.push(vocab.fim_mid());
            toks
        } else if loaded.chat_template().is_some() {
            // The incumbent's chat-like flow for /api/generate
            // (server/routes.go): with no suffix and no custom
            // template, a bare prompt on a chat-template seat is
            // framed by the model's own chat template as a single
            // user turn — the recorded v03/v07 contexts are exactly
            // that framing, template-default system included — and
            // the prompt token count is the framed sequence's. The
            // pilot's first implementation fed and counted the raw
            // prompt instead: its counts diverged (want 15/41, got
            // 5/12), and because the replay stops at the first
            // diverging checkpoint, those cases' content was never
            // actually compared. This branch makes both the fed
            // sequence and the count the framed ones.
            let messages = vec![ChatMessageIn {
                role: "user".to_string(),
                content: req.prompt.clone(),
                ..Default::default()
            }];
            let window =
                prompt::truncate_chat_messages(loaded, &messages, &[], None, eff.num_ctx, true)?;
            let rendered = prompt::apply_chat_template(loaded, &window, &[], None)?;
            prompt::tokenize_prompt(loaded, &rendered)
        } else {
            prompt::prepare_completion_tokens(loaded, &req.prompt, eff.num_ctx, eff.num_keep, true)?
        };

        let grammar = match req.format {
            Format::None => None,
            Format::Json => Some(JSON_GRAMMAR.to_string()),
            Format::JsonSchema => Some(schema_to_grammar(&req.format_schema_json)?),
        };
        let gen_req = GenRequest {
            prompt_tokens,
            eff,
            grammar,
            grammar_lazy_patterns: Vec::new(),
            want_logprobs: false,
            top_logprobs: 0,
            cancel: cancel.clone(),
        };
        let mut on_piece = |piece: &str| {
            let _ = events.send(GenerateEvent::Piece(piece.to_string()));
        };
        let outcome = engine::generate(&self.backend, loaded, &gen_req, &mut on_piece)?;
        self.touch(&key);
        Ok(GenerateOutcome {
            model: req.model.clone(),
            response: outcome.text,
            done_reason: outcome.done_reason,
            usage: Some((outcome.prompt_eval_count, outcome.eval_count)),
        })
    }

    fn chat_grammar(
        &self,
        req: &ChatRequestIn,
        starts_in_thinking: bool,
        _loaded: &LoadedModel,
    ) -> Result<(Option<String>, Vec<String>)> {
        let grammar = match req.format {
            Format::None => None,
            Format::Json => Some(JSON_GRAMMAR.to_string()),
            Format::JsonSchema => Some(schema_to_grammar(&req.format_schema_json)?),
        };
        // On a thinking model llama-server keeps the grammar lazy
        // until the think block closes (its chat grammars carry
        // the think-end as a trigger); eager application would
        // forbid the think block itself (corpus v08).
        let lazy = if grammar.is_some() && starts_in_thinking {
            vec!["</think>".to_string()]
        } else {
            Vec::new()
        };
        Ok((grammar, lazy))
    }
}

/// llama.cpp's standard JSON grammar, as the incumbent forwards
/// it (llm/llama_server.go grammarJSON).
pub const JSON_GRAMMAR: &str = r#"
root   ::= object
value  ::= object | array | string | number | ("true" | "false" | "null") ws
object ::=
  "{" ws (
         string ":" ws value
    ("," ws string ":" ws value)*
  )? ws "}"
array  ::=
  "[" ws (
            value
    ("," ws value)*
  )? ws "]"
string ::=
  "\"" (
    [^"\\\x7F\x00-\x1F] |
    "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]) # escapes
  )* "\""
number ::= ("-"? ([0-9] | [1-9] [0-9]*)) ("." [0-9]+)? ([eE] [-+]? [0-9]+)?
# Optional space: by convention, applied in this grammar after literal chars when allowed
ws ::= ([ \t\n] ws)?
"#;

/// Convert a JSON Schema to GBNF via llama.cpp's own converter
/// (the sys crate's wrapper over common/json_schema_to_grammar).
pub fn schema_to_grammar(schema_json: &str) -> Result<String> {
    if schema_json.trim().is_empty() {
        return Err(CoreError::invalid("format_schema_json is empty"));
    }
    let schema = std::ffi::CString::new(schema_json)
        .map_err(|_| CoreError::invalid("format_schema_json contains a NUL byte"))?;
    let mut out: *mut std::ffi::c_char = std::ptr::null_mut();
    let status = unsafe {
        llama_cpp_sys_2::llama_rs_json_schema_to_grammar(schema.as_ptr(), false, &mut out)
    };
    if status != llama_cpp_sys_2::LLAMA_RS_STATUS_OK || out.is_null() {
        return Err(CoreError::invalid(
            "json_schema_to_grammar failed for format_schema_json",
        ));
    }
    let text = unsafe { std::ffi::CStr::from_ptr(out) }
        .to_string_lossy()
        .into_owned();
    unsafe { llama_cpp_sys_2::llama_rs_string_free(out) };
    Ok(text)
}

fn unix_now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// Ids are excluded from the corpus comparison (tolerance law);
/// shapes mimic the incumbent's two generators.
fn native_call_id() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut x = nanos as u64 ^ std::process::id() as u64;
    let mut out = String::with_capacity(32);
    const ALPHA: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    for _ in 0..32 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        out.push(ALPHA[(x % 62) as usize] as char);
    }
    out
}

fn promoted_call_id() -> String {
    format!("call_{}", &native_call_id()[..8])
}
