//! rose5 — the route-5 server binary.
//!
//! ADAPTER REGISTRATION SEAM
//! -------------------------
//! The core (rose_core::Core) is transport-agnostic. Adapters
//! register against it in `register_adapters` below: today the
//! gRPC adapter is the one registration. A further adapter (the
//! WebTransport lane) adds exactly one more registration there —
//! it constructs its own listener and translates between its
//! wire types and the same core domain types. No core surgery:
//! the proto messages and the core surface were designed so the
//! same messages can ride any adapter.
//!
//! Pilot surfaces (GRPC-SPEC §3): UDS listener by default
//! (owner-only socket, reflection on), optional loopback TCP
//! (reflection off; ResidencyService only with --tcp-admin).
//! Health via grpc.health.v1 on every listener. Max inbound
//! message 32 MiB. Generation concurrency is bounded (default 8
//! in flight); excess load fails RESOURCE_EXHAUSTED (§3.3).

use rose_core::error::{Code, CoreError};
use rose_core::options::OptionsIn;
use rose_core::prompt::{ChatMessageIn, ToolCallIn, ToolDefIn};
use rose_core::{
    ChatEvent, ChatRequestIn, Core, CoreConfig, DoneReason, Format, GenerateEvent,
    GenerateRequestIn, QuestionIn, QuestionKind,
};
use rose_proto::v1 as pb;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Semaphore;
use tonic::transport::Server;
use tonic::{Request, Response, Status};

const MAX_MESSAGE_BYTES: usize = 32 * 1024 * 1024;

fn status_of(e: &CoreError) -> Status {
    let msg = e.message.clone();
    match e.code {
        Code::InvalidArgument => Status::invalid_argument(msg),
        Code::NotFound => Status::not_found(msg),
        Code::FailedPrecondition => Status::failed_precondition(msg),
        Code::ResourceExhausted => Status::resource_exhausted(msg),
        Code::Unavailable => Status::unavailable(msg),
        Code::Unimplemented => Status::unimplemented(msg),
        Code::Internal => Status::internal(msg),
        Code::Cancelled => Status::cancelled(msg),
        Code::DeadlineExceeded => Status::deadline_exceeded(msg),
    }
}

// ---------------------------------------------------------------------------
// Translation: proto <-> core domain types.

fn options_in(o: Option<pb::SamplingOptions>) -> OptionsIn {
    let Some(o) = o else {
        return OptionsIn::default();
    };
    OptionsIn {
        temperature: o.temperature,
        top_p: o.top_p,
        top_k: o.top_k,
        seed: o.seed,
        max_tokens: o.max_tokens,
        stop: o.stop,
        repeat_penalty: o.repeat_penalty,
        repeat_last_n: o.repeat_last_n,
        presence_penalty: o.presence_penalty,
        frequency_penalty: o.frequency_penalty,
        min_p: o.min_p,
        num_ctx: o.num_ctx,
        num_keep: o.num_keep,
        typical_p: o.typical_p,
    }
}

fn role_str(role: pb::Role) -> Result<&'static str, Status> {
    match role {
        pb::Role::System => Ok("system"),
        pb::Role::User => Ok("user"),
        pb::Role::Assistant => Ok("assistant"),
        pb::Role::Tool => Ok("tool"),
        pb::Role::Unspecified => Err(Status::invalid_argument("message role is unspecified")),
    }
}

fn message_in(m: pb::ChatMessage) -> Result<ChatMessageIn, Status> {
    Ok(ChatMessageIn {
        role: role_str(m.role())?.to_string(),
        content: m.content,
        tool_calls: m
            .tool_calls
            .into_iter()
            .map(|tc| ToolCallIn {
                id: tc.id,
                name: tc.name,
                arguments_json: tc.arguments_json,
            })
            .collect(),
        tool_call_id: m.tool_call_id,
    })
}

fn tool_call_pb(tc: &ToolCallIn) -> pb::ToolCall {
    pb::ToolCall {
        id: tc.id.clone(),
        name: tc.name.clone(),
        arguments_json: tc.arguments_json.clone(),
    }
}

fn done_reason_pb(r: DoneReason) -> pb::DoneReason {
    match r {
        DoneReason::Stop => pb::DoneReason::Stop,
        DoneReason::Length => pb::DoneReason::Length,
        DoneReason::Load => pb::DoneReason::Load,
        DoneReason::Unload => pb::DoneReason::Unload,
    }
}

fn format_in(f: pb::Format) -> Format {
    match f {
        pb::Format::Json => Format::Json,
        pb::Format::JsonSchema => Format::JsonSchema,
        pb::Format::Unspecified => Format::None,
    }
}

// ---------------------------------------------------------------------------
// Services.

struct Services {
    core: Arc<Core>,
    gate: Arc<Semaphore>,
    ceiling: Duration,
}

type BoxStream<T> = tokio_stream::wrappers::ReceiverStream<Result<T, Status>>;

#[tonic::async_trait]
impl pb::chat_service_server::ChatService for Services {
    type ChatStream = BoxStream<pb::ChatChunk>;

    async fn chat(
        &self,
        request: Request<pb::ChatRequest>,
    ) -> Result<Response<Self::ChatStream>, Status> {
        let permit = self
            .gate
            .clone()
            .try_acquire_owned()
            .map_err(|_| Status::resource_exhausted("generation queue is full"))?;
        let req = request.into_inner();
        let format = format_in(req.format());
        if req.top_logprobs > 20 {
            return Err(Status::invalid_argument(
                "top_logprobs must be <= 20 (the incumbent's evidenced maximum)",
            ));
        }
        let chat_req = ChatRequestIn {
            model: req.model,
            messages: req
                .messages
                .into_iter()
                .map(message_in)
                .collect::<Result<_, _>>()?,
            tools: req
                .tools
                .into_iter()
                .map(|t| ToolDefIn {
                    name: t.name,
                    description: t.description,
                    parameters_json: t.parameters_json,
                })
                .collect(),
            think: req.think,
            format,
            options: options_in(req.options),
            format_schema_json: req.format_schema_json,
            logprobs: req.logprobs,
            top_logprobs: req.top_logprobs,
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let deadline_hit = Arc::new(AtomicBool::new(false));
        {
            let cancel = cancel.clone();
            let deadline_hit = deadline_hit.clone();
            let ceiling = self.ceiling;
            tokio::spawn(async move {
                tokio::time::sleep(ceiling).await;
                deadline_hit.store(true, Ordering::Relaxed);
                cancel.store(true, Ordering::Relaxed);
            });
        }
        let core_rx = self.core.chat(chat_req, cancel.clone());
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<pb::ChatChunk, Status>>(16);
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let model = String::new();
            while let Ok(event) = core_rx.recv() {
                match event {
                    ChatEvent::Piece(piece) => {
                        let chunk = pb::ChatChunk {
                            model: model.clone(),
                            message: Some(pb::ChatMessage {
                                role: pb::Role::Assistant as i32,
                                content: piece,
                                tool_calls: Vec::new(),
                                tool_call_id: String::new(),
                                thinking: String::new(),
                            }),
                            done: false,
                            done_reason: pb::DoneReason::Unspecified as i32,
                            usage: None,
                            logprob: None,
                        };
                        if tx.blocking_send(Ok(chunk)).is_err() {
                            // Client disconnected: cancel at the
                            // next token boundary (§3.3).
                            cancel.store(true, Ordering::Relaxed);
                            break;
                        }
                    }
                    ChatEvent::Final(Ok(outcome)) => {
                        let chunk = pb::ChatChunk {
                            model: outcome.model.clone(),
                            message: Some(pb::ChatMessage {
                                role: pb::Role::Assistant as i32,
                                content: outcome.content.clone(),
                                tool_calls: outcome.tool_calls.iter().map(tool_call_pb).collect(),
                                tool_call_id: String::new(),
                                thinking: outcome.thinking.clone(),
                            }),
                            done: true,
                            done_reason: done_reason_pb(outcome.done_reason) as i32,
                            usage: outcome.usage.map(|(p, e)| pb::Usage {
                                prompt_eval_count: p,
                                eval_count: e,
                            }),
                            logprob: None,
                        };
                        let _ = tx.blocking_send(Ok(chunk));
                        break;
                    }
                    ChatEvent::Final(Err(e)) => {
                        let status = if deadline_hit.load(Ordering::Relaxed) {
                            Status::deadline_exceeded("generation deadline exceeded")
                        } else {
                            status_of(&e)
                        };
                        let _ = tx.blocking_send(Err(status));
                        break;
                    }
                }
            }
        });
        Ok(Response::new(tokio_stream::wrappers::ReceiverStream::new(
            rx,
        )))
    }
}

#[tonic::async_trait]
impl pb::generate_service_server::GenerateService for Services {
    type GenerateStream = BoxStream<pb::GenerateChunk>;

    async fn generate(
        &self,
        request: Request<pb::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        let permit = self
            .gate
            .clone()
            .try_acquire_owned()
            .map_err(|_| Status::resource_exhausted("generation queue is full"))?;
        let req = request.into_inner();
        let format = format_in(req.format());
        let gen_req = GenerateRequestIn {
            model: req.model,
            prompt: req.prompt,
            suffix: req.suffix,
            format,
            options: options_in(req.options),
            format_schema_json: req.format_schema_json,
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let deadline_hit = Arc::new(AtomicBool::new(false));
        {
            let cancel = cancel.clone();
            let deadline_hit = deadline_hit.clone();
            let ceiling = self.ceiling;
            tokio::spawn(async move {
                tokio::time::sleep(ceiling).await;
                deadline_hit.store(true, Ordering::Relaxed);
                cancel.store(true, Ordering::Relaxed);
            });
        }
        let core_rx = self.core.generate(gen_req, cancel.clone());
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<pb::GenerateChunk, Status>>(16);
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            while let Ok(event) = core_rx.recv() {
                match event {
                    GenerateEvent::Piece(piece) => {
                        let chunk = pb::GenerateChunk {
                            model: String::new(),
                            response: piece,
                            done: false,
                            done_reason: pb::DoneReason::Unspecified as i32,
                            usage: None,
                        };
                        if tx.blocking_send(Ok(chunk)).is_err() {
                            cancel.store(true, Ordering::Relaxed);
                            break;
                        }
                    }
                    GenerateEvent::Final(Ok(outcome)) => {
                        let chunk = pb::GenerateChunk {
                            model: outcome.model.clone(),
                            response: outcome.response.clone(),
                            done: true,
                            done_reason: done_reason_pb(outcome.done_reason) as i32,
                            usage: outcome.usage.map(|(p, e)| pb::Usage {
                                prompt_eval_count: p,
                                eval_count: e,
                            }),
                        };
                        let _ = tx.blocking_send(Ok(chunk));
                        break;
                    }
                    GenerateEvent::Final(Err(e)) => {
                        let status = if deadline_hit.load(Ordering::Relaxed) {
                            Status::deadline_exceeded("generation deadline exceeded")
                        } else {
                            status_of(&e)
                        };
                        let _ = tx.blocking_send(Err(status));
                        break;
                    }
                }
            }
        });
        Ok(Response::new(tokio_stream::wrappers::ReceiverStream::new(
            rx,
        )))
    }
}

#[tonic::async_trait]
impl pb::embedding_service_server::EmbeddingService for Services {
    async fn embed(
        &self,
        _request: Request<pb::EmbedRequest>,
    ) -> Result<Response<pb::EmbedResponse>, Status> {
        // Defined in v1, deliberately not implemented in the
        // pilot (GRPC-SPEC §6.2 step 5 is post-pilot scope). The
        // incumbent's parity behaviour is also a refusal: it
        // answers 501 "This server does not support embeddings"
        // because its runner is not started with --embeddings
        // (corpus case v11).
        Err(Status::unimplemented(
            "EmbeddingService is defined in v1 but not implemented in the route-5 pilot",
        ))
    }
}

#[tonic::async_trait]
impl pb::model_service_server::ModelService for Services {
    async fn list_models(
        &self,
        _request: Request<pb::ListModelsRequest>,
    ) -> Result<Response<pb::ListModelsResponse>, Status> {
        let core = self.core.clone();
        let models = tokio::task::spawn_blocking(move || core.list_models())
            .await
            .map_err(|e| Status::internal(format!("list models task failed: {e}")))?;
        Ok(Response::new(pb::ListModelsResponse {
            models: models.iter().map(model_info_pb).collect(),
        }))
    }

    async fn show_model(
        &self,
        request: Request<pb::ShowModelRequest>,
    ) -> Result<Response<pb::ShowModelResponse>, Status> {
        let core = self.core.clone();
        let model = request.into_inner().model;
        let (info, template, metadata_json) =
            tokio::task::spawn_blocking(move || core.show_model(&model))
                .await
                .map_err(|e| Status::internal(format!("show model task failed: {e}")))?
                .map_err(|e| status_of(&e))?;
        Ok(Response::new(pb::ShowModelResponse {
            info: Some(model_info_pb(&info)),
            template,
            metadata_json,
        }))
    }

    async fn get_version(
        &self,
        _request: Request<pb::GetVersionRequest>,
    ) -> Result<Response<pb::GetVersionResponse>, Status> {
        Ok(Response::new(pb::GetVersionResponse {
            version: rose_core::CORE_VERSION.to_string(),
            engine: rose_core::ENGINE_COMMIT.to_string(),
        }))
    }
}

fn model_info_pb(info: &rose_core::store::SeatInfo) -> pb::ModelInfo {
    let parameter_size = match info.parameter_count {
        Some(n) if n >= 1_000_000_000 => format!("{:.2}B", n as f64 / 1e9),
        Some(n) if n >= 1_000_000 => format!("{:.2}M", n as f64 / 1e6),
        Some(n) => n.to_string(),
        None => String::new(),
    };
    let mut parameters = HashMap::new();
    if let Some(obj) = info.params.as_object() {
        for (k, v) in obj {
            parameters.insert(
                k.clone(),
                match v {
                    serde_json::Value::String(s) => s.clone(),
                    other => other.to_string(),
                },
            );
        }
    }
    pb::ModelInfo {
        name: info.tag.clone(),
        size_bytes: info.size_bytes as i64,
        digest: info.digest.clone(),
        family: info.family.clone(),
        parameter_size,
        quantization: info.file_type.clone(),
        parameters,
    }
}

#[tonic::async_trait]
impl pb::residency_service_server::ResidencyService for Services {
    async fn load_seat(
        &self,
        request: Request<pb::LoadSeatRequest>,
    ) -> Result<Response<pb::SeatStatus>, Status> {
        let core = self.core.clone();
        let req = request.into_inner();
        let status = tokio::task::spawn_blocking(move || core.load_seat(&req.model, req.num_ctx))
            .await
            .map_err(|e| Status::internal(format!("load seat task failed: {e}")))?
            .map_err(|e| status_of(&e))?;
        Ok(Response::new(seat_status_pb(&status)))
    }

    async fn unload_seat(
        &self,
        request: Request<pb::UnloadSeatRequest>,
    ) -> Result<Response<pb::SeatStatus>, Status> {
        let core = self.core.clone();
        let req = request.into_inner();
        let status = tokio::task::spawn_blocking(move || core.unload_seat(&req.model))
            .await
            .map_err(|e| Status::internal(format!("unload seat task failed: {e}")))?
            .map_err(|e| status_of(&e))?;
        Ok(Response::new(seat_status_pb(&status)))
    }

    async fn get_residency(
        &self,
        _request: Request<pb::GetResidencyRequest>,
    ) -> Result<Response<pb::GetResidencyResponse>, Status> {
        let core = self.core.clone();
        let (seats, total, free) = tokio::task::spawn_blocking(move || core.residency())
            .await
            .map_err(|e| Status::internal(format!("residency task failed: {e}")))?
            .map_err(|e| status_of(&e))?;
        Ok(Response::new(pb::GetResidencyResponse {
            seats: seats
                .iter()
                .map(|s| pb::ResidentSeat {
                    model: s.model.clone(),
                    state: pb::SeatState::Resident as i32,
                    size_bytes: s.size_bytes as i64,
                    vram_bytes: s.vram_bytes as i64,
                    expires_at_unix_ms: s.expires_at_unix_ms,
                })
                .collect(),
            vram_total_bytes: total as i64,
            vram_free_bytes: free as i64,
        }))
    }
}

fn seat_status_pb(s: &rose_core::SeatStatusOut) -> pb::SeatStatus {
    pb::SeatStatus {
        model: s.model.clone(),
        state: match s.state {
            "RESIDENT" => pb::SeatState::Resident as i32,
            "UNLOADED" => pb::SeatState::Unloaded as i32,
            _ => pb::SeatState::Unspecified as i32,
        },
        vram_bytes: s.vram_bytes as i64,
        fit_detail: s.fit_detail.clone(),
    }
}

#[tonic::async_trait]
impl pb::decision_service_server::DecisionService for Services {
    async fn score(
        &self,
        request: Request<pb::DecisionRequest>,
    ) -> Result<Response<pb::DecisionResponse>, Status> {
        let req = request.into_inner();
        // Clef state is an arbitrary JSON value flattened by the
        // Kev text rules; the proto carries it as a string — a
        // JSON-encoded state is decoded, anything else is the
        // literal string state (the evidenced shape).
        let state: serde_json::Value = serde_json::from_str(&req.state)
            .unwrap_or(serde_json::Value::String(req.state.clone()));
        let mut questions = Vec::new();
        for q in req.questions {
            let kind = match q.r#type() {
                pb::QuestionType::Choice => QuestionKind::Choice,
                pb::QuestionType::Score => QuestionKind::Score,
                pb::QuestionType::Noul => QuestionKind::Noul,
                pb::QuestionType::Unspecified => {
                    return Err(Status::invalid_argument(format!(
                        "question {} has no type",
                        q.id
                    )))
                }
            };
            questions.push(QuestionIn {
                id: q.id,
                kind,
                instructions: q.instructions,
                criteria: q.criteria,
            });
        }
        let core = self.core.clone();
        let (model, answers, input_tokens) =
            tokio::task::spawn_blocking(move || core.score(state, questions))
                .await
                .map_err(|e| Status::internal(format!("score task failed: {e}")))?
                .map_err(|e| status_of(&e))?;
        Ok(Response::new(pb::DecisionResponse {
            model,
            answers: answers
                .iter()
                .map(|a| pb::Answer {
                    id: a.id.clone(),
                    r#type: match a.kind {
                        QuestionKind::Choice => pb::QuestionType::Choice as i32,
                        QuestionKind::Score => pb::QuestionType::Score as i32,
                        QuestionKind::Noul => pb::QuestionType::Noul as i32,
                    },
                    choice: a.choice.clone(),
                    probabilities: a.probabilities.iter().cloned().collect(),
                    confidence: a.confidence,
                    score: a.score,
                    legend: a.legend.clone(),
                    noul: a.noul,
                })
                .collect(),
            usage: Some(pb::Usage {
                prompt_eval_count: input_tokens,
                eval_count: 0,
            }),
        }))
    }

    async fn describe_decision_model(
        &self,
        _request: Request<pb::DescribeDecisionModelRequest>,
    ) -> Result<Response<pb::DecisionModelInfo>, Status> {
        let core = self.core.clone();
        let (model, arch, dtype, temps, n_embd_out) =
            tokio::task::spawn_blocking(move || core.describe_decision())
                .await
                .map_err(|e| Status::internal(format!("describe task failed: {e}")))?
                .map_err(|e| status_of(&e))?;
        Ok(Response::new(pb::DecisionModelInfo {
            model,
            architecture: arch,
            decision_type: dtype,
            decision_temperatures: temps.into_iter().collect(),
            n_embd_out,
        }))
    }
}

// ---------------------------------------------------------------------------
// ADAPTER REGISTRATION — the seam (see the header comment). The
// gRPC adapter registers here; a further adapter is one more
// registration block in this function.

struct AdapterSurfaces {
    reflection: bool,
    admin: bool,
}

fn register_grpc<H>(
    mut builder: Server,
    services: Arc<Services>,
    health: H,
    surfaces: &AdapterSurfaces,
) -> tonic::transport::server::Router
where
    H: tonic::codegen::Service<
            tonic::codegen::http::Request<tonic::body::Body>,
            Response = tonic::codegen::http::Response<tonic::body::Body>,
            Error = std::convert::Infallible,
        > + tonic::server::NamedService
        + Clone
        + Send
        + Sync
        + 'static,
    H::Future: Send + 'static,
{
    let builder = builder
        .add_service(
            pb::chat_service_server::ChatServiceServer::new((*services).clone())
                .max_decoding_message_size(MAX_MESSAGE_BYTES)
                .max_encoding_message_size(MAX_MESSAGE_BYTES),
        )
        .add_service(
            pb::generate_service_server::GenerateServiceServer::new((*services).clone())
                .max_decoding_message_size(MAX_MESSAGE_BYTES)
                .max_encoding_message_size(MAX_MESSAGE_BYTES),
        )
        .add_service(
            pb::embedding_service_server::EmbeddingServiceServer::new((*services).clone())
                .max_decoding_message_size(MAX_MESSAGE_BYTES),
        )
        .add_service(
            pb::model_service_server::ModelServiceServer::new((*services).clone())
                .max_decoding_message_size(MAX_MESSAGE_BYTES),
        )
        .add_service(
            pb::decision_service_server::DecisionServiceServer::new((*services).clone())
                .max_decoding_message_size(MAX_MESSAGE_BYTES),
        )
        .add_service(health);
    let builder = if surfaces.admin {
        builder.add_service(
            pb::residency_service_server::ResidencyServiceServer::new((*services).clone())
                .max_decoding_message_size(MAX_MESSAGE_BYTES),
        )
    } else {
        builder
    };
    if surfaces.reflection {
        let reflection = tonic_reflection::server::Builder::configure()
            .register_encoded_file_descriptor_set(rose_proto::FILE_DESCRIPTOR_SET)
            .build_v1()
            .expect("reflection service builds");
        builder.add_service(reflection)
    } else {
        builder
    }
}

// Services is shared by every generated service wrapper.
impl Clone for Services {
    fn clone(&self) -> Self {
        Services {
            core: self.core.clone(),
            gate: self.gate.clone(),
            ceiling: self.ceiling,
        }
    }
}

// ---------------------------------------------------------------------------

struct Args {
    socket: Option<PathBuf>,
    tcp: Option<String>,
    tcp_admin: bool,
    store: Option<PathBuf>,
    default_num_ctx: i32,
    keep_alive_secs: u64,
    decision_model: Option<PathBuf>,
    decision_name: String,
    gpu_index: usize,
    device_total_mib: Option<u64>,
    max_in_flight: usize,
    ceiling_secs: u64,
}

fn parse_args() -> Args {
    let mut args = Args {
        socket: None,
        tcp: None,
        tcp_admin: false,
        store: None,
        default_num_ctx: 4096,
        keep_alive_secs: 1800,
        decision_model: None,
        decision_name: String::new(),
        gpu_index: 0,
        device_total_mib: None,
        max_in_flight: 8,
        ceiling_secs: 900,
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let flag = argv[i].as_str();
        let value = |i: &mut usize| -> String {
            *i += 1;
            argv.get(*i).cloned().unwrap_or_default()
        };
        match flag {
            "--socket" => args.socket = Some(PathBuf::from(value(&mut i))),
            "--tcp" => args.tcp = Some(value(&mut i)),
            "--tcp-admin" => args.tcp_admin = true,
            "--store" => args.store = Some(PathBuf::from(value(&mut i))),
            "--default-num-ctx" => args.default_num_ctx = value(&mut i).parse().unwrap_or(4096),
            "--keep-alive-secs" => args.keep_alive_secs = value(&mut i).parse().unwrap_or(1800),
            "--decision-model" => args.decision_model = Some(PathBuf::from(value(&mut i))),
            "--decision-name" => args.decision_name = value(&mut i),
            "--gpu-index" => args.gpu_index = value(&mut i).parse().unwrap_or(0),
            "--device-total-mib" => {
                args.device_total_mib = value(&mut i).parse().ok();
            }
            "--max-in-flight" => args.max_in_flight = value(&mut i).parse().unwrap_or(8),
            "--ceiling-secs" => args.ceiling_secs = value(&mut i).parse().unwrap_or(900),
            other => eprintln!("ignoring unknown argument {other}"),
        }
        i += 1;
    }
    args
}

fn device_total_bytes(args: &Args) -> anyhow::Result<u64> {
    if let Some(mib) = args.device_total_mib {
        return Ok(mib * 1024 * 1024);
    }
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"])
        .output()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let mib: u64 = text
        .lines()
        .nth(args.gpu_index)
        .and_then(|l| l.trim().parse().ok())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "nvidia-smi reported no memory.total for gpu {}",
                args.gpu_index
            )
        })?;
    Ok(mib * 1024 * 1024)
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();
    let args = parse_args();
    let total = device_total_bytes(&args)?;
    tracing::info!("device total VRAM: {total} bytes");

    let mut config = CoreConfig::default();
    if let Some(store) = &args.store {
        config.store_root = store.clone();
    }
    config.default_num_ctx = args.default_num_ctx;
    config.keep_alive = Duration::from_secs(args.keep_alive_secs);
    config.device_total_bytes = total;
    config.decision_model_path = args.decision_model.clone();
    config.decision_model_name = if args.decision_name.is_empty() {
        args.decision_model
            .as_ref()
            .and_then(|p| p.file_name())
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default()
    } else {
        args.decision_name.clone()
    };

    let core = Arc::new(Core::start(config)?);
    let services = Arc::new(Services {
        core,
        gate: Arc::new(Semaphore::new(args.max_in_flight)),
        ceiling: Duration::from_secs(args.ceiling_secs),
    });

    let (health_reporter, health_service) = tonic_health::server::health_reporter();
    health_reporter
        .set_serving::<pb::chat_service_server::ChatServiceServer<Services>>()
        .await;
    health_reporter
        .set_serving::<pb::generate_service_server::GenerateServiceServer<Services>>()
        .await;
    health_reporter
        .set_serving::<pb::model_service_server::ModelServiceServer<Services>>()
        .await;
    health_reporter
        .set_serving::<pb::decision_service_server::DecisionServiceServer<Services>>()
        .await;
    health_reporter
        .set_serving::<pb::residency_service_server::ResidencyServiceServer<Services>>()
        .await;

    // Default listener: UDS under the server's data directory.
    let socket_path = args.socket.clone().unwrap_or_else(|| {
        let home = std::env::var("HOME").unwrap_or_default();
        PathBuf::from(format!("{home}/.local/share/rose5/rose5.sock"))
    });

    let mut tasks = Vec::new();
    {
        let services = services.clone();
        let health = health_service.clone();
        let surfaces = AdapterSurfaces {
            reflection: true,
            admin: true,
        };
        let builder = register_grpc(Server::builder(), services, health, &surfaces);
        if let Some(parent) = socket_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let _ = std::fs::remove_file(&socket_path);
        let listener = tokio::net::UnixListener::bind(&socket_path)?;
        // Owner-only socket (§3.4).
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&socket_path, std::fs::Permissions::from_mode(0o600))?;
        }
        let incoming = tokio_stream::wrappers::UnixListenerStream::new(listener);
        tracing::info!("gRPC (UDS) listening on {}", socket_path.display());
        tasks.push(tokio::spawn(async move {
            builder.serve_with_incoming(incoming).await
        }));
    }
    if let Some(tcp) = &args.tcp {
        let addr: std::net::SocketAddr = tcp.parse()?;
        let surfaces = AdapterSurfaces {
            reflection: false,
            admin: args.tcp_admin,
        };
        let builder = register_grpc(Server::builder(), services, health_service, &surfaces);
        tracing::info!("gRPC (TCP) listening on {addr} (admin={})", args.tcp_admin);
        tasks.push(tokio::spawn(async move { builder.serve(addr).await }));
    }

    for t in tasks {
        let _ = t.await;
    }
    Ok(())
}
