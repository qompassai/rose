//! DecisionService engine (GRPC-SPEC §2.1): the Kev classifier
//! path from probe P1, lifted from the probe implementation
//! (probe-evidence/probe, which matched the llama-server oracle
//! to ~4e-9 on single questions).
//!
//! The mechanism, from tools/server/server-decision.cpp at the
//! vendored commit: decision type + temperatures from GGUF
//! metadata; the model's `systemone` template rendered with
//! minijinja; Kev text flattening; tokenize with special parsing;
//! markers are the <|box_end|> positions, the pointer is the last
//! token; score_i = dot(embd[pointer][0..h], embd[marker_i][h..2h])
//! / sqrt(h) with h = n_embd_out/2; softmax at the metadata
//! temperature (bucketed by option count); TypeSafe confidences.

use crate::engine::LoadedModel;
use crate::error::{Code, CoreError, Result};
use crate::sidecar::ClsSidecar;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::token::LlamaToken;
use serde_json::{Map, Value};
use std::num::NonZeroU32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuestionKind {
    Choice,
    Score,
    Noul,
}

#[derive(Debug, Clone)]
pub struct QuestionIn {
    pub id: String,
    pub kind: QuestionKind,
    pub instructions: String,
    /// CHOICE: option names. SCORE: legend labels in order.
    /// NOUL: ignored (options are false/true).
    pub criteria: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct AnswerOut {
    pub id: String,
    pub kind: QuestionKind,
    pub choice: String,
    pub probabilities: Vec<(String, f64)>,
    pub confidence: f64,
    pub score: f64,
    pub legend: Vec<String>,
    pub noul: f64,
}

pub struct DecisionEngine {
    /// Leaked at load: one decision model is bound per server
    /// instance for the process lifetime (spec §2.1), so the
    /// context's model borrow is legitimately 'static.
    pub loaded: &'static LoadedModel,
    ctx: LlamaContext<'static>,
    pub model_name: String,
    pub decision_type: String,
    marker: LlamaToken,
    template_src: String,
    /// The classifier head, carried as a sidecar GGUF and
    /// projected in rose-core (Owner ruling 2026-11-28).
    sidecar: ClsSidecar,
}

impl DecisionEngine {
    pub fn load(
        backend: &LlamaBackend,
        loaded: LoadedModel,
        model_name: String,
    ) -> Result<DecisionEngine> {
        let arch = loaded.arch.clone();
        let decision_type = loaded
            .meta_str(&format!("{arch}.decision.type"))
            .ok_or_else(|| {
                CoreError::new(
                    Code::FailedPrecondition,
                    format!("model {model_name} carries no {arch}.decision.type metadata"),
                )
            })?
            .to_string();
        if decision_type != "kev" {
            return Err(CoreError::new(
                Code::Unimplemented,
                format!("decision type '{decision_type}' is not implemented (only kev)"),
            ));
        }
        // The systemone template: via the metadata API (the safe
        // chat_template(name) route has a dangling-CString bug for
        // named templates in llama-cpp-2 — probe finding).
        let template_src = loaded
            .meta_str("tokenizer.chat_template.systemone")
            .or_else(|| loaded.meta_str("tokenizer.chat_template"))
            .ok_or_else(|| CoreError::internal("decision model has no systemone chat template"))?
            .to_string();
        let vocab = loaded.model.vocab();
        let marker_toks = vocab.tokenize("<|box_end|>".as_bytes(), false, true);
        if marker_toks.len() != 1 {
            return Err(CoreError::internal(
                "<|box_end|> does not tokenize to exactly one token",
            ));
        }
        let marker = marker_toks[0];

        // The classifier head rides in the sidecar (Owner
        // ruling 2026-11-28): the pinned llama.cpp has no
        // qwen35 graph branch for it, so the projection is
        // computed in rose-core over the full-width hidden
        // state. A kev model without a loadable,
        // shape-matching sidecar fails here, loudly — there
        // is no fallback to the flat-slice read this cures.
        let n_embd = loaded.model.n_embd();
        let n_embd_out = loaded.model.n_embd_out();
        if n_embd <= 0 || n_embd_out <= 0 || n_embd % n_embd_out != 0 {
            return Err(CoreError::internal(format!(
                "decision model embedding widths n_embd={n_embd} \
                 n_embd_out={n_embd_out} are not a whole multiple"
            )));
        }
        let sidecar =
            ClsSidecar::load_for_model(&loaded.path, n_embd as usize, n_embd_out as usize)?;
        // The context keeps headroom for a handful of
        // sequences; the wide read itself runs the prompt as
        // ONE sequence padded with filler repeats (see
        // engine::embed_tokens_wide for why distinct
        // sequences cannot carry it).
        let n_seq_max = (n_embd / n_embd_out).max(1) as u32;

        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(Some(NonZeroU32::new(8192).unwrap()))
            .with_n_batch(2048)
            .with_n_ubatch(2048)
            .with_n_seq_max(n_seq_max)
            .with_embeddings(true);
        let loaded: &'static LoadedModel = Box::leak(Box::new(loaded));
        let ctx = loaded
            .model
            .new_context(backend, ctx_params)
            .map_err(|e| CoreError::internal(format!("decision context create failed: {e}")))?;
        Ok(DecisionEngine {
            loaded,
            ctx,
            model_name,
            decision_type,
            marker,
            template_src,
            sidecar,
        })
    }

    pub fn describe(&self) -> (String, String, Vec<(String, f64)>, i32) {
        let arch = &self.loaded.arch;
        let mut temps = Vec::new();
        for (k, v) in &self.loaded.meta {
            if let Some(rest) = k.strip_prefix(&format!("{arch}.decision.temperature.")) {
                if let Ok(t) = v.parse::<f64>() {
                    temps.push((rest.to_string(), t));
                }
            }
        }
        temps.sort_by(|a, b| a.0.cmp(&b.0));
        (
            self.loaded.arch.clone(),
            self.decision_type.clone(),
            temps,
            self.loaded.model.n_embd_out(),
        )
    }

    pub fn score(
        &mut self,
        state: &Value,
        questions: &[QuestionIn],
    ) -> Result<(Vec<AnswerOut>, i32)> {
        let mut answers = Vec::new();
        let mut input_tokens: i32 = 0;
        for q in questions {
            let (answer, n) = self.score_one(state, q)?;
            answers.push(answer);
            input_tokens += n;
        }
        Ok((answers, input_tokens))
    }

    fn score_one(&mut self, state: &Value, q: &QuestionIn) -> Result<(AnswerOut, i32)> {
        // Options: (key, description). Choice descriptions are not
        // carried by the v1 proto (the evidenced Clef requests use
        // null descriptions); score descriptions are the legend
        // labels themselves.
        let options: Vec<(String, Value)> = match q.kind {
            QuestionKind::Choice => q
                .criteria
                .iter()
                .map(|name| (name.clone(), Value::Null))
                .collect(),
            QuestionKind::Score => q
                .criteria
                .iter()
                .enumerate()
                .map(|(i, label)| (i.to_string(), Value::String(label.clone())))
                .collect(),
            QuestionKind::Noul => ["false", "true"]
                .iter()
                .map(|k| (k.to_string(), Value::Null))
                .collect(),
        };

        let mut options_json = Vec::new();
        for (key, desc) in &options {
            let mut opt = Map::new();
            opt.insert(
                "key".into(),
                Value::String(kev_text(&Value::String(key.clone()))),
            );
            opt.insert(
                "description".into(),
                if desc.is_null() {
                    Value::Null
                } else {
                    Value::String(kev_text(desc))
                },
            );
            options_json.push(Value::Object(opt));
        }
        let mut inp = Map::new();
        inp.insert("id".into(), Value::String(q.id.clone()));
        inp.insert(
            "type".into(),
            Value::String(
                match q.kind {
                    QuestionKind::Choice => "choice",
                    QuestionKind::Score => "score",
                    QuestionKind::Noul => "noul",
                }
                .to_string(),
            ),
        );
        inp.insert(
            "instructions".into(),
            Value::String(kev_text(&Value::String(q.instructions.clone()))),
        );
        inp.insert("state".into(), Value::String(kev_text(state)));
        inp.insert("options".into(), Value::Array(options_json));
        inp.insert("images".into(), Value::Array(vec![]));

        let mut env = minijinja::Environment::new();
        env.add_template_owned("systemone", self.template_src.clone())
            .map_err(|e| CoreError::internal(format!("decision template parse: {e}")))?;
        let tmpl = env
            .get_template("systemone")
            .map_err(|e| CoreError::internal(format!("decision template lookup: {e}")))?;
        let prompt = tmpl
            .render(minijinja::Value::from_serialize(Value::Object(inp)))
            .map_err(|e| CoreError::internal(format!("decision template render: {e}")))?;

        let vocab = self.loaded.model.vocab();
        let tokens = vocab.tokenize(prompt.as_bytes(), false, true);
        let markers: Vec<usize> = tokens
            .iter()
            .enumerate()
            .filter(|(_, t)| **t == self.marker)
            .map(|(i, _)| i)
            .collect();
        if markers.len() != options.len() {
            return Err(CoreError::internal(format!(
                "marker count {} != option count {} for question {}",
                markers.len(),
                options.len(),
                q.id
            )));
        }
        let pointer = tokens.len() - 1;

        // The Kev score is defined over the 512-wide
        // projected embedding space (cls_out @ h + cls_out_b),
        // not over the context's flat output slices: read the
        // full-width normed hidden rows and project the rows
        // the scoring touches — the pointer, then one per
        // marker, in marker order.
        let hidden = crate::engine::embed_tokens_wide(
            &mut self.ctx,
            &tokens,
            self.loaded.model.n_embd() as usize,
            self.loaded.model.n_embd_out() as usize,
            2048,
        )?;
        let row_width = hidden[pointer].len();
        let mut flat = Vec::with_capacity((markers.len() + 1) * row_width);
        flat.extend_from_slice(&hidden[pointer]);
        for &m in &markers {
            flat.extend_from_slice(&hidden[m]);
        }
        let embeddings = self
            .sidecar
            .project_rows(&flat, markers.len() + 1, row_width)?;
        let embd_q = &embeddings[0];
        let n_embd_out = embd_q.len();
        let h = n_embd_out / 2;
        let mut scores = Vec::new();
        for j in 0..markers.len() {
            let embd = &embeddings[1 + j];
            let mut dot = 0.0f32;
            for i in 0..h {
                dot += embd_q[i] * embd[h + i];
            }
            scores.push((dot / (h as f32).sqrt()) as f64);
        }

        let temperature = self.temperature(q.kind, options.len());
        let s_max = scores.iter().cloned().fold(f64::MIN, f64::max);
        let mut probs: Vec<f64> = scores
            .iter()
            .map(|s| ((s - s_max) / temperature).exp())
            .collect();
        let sum: f64 = probs.iter().sum();
        for p in &mut probs {
            *p /= sum;
        }

        let mut ans = AnswerOut {
            id: q.id.clone(),
            kind: q.kind,
            choice: String::new(),
            probabilities: Vec::new(),
            confidence: 0.0,
            score: 0.0,
            legend: Vec::new(),
            noul: 0.0,
        };
        match q.kind {
            QuestionKind::Noul => {
                for (i, (key, _)) in options.iter().enumerate() {
                    if key == "true" {
                        ans.noul = probs[i];
                    }
                }
            }
            QuestionKind::Choice => {
                let best = probs
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                    .unwrap()
                    .0;
                ans.choice = options[best].0.clone();
                ans.probabilities = options
                    .iter()
                    .enumerate()
                    .map(|(i, (k, _))| (k.clone(), probs[i]))
                    .collect();
                ans.confidence = confidence_choice(&probs);
            }
            QuestionKind::Score => {
                ans.score = probs.iter().enumerate().map(|(i, p)| i as f64 * p).sum();
                ans.probabilities = options
                    .iter()
                    .enumerate()
                    .map(|(i, (k, _))| (k.clone(), probs[i]))
                    .collect();
                ans.legend = q.criteria.clone();
                ans.confidence = confidence_score(&probs);
            }
        }
        Ok((ans, tokens.len() as i32))
    }

    fn temperature(&self, kind: QuestionKind, n: usize) -> f64 {
        let qtype = match kind {
            QuestionKind::Choice => "choice",
            QuestionKind::Score => "score",
            QuestionKind::Noul => "noul",
        };
        let bucket = if n <= 2 {
            "2"
        } else if n <= 5 {
            "3_5"
        } else if n <= 10 {
            "6_10"
        } else {
            "11"
        };
        for name in [format!("{qtype}.{bucket}"), qtype.to_string()] {
            let key = format!("{}.decision.temperature.{name}", self.loaded.arch);
            if let Some(v) = self.loaded.meta_str(&key) {
                if let Ok(t) = v.parse::<f64>() {
                    return t;
                }
            }
        }
        1.0
    }
}

fn confidence_choice(probs: &[f64]) -> f64 {
    if probs.len() < 2 {
        return 1.0;
    }
    let uniform = 1.0 / probs.len() as f64;
    let p_max = probs.iter().cloned().fold(f64::MIN, f64::max);
    ((p_max - uniform) / (1.0 - uniform)).max(0.0)
}

fn confidence_score(probs: &[f64]) -> f64 {
    if probs.len() < 2 {
        return 1.0;
    }
    let n = probs.len();
    let mode = probs
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap()
        .0;
    let mut dist = 0.0;
    let mut dist_uniform = 0.0;
    for (i, p) in probs.iter().enumerate() {
        dist += p * (i as f64 - mode as f64).abs();
        dist_uniform += (i as f64 - (n - 1) as f64 / 2.0).abs() / n as f64;
    }
    (1.0 - dist / dist_uniform).max(0.0)
}

/// decision_kev_render: flatten a JSON value to Kev's text form.
fn kev_render(val: &Value, indent: usize) -> String {
    let pad = "  ".repeat(indent);
    match val {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Bool(b) => if *b { "True" } else { "False" }.to_string(),
        Value::Array(items) => {
            let mut out = String::new();
            for item in items {
                let text = kev_render(item, indent + 1);
                let trimmed = text.trim_start_matches([' ', '\t', '\n', '\r']);
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(&pad);
                out.push_str("- ");
                out.push_str(trimmed);
            }
            out
        }
        Value::Object(map) => {
            let mut out = String::new();
            for (key, item) in map {
                let is_nested = item.is_object() || item.is_array();
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(&pad);
                out.push_str(key);
                out.push_str(if is_nested { ":\n" } else { ": " });
                out.push_str(&kev_render(item, if is_nested { indent + 1 } else { 0 }));
            }
            out
        }
        other => other.to_string(),
    }
}

/// decision_kev_text: flatten, then defang special tokens
/// <|name|> -> <¦name¦>.
fn kev_text(val: &Value) -> String {
    let flat = kev_render(val, 0);
    let mut out = String::with_capacity(flat.len());
    let bytes = flat.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'<' && i + 1 < bytes.len() && bytes[i + 1] == b'|' {
            let mut j = i + 2;
            while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                j += 1;
            }
            if j > i + 2 && j + 1 < bytes.len() && bytes[j] == b'|' && bytes[j + 1] == b'>' {
                out.push('<');
                out.push('\u{00A6}');
                out.push_str(&flat[i + 2..j]);
                out.push('\u{00A6}');
                out.push('>');
                i = j + 2;
                continue;
            }
        }
        let ch_len = utf8_len(bytes[i]);
        out.push_str(&flat[i..i + ch_len]);
        i += ch_len;
    }
    out
}

fn utf8_len(b: u8) -> usize {
    if b < 0x80 {
        1
    } else if b >> 5 == 0b110 {
        2
    } else if b >> 4 == 0b1110 {
        3
    } else {
        4
    }
}
