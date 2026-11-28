//! Sampling options: the request-facing bag and the effective
//! options the engine runs with.
//!
//! The semantics are the options-bag diff's (see the pilot record):
//! an unset field means "run rose's default chain" — DefaultOptions
//! → model generation defaults (GGUF sampling metadata) → seat
//! (manifest) parameters → request options — never "zero". The
//! chain is resolved here, once, so the engine only ever sees
//! concrete values.

use serde_json::Value;

/// The request's options bag, mirroring `SamplingOptions` in the
/// proto: every field optional, presence meaningful.
#[derive(Debug, Clone, Default)]
pub struct OptionsIn {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub seed: Option<i64>,
    pub max_tokens: Option<i32>,
    pub stop: Vec<String>,
    pub repeat_penalty: Option<f32>,
    pub repeat_last_n: Option<i32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub min_p: Option<f32>,
    pub num_ctx: Option<i32>,
    pub num_keep: Option<i32>,
    pub typical_p: Option<f32>,
}

/// Concrete sampling values after the default chain has run.
#[derive(Debug, Clone)]
pub struct EffectiveOptions {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    /// -1 = unseeded (random), per the incumbent's sentinel.
    pub seed: i64,
    /// num_predict: negative = open-ended (bounded at use).
    pub num_predict: i32,
    pub stop: Vec<String>,
    pub repeat_penalty: f32,
    pub repeat_last_n: i32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub min_p: f32,
    pub num_ctx: i32,
    pub num_keep: i32,
    pub typical_p: f32,
}

/// rose's `DefaultOptions()` (api/types.go), the base of the chain.
/// num_ctx is NOT here: DefaultOptions takes it from
/// envconfig.ContextLength() (default 0), and the scheduler then
/// applies its VRAM-tier default; the seat supplies the value.
pub fn default_options() -> EffectiveOptions {
    EffectiveOptions {
        temperature: 0.8,
        top_p: 0.9,
        top_k: 40,
        seed: -1,
        num_predict: -1,
        stop: Vec::new(),
        repeat_penalty: 1.0,
        repeat_last_n: 64,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        min_p: 0.0,
        num_ctx: 0,
        num_keep: 4,
        typical_p: 1.0,
    }
}

/// Overlay GGUF generation defaults (`general.sampling.*` metadata,
/// mapped as rose's types/model/generation.go maps them) onto `eff`.
/// Keys absent from the metadata change nothing.
pub fn overlay_generation_defaults(
    eff: &mut EffectiveOptions,
    meta: &dyn Fn(&str) -> Option<String>,
) {
    let get_f32 = |key: &str| meta(key).and_then(|v| v.parse::<f32>().ok());
    let get_i32 = |key: &str| meta(key).and_then(|v| v.parse::<i32>().ok());
    if let Some(v) = get_f32("general.sampling.temp") {
        eff.temperature = v;
    }
    if let Some(v) = get_f32("general.sampling.top_p") {
        eff.top_p = v;
    }
    if let Some(v) = get_i32("general.sampling.top_k") {
        eff.top_k = v;
    }
    if let Some(v) = get_f32("general.sampling.repeat_penalty") {
        eff.repeat_penalty = v;
    }
    // generation_config-style eos/seed are not sampling options in
    // rose's mapping; seed has no GGUF generation-default source.
}

/// Overlay a seat's manifest parameters (the params layer JSON:
/// Ollama parameter names) onto `eff`.
pub fn overlay_seat_params(eff: &mut EffectiveOptions, params: &Value) {
    let Some(obj) = params.as_object() else {
        return;
    };
    for (k, v) in obj {
        match k.as_str() {
            "temperature" => {
                if let Some(x) = v.as_f64() {
                    eff.temperature = x as f32;
                }
            }
            "top_p" => {
                if let Some(x) = v.as_f64() {
                    eff.top_p = x as f32;
                }
            }
            "top_k" => {
                if let Some(x) = v.as_i64() {
                    eff.top_k = x as i32;
                }
            }
            "seed" => {
                if let Some(x) = v.as_i64() {
                    eff.seed = x;
                }
            }
            "num_predict" => {
                if let Some(x) = v.as_i64() {
                    eff.num_predict = x as i32;
                }
            }
            "stop" => {
                if let Some(arr) = v.as_array() {
                    eff.stop = arr
                        .iter()
                        .filter_map(|s| s.as_str().map(str::to_string))
                        .collect();
                }
            }
            "repeat_penalty" => {
                if let Some(x) = v.as_f64() {
                    eff.repeat_penalty = x as f32;
                }
            }
            "repeat_last_n" => {
                if let Some(x) = v.as_i64() {
                    eff.repeat_last_n = x as i32;
                }
            }
            "presence_penalty" => {
                if let Some(x) = v.as_f64() {
                    eff.presence_penalty = x as f32;
                }
            }
            "frequency_penalty" => {
                if let Some(x) = v.as_f64() {
                    eff.frequency_penalty = x as f32;
                }
            }
            "min_p" => {
                if let Some(x) = v.as_f64() {
                    eff.min_p = x as f32;
                }
            }
            "num_ctx" => {
                if let Some(x) = v.as_i64() {
                    eff.num_ctx = x as i32;
                }
            }
            "num_keep" => {
                if let Some(x) = v.as_i64() {
                    eff.num_keep = x as i32;
                }
            }
            "typical_p" => {
                if let Some(x) = v.as_f64() {
                    eff.typical_p = x as f32;
                }
            }
            _ => {}
        }
    }
}

/// Overlay the request's options (only fields that are present).
pub fn overlay_request(eff: &mut EffectiveOptions, req: &OptionsIn) {
    if let Some(v) = req.temperature {
        eff.temperature = v;
    }
    if let Some(v) = req.top_p {
        eff.top_p = v;
    }
    if let Some(v) = req.top_k {
        eff.top_k = v;
    }
    if let Some(v) = req.seed {
        eff.seed = v;
    }
    if let Some(v) = req.max_tokens {
        eff.num_predict = v;
    }
    if !req.stop.is_empty() {
        eff.stop = req.stop.clone();
    }
    if let Some(v) = req.repeat_penalty {
        eff.repeat_penalty = v;
    }
    if let Some(v) = req.repeat_last_n {
        eff.repeat_last_n = v;
    }
    if let Some(v) = req.presence_penalty {
        eff.presence_penalty = v;
    }
    if let Some(v) = req.frequency_penalty {
        eff.frequency_penalty = v;
    }
    if let Some(v) = req.min_p {
        eff.min_p = v;
    }
    if let Some(v) = req.num_ctx {
        eff.num_ctx = v;
    }
    if let Some(v) = req.num_keep {
        eff.num_keep = v;
    }
    if let Some(v) = req.typical_p {
        eff.typical_p = v;
    }
}

/// `boundedNumPredict` (llm/llama_server.go): a negative
/// num_predict, or one above the cap, becomes 10 × num_ctx — the
/// finite budget an open-ended generation runs against.
pub fn bounded_num_predict(num_predict: i32, num_ctx: i32) -> i32 {
    if num_ctx <= 0 {
        return num_predict;
    }
    let limit = 10i64 * num_ctx as i64;
    if num_predict < 0 || num_predict as i64 > limit {
        return limit.min(i32::MAX as i64) as i32;
    }
    num_predict
}
