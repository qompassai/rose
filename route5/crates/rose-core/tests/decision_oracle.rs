//! DecisionService oracle test (GRPC-SPEC §5.4): the core's decision
//! engine, scored against the probe's llama-server oracle answers
//! (probe-evidence/evidence/oracle-*.json, P1 probe, 2026-11-27).
//!
//! Runs only when ROSE5_KEV_PATH points at the Kev GGUF (the probe
//! tree copy is evidence-of-record); skipped otherwise. Tolerances
//! follow the probe: winners must agree; probabilities within the
//! batch-numerics band the probe measured against the server (0.03);
//! input_tokens must match EXACTLY (tokenization is deterministic —
//! a mismatch means the render differs, which is a real bug).

use rose_core::decision::{DecisionEngine, QuestionIn, QuestionKind};
use rose_core::LoadedModel;

fn engine() -> Option<DecisionEngine> {
    let path = std::env::var("ROSE5_KEV_PATH").ok()?;
    let backend = llama_cpp_2::llama_backend::LlamaBackend::init().ok()?;
    let model = LoadedModel::load(&backend, std::path::Path::new(&path)).ok()?;
    // The backend handle is process-lifetime in the server; leak it
    // here too so the engine's context stays valid for the test.
    let backend: &'static llama_cpp_2::llama_backend::LlamaBackend = Box::leak(Box::new(backend));
    let name = std::path::Path::new(&path)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "kev".to_string());
    DecisionEngine::load(backend, model, name).ok()
}

fn q(id: &str, kind: QuestionKind, instructions: &str, criteria: &[&str]) -> QuestionIn {
    QuestionIn {
        id: id.into(),
        kind,
        instructions: instructions.into(),
        criteria: criteria.iter().map(|s| s.to_string()).collect(),
    }
}

#[test]
fn oracle_batch() {
    let Some(mut eng) = engine() else {
        eprintln!("ROSE5_KEV_PATH unset — oracle test skipped");
        return;
    };
    let state = serde_json::json!(
        "Ticket T-1042 from a customer: the export button returns HTTP 500 on large files."
    );
    let questions = vec![
        q(
            "route",
            QuestionKind::Choice,
            "Which handling does this ticket need?",
            &["resolved", "needs-engineer", "needs-info"],
        ),
        q(
            "risk",
            QuestionKind::Score,
            "How risky is the change described in the state?",
            &["low", "medium", "high", "critical"],
        ),
        q(
            "escalate",
            QuestionKind::Noul,
            "Does this ticket need a human engineer to look at it?",
            &[],
        ),
    ];
    let (answers, input_tokens) = eng.score(&state, &questions).expect("score");
    assert_eq!(
        input_tokens, 140,
        "tokenization/render must match the probe exactly"
    );
    let route = &answers[0];
    assert_eq!(
        route.choice, "needs-engineer",
        "winner must agree with the oracle"
    );
    let p = route
        .probabilities
        .iter()
        .find(|(k, _)| k == "needs-engineer")
        .map(|(_, v)| *v)
        .unwrap_or(0.0);
    assert!(
        (p - 0.5955094859317407).abs() < 0.03,
        "winner probability {p} outside probe band"
    );
    let risk = &answers[1];
    assert!(
        (risk.score - 1.0124260754368781).abs() < 0.05,
        "score {} outside probe band",
        risk.score
    );
    let esc = &answers[2];
    assert!(
        (esc.noul - 0.6791690746905165).abs() < 0.03,
        "noul {} outside probe band",
        esc.noul
    );
}

#[test]
fn oracle_score_only() {
    let Some(mut eng) = engine() else {
        return;
    };
    let state = serde_json::json!("Change request: rotate the production database credentials.");
    let questions = vec![q(
        "risk",
        QuestionKind::Score,
        "How risky is this change?",
        &["low", "medium", "high", "critical"],
    )];
    let (answers, input_tokens) = eng.score(&state, &questions).expect("score");
    assert_eq!(input_tokens, 30);
    assert!((answers[0].score - 1.0340144126707091).abs() < 0.05);
}
