//! Sidecar gates (Owner ruling 2026-11-28; SIDECAR-BRIEF
//! gates 2d/2e and the wide-read mechanism check).
//!
//! Skip discipline mirrors decision_oracle: the sidecar is
//! located via ROSE5_KEV_SIDECAR_PATH, else as the sibling of
//! the ROSE5_KEV_PATH model; when neither is configured the
//! file-dependent tests skip (pass), and anything configured
//! but broken fails loudly — there is no silent path.

use rose_core::engine::{embed_tokens, embed_tokens_wide, LoadedModel};
use rose_core::sidecar::ClsSidecar;
use std::path::PathBuf;
use std::sync::OnceLock;

fn sidecar_path() -> Option<PathBuf> {
    // Sibling resolution only, deliberately: the env-var route
    // is exercised by the oracle env run and by the plant test
    // below, and tests in this binary run concurrently — an
    // env-reading helper here would race the plant test's
    // env mutations.
    let model = std::env::var("ROSE5_KEV_PATH").ok()?;
    let mut s = std::ffi::OsString::from(model);
    s.push(".cls.gguf");
    Some(PathBuf::from(s))
}

fn load_sidecar() -> Option<ClsSidecar> {
    let path = sidecar_path()?;
    Some(
        ClsSidecar::load(&path).unwrap_or_else(|e| {
            panic!("configured sidecar {} failed to load: {e}", path.display())
        }),
    )
}

/// A minimal hand-written GGUF carrying the two classifier
/// tensors with caller-chosen shapes/types, so the shape
/// guards can be planted against structurally valid files.
fn synthetic_gguf(weight_dims: [u64; 2], weight_ty: u32, bias_dim: u64) -> Vec<u8> {
    fn push_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&2u64.to_le_bytes()); // tensor count
    out.extend_from_slice(&0u64.to_le_bytes()); // kv count
    let weight_elems = (weight_dims[0] * weight_dims[1]) as usize;
    let weight_bytes = if weight_ty == 8 {
        weight_elems / 32 * 34
    } else {
        weight_elems * 4
    };
    for (name, dims, ty, off) in [
        ("cls.output.weight", &weight_dims[..], weight_ty, 0u64),
        (
            "cls.output.bias",
            &[bias_dim][..],
            0u32,
            weight_bytes as u64,
        ),
    ] {
        push_str(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&ty.to_le_bytes());
        out.extend_from_slice(&off.to_le_bytes());
    }
    while out.len() % 32 != 0 {
        out.push(0);
    }
    out.resize(out.len() + weight_bytes + (bias_dim as usize) * 4, 0);
    out
}

#[test]
fn sidecar_loads_and_projects() {
    let Some(sc) = load_sidecar() else {
        eprintln!("sidecar not configured; skipping");
        return;
    };
    assert_eq!(sc.in_features, 2560);
    assert_eq!(sc.out_features, 512);
    // The zero row projects to the bias exactly, deterministically.
    let zero = vec![0.0f32; sc.in_features];
    let a = sc.project_row(&zero).expect("project zero row");
    let b = sc.project_row(&zero).expect("project zero row");
    assert_eq!(a, b);
    assert!(a.iter().all(|v| v.is_finite()));
    // A unit row moves the projection by a weight column: the
    // result must differ from the bias-only projection.
    let mut unit = vec![0.0f32; sc.in_features];
    unit[0] = 1.0;
    let c = sc.project_row(&unit).expect("project unit row");
    assert!(
        a.iter().zip(c.iter()).any(|(x, y)| (x - y).abs() > 1e-6),
        "unit-row projection equals the bias-only projection"
    );
}

#[test]
fn projection_width_guard_trips() {
    let Some(sc) = load_sidecar() else {
        eprintln!("sidecar not configured; skipping");
        return;
    };
    // Gate 2e plant: the pre-sidecar defect fed the context's
    // 512-wide flat slices where the projection needs the full
    // 2560-wide hidden row. The guard must refuse exactly that.
    let flat_slice = vec![0.0f32; 512];
    let err = sc.project_row(&flat_slice).unwrap_err();
    assert!(err.message.contains("width mismatch"), "{}", err.message);
    let err = sc.project_rows(&flat_slice, 1, 512).unwrap_err();
    assert!(err.message.contains("width mismatch"), "{}", err.message);
    // A buffer whose length disagrees with its declared shape
    // is refused too.
    let buf = vec![0.0f32; 2560];
    let err = sc.project_rows(&buf, 2, 2560).unwrap_err();
    assert!(err.message.contains("length mismatch"), "{}", err.message);
}

#[test]
fn configured_but_broken_sidecar_fails_loudly() {
    // Gate 2d plants, driven through the same resolution the
    // decision engine uses. One test function: the env var is
    // process-global, so these run sequentially here.
    let dir = std::env::temp_dir();
    let pid = std::process::id();

    // Missing file.
    let missing = dir.join(format!("rose5-sidecar-missing-{pid}.gguf"));
    std::env::set_var("ROSE5_KEV_SIDECAR_PATH", &missing);
    let err =
        ClsSidecar::load_for_model(std::path::Path::new("model.gguf"), 2560, 512).unwrap_err();
    assert!(
        err.message.contains("kev decision sidecar"),
        "{}",
        err.message
    );

    // Truncated file (header cut short).
    let Some(real) = sidecar_path_from_env_or_model() else {
        std::env::remove_var("ROSE5_KEV_SIDECAR_PATH");
        return;
    };
    let bytes = std::fs::read(&real).expect("read real sidecar");
    let truncated = dir.join(format!("rose5-sidecar-truncated-{pid}.gguf"));
    std::fs::write(&truncated, &bytes[..100]).expect("write truncated");
    std::env::set_var("ROSE5_KEV_SIDECAR_PATH", &truncated);
    assert!(
        ClsSidecar::load_for_model(std::path::Path::new("model.gguf"), 2560, 512).is_err(),
        "truncated sidecar loaded without error"
    );

    // Wrong shape: same element count, transposed features —
    // a structurally valid sidecar for a different model.
    let wrong = dir.join(format!("rose5-sidecar-wrongshape-{pid}.gguf"));
    std::fs::write(&wrong, synthetic_gguf([1280, 1024], 8, 1024)).expect("write wrong-shape");
    std::env::set_var("ROSE5_KEV_SIDECAR_PATH", &wrong);
    let err =
        ClsSidecar::load_for_model(std::path::Path::new("model.gguf"), 2560, 512).unwrap_err();
    assert!(err.message.contains("shape mismatch"), "{}", err.message);

    // Wrong tensor type: weight carried as F32 refuses by name.
    let wrong_ty = synthetic_gguf([2560, 512], 0, 512);
    let err = ClsSidecar::from_bytes(&wrong_ty, PathBuf::from("plant")).unwrap_err();
    assert!(err.message.contains("Q8_0"), "{}", err.message);

    std::env::remove_var("ROSE5_KEV_SIDECAR_PATH");
    let _ = std::fs::remove_file(&truncated);
    let _ = std::fs::remove_file(&wrong);
}

fn sidecar_path_from_env_or_model() -> Option<PathBuf> {
    // The path the *test* configured before this test overrode
    // the env var: recompute from ROSE5_KEV_PATH's sibling.
    let model = std::env::var("ROSE5_KEV_PATH").ok()?;
    let mut s = std::ffi::OsString::from(model);
    s.push(".cls.gguf");
    let p = PathBuf::from(s);
    if p.exists() {
        Some(p)
    } else {
        None
    }
}

static BACKEND: OnceLock<llama_cpp_2::llama_backend::LlamaBackend> = OnceLock::new();

#[test]
fn wide_read_agrees_with_flat_prefix() {
    // The mechanism check behind embed_tokens_wide: the wide
    // rows' first tokens.len()*512 floats are the same tensor
    // prefix the stock flat read serves (up to batching
    // numerics), the rows are genuinely 2560-wide — their
    // five 512-blocks are not copies of one another — and a
    // late row agrees with its causal-truncation decode.
    let Ok(model_path) = std::env::var("ROSE5_KEV_PATH") else {
        eprintln!("ROSE5_KEV_PATH unset; skipping");
        return;
    };
    let backend = BACKEND.get_or_init(|| {
        llama_cpp_2::llama_backend::LlamaBackend::init().expect("llama backend init")
    });
    let loaded = LoadedModel::load(backend, std::path::Path::new(&model_path))
        .unwrap_or_else(|e| panic!("model load failed: {e}"));
    let n_embd = loaded.model.n_embd() as usize;
    let n_embd_out = loaded.model.n_embd_out() as usize;
    assert_eq!((n_embd, n_embd_out), (2560, 512));
    let vocab = loaded.model.vocab();
    let tokens = vocab.tokenize(
        "The deployment failed again on Friday.".as_bytes(),
        true,
        true,
    );
    assert!(tokens.len() >= 4);
    let copies = n_embd / n_embd_out;
    let params = llama_cpp_2::context::params::LlamaContextParams::default()
        .with_n_ctx(Some(std::num::NonZeroU32::new(8192).unwrap()))
        .with_n_batch(2048)
        .with_n_ubatch(2048)
        .with_n_seq_max(copies as u32)
        .with_embeddings(true);
    let mut ctx = loaded
        .model
        .new_context(backend, params)
        .expect("context create");
    // The stock comparison decode runs the SAME padded token
    // sequence the wide read decodes (prompt + filler repeats):
    // the recurrent kernels' chunking depends on sequence
    // length, so a short stock decode of the bare prompt is
    // not bit-comparable (measured 2026-12-07: prefix diff
    // 0.49 on outlier channels, ~1.5% of row norm, between a
    // 40-token and an 8-token decode of one prefix). Same
    // length, same shapes: any remaining prefix divergence is
    // layout, not numerics.
    let mut padded: Vec<llama_cpp_2::token::LlamaToken> = Vec::new();
    for _ in 0..copies {
        padded.extend(tokens.iter().copied());
    }
    let stock = embed_tokens(&mut ctx, &padded).expect("stock embed");
    let wide = embed_tokens_wide(&mut ctx, &tokens, n_embd, n_embd_out, 2048).expect("wide embed");
    assert_eq!(wide.len(), tokens.len());
    // Compare the two reads as flat buffers: the stock read's
    // first L*n_embd_out floats are the tensor's first
    // L*n_embd_out floats; the wide read's rows, flattened,
    // must agree on exactly that prefix (they are two decodes
    // of one tensor, same sequence length).
    let stock_flat: Vec<f32> = stock.iter().flatten().copied().collect();
    let wide_flat: Vec<f32> = wide.iter().flatten().copied().collect();
    let mut max_diff = 0.0f32;
    for i in 0..tokens.len() * n_embd_out {
        max_diff = max_diff.max((wide_flat[i] - stock_flat[i]).abs());
    }
    for (r, row) in wide.iter().enumerate() {
        assert_eq!(row.len(), n_embd);
        // The five 512-blocks of a real hidden row differ.
        let b0 = &row[0..n_embd_out];
        assert!(
            (1..copies).any(|c| row[c * n_embd_out..(c + 1) * n_embd_out] != *b0),
            "row {r}: all {copies} blocks identical — not a full-width hidden row"
        );
    }
    eprintln!("wide-vs-stock prefix max abs diff: {max_diff}");
    assert!(
        max_diff < 5e-3,
        "wide read prefix diverges from the stock flat read: {max_diff}"
    );
    // Causal-truncation control: row k of the full decode must
    // equal row k of a decode of the first k + 1 tokens alone
    // (attention is causal; later tokens cannot reach back).
    // The prefix comparison above cannot see rows past the
    // first tokens.len()/copies — this control can, and it is
    // the one that catches layout bugs of the per-sequence
    // split class (measured 2026-12-07: rows past that point
    // repeated with period tokens.len()/copies under the
    // multi-sequence design this read replaced).
    let k = tokens.len() - 2;
    let truncated = &tokens[..=k];
    let wide_trunc =
        embed_tokens_wide(&mut ctx, truncated, n_embd, n_embd_out, 2048).expect("truncated wide");
    let mut trunc_diff = 0.0f32;
    for i in 0..n_embd {
        trunc_diff = trunc_diff.max((wide_trunc[k][i] - wide[k][i]).abs());
    }
    eprintln!("causal-truncation row {k} max abs diff: {trunc_diff}");
    assert!(
        trunc_diff < 5e-3,
        "wide read row {k} disagrees with its truncated decode: {trunc_diff}"
    );
}
