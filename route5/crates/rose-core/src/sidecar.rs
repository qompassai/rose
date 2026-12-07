//! Kev decision sidecar (Owner ruling 2026-11-28: "Sidecar:
//! carry cls weights separately, project in rose-core").
//!
//! The decision model's classifier head — `cls.output.weight`
//! and `cls.output.bias`, the tensors the post-b11351 converter
//! wrote into the estate GGUF — travels in a small GGUF of its
//! own, because the pinned llama.cpp (stock b11351, canon pin)
//! has no qwen35 graph branch that can apply it. On the pin,
//! the graph's `t_embd` is the 2560-wide normed hidden state;
//! the 512-wide decision embedding space the Kev scoring is
//! defined over exists only as the projection
//! `embd = cls_out @ h + cls_out_b` over that hidden state.
//! This module loads the sidecar and computes the projection
//! in estate code, over the full-width hidden rows
//! [`crate::engine::embed_tokens_wide`] reads.
//!
//! Configuration (first match wins):
//!   1. the `ROSE5_KEV_SIDECAR_PATH` environment variable;
//!   2. the model-path sibling `<model>.cls.gguf`.
//!
//! Failure discipline: a kev decision model whose sidecar
//! cannot be resolved, loaded, or shape-checked fails loudly
//! at engine load. There is no fallback to the pre-sidecar
//! behaviour — scoring flat 512-float slices of the 2560-wide
//! hidden rows is precisely the defect this module exists to
//! remove (see the route-5 pilot record, cure rounds 1–4).

use crate::error::{Code, CoreError, Result};
use std::path::{Path, PathBuf};

/// Environment variable naming the sidecar GGUF explicitly.
pub const SIDECAR_ENV: &str = "ROSE5_KEV_SIDECAR_PATH";
/// Classifier weight tensor name (the converter's name).
pub const WEIGHT_NAME: &str = "cls.output.weight";
/// Classifier bias tensor name.
pub const BIAS_NAME: &str = "cls.output.bias";

const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF", little-endian
const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_Q8_0: u32 = 8;
const Q8_0_BLOCK_ELEMS: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 34; // f16 scale + 32 × i8

/// The loaded classifier head, dequantized to f32.
pub struct ClsSidecar {
    /// `[out_features][in_features]`, row-major.
    weight: Vec<f32>,
    /// `[out_features]`.
    bias: Vec<f32>,
    /// Hidden-state width the projection consumes (2560 for Kev).
    pub in_features: usize,
    /// Decision-embedding width the projection produces (512).
    pub out_features: usize,
    /// The file this sidecar was loaded from.
    pub path: PathBuf,
}

impl std::fmt::Debug for ClsSidecar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClsSidecar")
            .field("in_features", &self.in_features)
            .field("out_features", &self.out_features)
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

impl ClsSidecar {
    /// Resolve the sidecar path for a decision model: the
    /// environment override when set and non-empty, else the
    /// model-path sibling.
    pub fn resolve_path(model_path: &Path) -> PathBuf {
        if let Ok(p) = std::env::var(SIDECAR_ENV) {
            if !p.trim().is_empty() {
                return PathBuf::from(p);
            }
        }
        let mut s = model_path.as_os_str().to_owned();
        s.push(".cls.gguf");
        PathBuf::from(s)
    }

    /// Load the sidecar configured for `model_path` and assert
    /// its shapes against the model's own widths. Every failure
    /// is loud: a configured-but-broken sidecar must never
    /// degrade into a silent skip or a fallback projection.
    pub fn load_for_model(
        model_path: &Path,
        expect_in: usize,
        expect_out: usize,
    ) -> Result<ClsSidecar> {
        let path = Self::resolve_path(model_path);
        let sc = Self::load(&path).map_err(|e| {
            CoreError::new(
                Code::FailedPrecondition,
                format!(
                    "kev decision sidecar {} (for model {}): {} — set {SIDECAR_ENV} \
                     or place a sidecar at the model-path sibling <model>.cls.gguf",
                    path.display(),
                    model_path.display(),
                    e.message
                ),
            )
        })?;
        if sc.in_features != expect_in || sc.out_features != expect_out {
            return Err(CoreError::new(
                Code::FailedPrecondition,
                format!(
                    "kev decision sidecar {} shape mismatch: projection is \
                     {} -> {}, model expects hidden {} -> embedding {}",
                    path.display(),
                    sc.in_features,
                    sc.out_features,
                    expect_in,
                    expect_out
                ),
            ));
        }
        Ok(sc)
    }

    /// Parse a sidecar GGUF from disk. Strict and minimal: only
    /// the two classifier tensors are read, every structural
    /// expectation is asserted, and any deviation is an error.
    pub fn load(path: &Path) -> Result<ClsSidecar> {
        let bytes = std::fs::read(path).map_err(|e| {
            CoreError::new(
                Code::FailedPrecondition,
                format!("cannot read sidecar {}: {e}", path.display()),
            )
        })?;
        Self::from_bytes(&bytes, path.to_path_buf())
    }

    /// Parse a sidecar from memory (the loader's core; kept
    /// separate so the shape guards are unit-testable without
    /// a model file).
    pub fn from_bytes(bytes: &[u8], path: PathBuf) -> Result<ClsSidecar> {
        let mut cur = Cursor { b: bytes, pos: 0 };
        let magic = cur.u32()?;
        if magic != GGUF_MAGIC {
            return Err(bad(format!(
                "not a GGUF file (magic {magic:#010x}) in {}",
                path.display()
            )));
        }
        let version = cur.u32()?;
        if version != 2 && version != 3 {
            return Err(bad(format!(
                "unsupported GGUF version {version} in {}",
                path.display()
            )));
        }
        let tensor_count = cur.u64()?;
        let kv_count = cur.u64()?;
        let mut alignment: u64 = 32;
        for _ in 0..kv_count {
            let key = cur.string()?;
            let vt = cur.u32()?;
            if key == "general.alignment" {
                if vt != 4 {
                    return Err(bad("general.alignment is not u32".into()));
                }
                alignment = cur.u32()? as u64;
            } else {
                cur.skip_value(vt)?;
            }
        }
        if alignment == 0 || alignment & (alignment - 1) != 0 {
            return Err(bad(format!("alignment {alignment} not a power of two")));
        }
        struct TInfo {
            name: String,
            dims: Vec<u64>,
            ty: u32,
            offset: u64,
        }
        let mut infos = Vec::new();
        for _ in 0..tensor_count {
            let name = cur.string()?;
            let n_dims = cur.u32()? as usize;
            if n_dims == 0 || n_dims > 4 {
                return Err(bad(format!("tensor {name}: n_dims {n_dims}")));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cur.u64()?);
            }
            let ty = cur.u32()?;
            let offset = cur.u64()?;
            infos.push(TInfo {
                name,
                dims,
                ty,
                offset,
            });
        }
        let data_start = align_up(cur.pos as u64, alignment) as usize;
        let tensor_bytes = |info: &TInfo| -> Result<&[u8]> {
            let elems: u64 = info.dims.iter().product();
            let n = tensor_nbytes(info.ty, elems, &info.name)?;
            let start = data_start
                .checked_add(info.offset as usize)
                .filter(|s| *s <= bytes.len())
                .ok_or_else(|| bad(format!("tensor {} offset out of range", info.name)))?;
            bytes.get(start..start + n).ok_or_else(|| {
                bad(format!(
                    "tensor {} byte range [{start}, {}) exceeds file length {}",
                    info.name,
                    start + n,
                    bytes.len()
                ))
            })
        };
        let find = |name: &str| -> Result<&TInfo> {
            infos
                .iter()
                .find(|t| t.name == name)
                .ok_or_else(|| bad(format!("tensor {name} absent from {}", path.display())))
        };

        let w = find(WEIGHT_NAME)?;
        if w.ty != GGML_TYPE_Q8_0 {
            return Err(bad(format!(
                "{WEIGHT_NAME}: type {} is not Q8_0 ({GGML_TYPE_Q8_0})",
                w.ty
            )));
        }
        if w.dims.len() != 2 {
            return Err(bad(format!(
                "{WEIGHT_NAME}: dims {:?}, expected [in, out]",
                w.dims
            )));
        }
        let (in_features, out_features) = (w.dims[0] as usize, w.dims[1] as usize);
        if in_features == 0 || !in_features.is_multiple_of(Q8_0_BLOCK_ELEMS) {
            return Err(bad(format!(
                "{WEIGHT_NAME}: in-features {in_features} not a positive multiple of {Q8_0_BLOCK_ELEMS}"
            )));
        }
        let wraw = tensor_bytes(w)?;
        let weight = dequantize_q8_0(wraw, in_features * out_features)?;

        let binfo = find(BIAS_NAME)?;
        if binfo.ty != GGML_TYPE_F32 {
            return Err(bad(format!(
                "{BIAS_NAME}: type {} is not F32 ({GGML_TYPE_F32})",
                binfo.ty
            )));
        }
        if binfo.dims != [out_features as u64] {
            return Err(bad(format!(
                "{BIAS_NAME}: dims {:?}, expected [{out_features}] to match {WEIGHT_NAME}",
                binfo.dims
            )));
        }
        let braw = tensor_bytes(binfo)?;
        let mut bias = Vec::with_capacity(out_features);
        for chunk in braw.as_chunks::<4>().0 {
            bias.push(f32::from_le_bytes(*chunk));
        }
        if weight.iter().chain(bias.iter()).any(|v| !v.is_finite()) {
            return Err(bad(format!(
                "non-finite value in sidecar tensors in {}",
                path.display()
            )));
        }
        Ok(ClsSidecar {
            weight,
            bias,
            in_features,
            out_features,
            path,
        })
    }

    /// Project one hidden row: `embd = W @ h + b`. The width
    /// guard is the brief's planted-error control surface: a
    /// hidden row that is not exactly `in_features` wide (for
    /// instance the context's default 512-float flat slice) is
    /// refused loudly, never scored.
    pub fn project_row(&self, hidden: &[f32]) -> Result<Vec<f32>> {
        if hidden.len() != self.in_features {
            return Err(CoreError::internal(format!(
                "hidden-state width mismatch: sidecar projection expects \
                 {}-wide hidden rows, got {}",
                self.in_features,
                hidden.len()
            )));
        }
        if hidden.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::internal(
                "hidden-state row contains a non-finite value",
            ));
        }
        let mut out = self.bias.clone();
        for (o, dst) in out.iter_mut().enumerate() {
            let row = &self.weight[o * self.in_features..(o + 1) * self.in_features];
            let mut acc = 0.0f32;
            for (w, h) in row.iter().zip(hidden.iter()) {
                acc += w * h;
            }
            *dst += acc;
        }
        Ok(out)
    }

    /// Project a flat buffer of `n_tokens` hidden rows, each
    /// `row_width` wide. Both the width and the total length
    /// are guarded; this is the projection entry point the
    /// decision engine uses.
    pub fn project_rows(
        &self,
        hidden: &[f32],
        n_tokens: usize,
        row_width: usize,
    ) -> Result<Vec<Vec<f32>>> {
        if row_width != self.in_features {
            return Err(CoreError::internal(format!(
                "hidden-state width mismatch: sidecar projection expects \
                 {}-wide hidden rows, got {row_width}",
                self.in_features
            )));
        }
        if hidden.len() != n_tokens * row_width {
            return Err(CoreError::internal(format!(
                "hidden-state buffer length mismatch: {} values for \
                 {n_tokens} rows of width {row_width}",
                hidden.len()
            )));
        }
        let mut out = Vec::with_capacity(n_tokens);
        for r in 0..n_tokens {
            out.push(self.project_row(&hidden[r * row_width..(r + 1) * row_width])?);
        }
        Ok(out)
    }
}

fn bad(msg: String) -> CoreError {
    CoreError::new(Code::FailedPrecondition, msg)
}

fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) & !(a - 1)
}

fn tensor_nbytes(ty: u32, elems: u64, name: &str) -> Result<usize> {
    match ty {
        GGML_TYPE_F32 => Ok((elems * 4) as usize),
        GGML_TYPE_Q8_0 => {
            if !elems.is_multiple_of(Q8_0_BLOCK_ELEMS as u64) {
                return Err(bad(format!(
                    "tensor {name}: Q8_0 element count {elems} not a multiple of {Q8_0_BLOCK_ELEMS}"
                )));
            }
            Ok((elems / Q8_0_BLOCK_ELEMS as u64) as usize * Q8_0_BLOCK_BYTES)
        }
        _ => Err(bad(format!(
            "tensor {name}: unsupported type {ty} in a cls sidecar"
        ))),
    }
}

/// Dequantize Q8_0 blocks (f16 scale + 32 × i8) to f32 values,
/// in stored order: `[out][in]` with `in` fastest, matching
/// the GGUF dims `[in, out]` of `cls.output.weight`.
fn dequantize_q8_0(raw: &[u8], elems: usize) -> Result<Vec<f32>> {
    let blocks = elems / Q8_0_BLOCK_ELEMS;
    if raw.len() != blocks * Q8_0_BLOCK_BYTES {
        return Err(bad(format!(
            "Q8_0 byte length {} does not match {elems} elements",
            raw.len()
        )));
    }
    let mut out = Vec::with_capacity(elems);
    for b in 0..blocks {
        let blk = &raw[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
        let scale = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for j in 0..Q8_0_BLOCK_ELEMS {
            out.push(scale * blk[2 + j] as i8 as f32);
        }
    }
    Ok(out)
}

/// Exact IEEE 754 half → single conversion.
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            // Subnormal half: normalize.
            let mut e = -14i32;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3ff;
            (sign << 31) | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (255 << 23) | (frac << 13)
    } else {
        (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// Bounds-checked little-endian cursor over the GGUF header.
struct Cursor<'a> {
    b: &'a [u8],
    pos: usize,
}

impl Cursor<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        let s = self
            .b
            .get(self.pos..self.pos + n)
            .ok_or_else(|| bad("unexpected end of GGUF header".into()))?;
        self.pos += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        let c = self.take(4)?;
        Ok(u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
    }
    fn u64(&mut self) -> Result<u64> {
        let c = self.take(8)?;
        Ok(u64::from_le_bytes([
            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
        ]))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        let raw = self.take(n)?;
        String::from_utf8(raw.to_vec()).map_err(|_| bad("GGUF string is not valid UTF-8".into()))
    }
    fn skip_value(&mut self, vt: u32) -> Result<()> {
        match vt {
            0 | 1 | 7 => {
                self.take(1)?;
            }
            2 | 3 => {
                self.take(2)?;
            }
            4..=6 => {
                self.take(4)?;
            }
            10..=12 => {
                self.take(8)?;
            }
            8 => {
                self.string()?;
            }
            9 => {
                let st = self.u32()?;
                let n = self.u64()?;
                for _ in 0..n {
                    self.skip_value(st)?;
                }
            }
            _ => return Err(bad(format!("unknown GGUF value type {vt}"))),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_sidecar(in_f: usize, out_f: usize) -> ClsSidecar {
        // Weight rows are basis vectors scaled by (o+1); bias is
        // the row index, so projections are hand-computable.
        let mut weight = vec![0.0f32; in_f * out_f];
        for o in 0..out_f {
            weight[o * in_f + (o % in_f)] = (o + 1) as f32;
        }
        ClsSidecar {
            weight,
            bias: (0..out_f).map(|o| o as f32).collect(),
            in_features: in_f,
            out_features: out_f,
            path: PathBuf::from("synthetic"),
        }
    }

    #[test]
    fn projection_math_is_the_classifier_head() {
        let sc = synthetic_sidecar(4, 3);
        let h = [1.0f32, 2.0, 3.0, 4.0];
        let out = sc.project_row(&h).expect("projection");
        // row0: 1*h[0] + 0 = 1; row1: 2*h[1] + 1 = 5; row2: 3*h[2] + 2 = 11
        assert_eq!(out, vec![1.0, 5.0, 11.0]);
    }

    #[test]
    fn width_guard_trips_on_flat_slice() {
        // The pre-sidecar defect fed 512-wide flat slices where
        // the projection needs the full hidden width; the guard
        // must refuse exactly that shape of input.
        let sc = synthetic_sidecar(2560, 512);
        let flat_slice = vec![0.0f32; 512];
        let err = sc.project_row(&flat_slice).unwrap_err();
        assert!(err.message.contains("width mismatch"), "{}", err.message);
        let err = sc.project_rows(&flat_slice, 1, 512).unwrap_err();
        assert!(err.message.contains("width mismatch"), "{}", err.message);
        // A length that disagrees with the declared row count
        // is refused too.
        let buf = vec![0.0f32; 2560];
        let err = sc.project_rows(&buf, 2, 2560).unwrap_err();
        assert!(err.message.contains("length mismatch"), "{}", err.message);
    }

    #[test]
    fn f16_decode_is_exact() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        assert_eq!(f16_to_f32(0x3555), 0.333251953125);
    }
}
