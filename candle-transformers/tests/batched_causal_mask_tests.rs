// Regression tests for the batched causal mask bug: `causal_mask` used to build
// mask data for a single batch row while declaring the shape with a batch
// dimension `b`. `Tensor::from_slice` does not check that the data length
// matches the shape, so for b > 1 the mask tensor was backed by too little
// storage: on CPU this panics with an out-of-bounds slice access, on Metal/CUDA
// the kernels read past the end of the buffer, silently producing garbage
// (typically non-causal) masks for every row after the first.
//
// These tests run a tiny random-weight model with a batch of two different
// sequences and check that each row matches the same sequence run on its own.
//
// The model exercised here (`smollm3`) builds and consumes the explicit mask
// on a default CPU build: its attention has no fused / flash-attn fast path, so
// `causal_mask` is materialized and added to the scores via `broadcast_add`.
// That is exactly the code path the fix touches, so these tests fail before the
// fix (the mask tensor is backed by too little storage and the `broadcast_add`
// panics with an out-of-bounds slice access) and pass after it.
//
// `qwen3`/`qwen3_moe` are deliberately not tested this way: their CPU forward
// uses a fused kernel that masks internally and never materializes
// `causal_mask`, so a batched CPU forward would pass regardless of the mask
// shape. Those models share the exact same (previously buggy) helper, so the
// fix is exercised here through `smollm3`.
use candle::{DType, Device, Result, Tensor};
use candle_nn::{Activation, VarBuilder, VarMap};
use candle_transformers::models::smol::smollm3;

fn smollm3_config() -> smollm3::Config {
    smollm3::Config {
        vocab_size: 32,
        hidden_size: 16,
        intermediate_size: 32,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        max_position_embeddings: 32,
        tie_word_embeddings: true,
        rope_theta: 10000.,
        rms_norm_eps: 1e-6,
        hidden_act: Activation::Silu,
        attention_bias: None,
        attention_dropout: None,
        mlp_bias: None,
        sliding_window: None,
        use_sliding_window: None,
        rope_scaling: None,
        bos_token_id: None,
        eos_token_id: None,
        pad_token_id: None,
        max_window_layers: None,
        no_rope_layers: None,
        no_rope_layer_interval: None,
    }
}

fn assert_close(batched: &Tensor, single: &Tensor) -> Result<()> {
    let diff = (batched - single)?
        .abs()?
        .max_all()?
        .to_dtype(DType::F32)?
        .to_scalar::<f32>()?;
    assert!(
        diff < 1e-4,
        "batched row differs from single forward: {diff}"
    );
    Ok(())
}

// Each row of a batched forward must equal the same sequence run on its own.
// Before the fix, batch rows after the first were driven by an under-sized mask
// tensor, so this either panics (CPU) or silently diverges (Metal/CUDA).
#[test]
fn smollm3_batched_forward_matches_single() -> Result<()> {
    let device = Device::Cpu;
    let cfg = smollm3_config();
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let rows = [[3u32, 1, 4, 1, 5, 9, 2, 6], [2u32, 7, 1, 8, 2, 8, 1, 8]];

    let mut model = smollm3::Model::new(&cfg, vb.clone())?;
    let batched = model.forward(&Tensor::new(&rows, &device)?, 0)?;
    for (i, row) in rows.iter().enumerate() {
        // A fresh model instance shares the varmap weights but has empty kv caches.
        let mut model = smollm3::Model::new(&cfg, vb.clone())?;
        let single = model.forward(&Tensor::new(&[*row], &device)?, 0)?;
        assert_close(&batched.narrow(0, i, 1)?, &single)?;
    }
    Ok(())
}

// Two rows that share a token prefix must produce identical activations at the
// shared positions: under a correct causal mask a position only attends to
// itself and earlier positions, so a differing suffix cannot change earlier
// outputs. This is the exact invariant that a non-causal mask (the Metal/CUDA
// failure mode) breaks, and it holds independently of the single-row baseline.
#[test]
fn smollm3_shared_prefix_is_causal() -> Result<()> {
    let device = Device::Cpu;
    let cfg = smollm3_config();
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    // Rows agree on the first 4 tokens and differ afterwards.
    let prefix_len = 4;
    let rows = [[5u32, 2, 9, 7, 1, 1, 1, 1], [5u32, 2, 9, 7, 8, 8, 8, 8]];

    let mut model = smollm3::Model::new(&cfg, vb)?;
    let out = model.forward(&Tensor::new(&rows, &device)?, 0)?;
    let row0 = out.narrow(0, 0, 1)?.narrow(1, 0, prefix_len)?;
    let row1 = out.narrow(0, 1, 1)?.narrow(1, 0, prefix_len)?;
    assert_close(&row0, &row1)?;
    Ok(())
}
