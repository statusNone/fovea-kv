// SPDX-License-Identifier: MIT
//! Live CPU-only ABI & inference smoke test for the Rust `fovea-kv` crate.
//! Exercises encode_page, sharp mount, bokeh +512 mount, invalid delta bounds,
//! stream_begin, stream_append, stream_generate (</tool_call> stop + gaze + W_sig),
//! stream_evict_ring, pool_stats, CKVP0001 roundtrip, and RAII Drop cleanup.

use fovea_kv::{Config, FoveaKv, GenConfig, HudSpan, PageMode, Status, StopReason, FOVEA_KV_ABI_VERSION};
use std::path::PathBuf;

fn model_06b_path() -> PathBuf {
    if let Ok(p) = std::env::var("FOVEA_KV_TEST_MODEL") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())
        .expect("repo root")
        .join("models")
        .join("gguf")
        .join("Qwen3-0.6B-Q8_0.gguf")
}

#[test]
fn rust_abi_live_cpu_smoke() -> Result<(), Box<dyn std::error::Error>> {
    if FoveaKv::abi_version() != FOVEA_KV_ABI_VERSION {
        return Err("ABI version mismatch".into());
    }

    let model = model_06b_path();
    let mut cfg = Config::new(model.to_string_lossy().into_owned());
    cfg.n_ctx = 2048;
    cfg.band1_pool_cap = 512;
    cfg.band1_max_slots = 4;
    cfg.ngl = 0; // Strictly CPU-only!
    cfg.threads = 8;

    let mut kv = FoveaKv::open(&cfg)?;
    let info = kv.model_info()?;
    let arch = kv.arch_info()?;
    if arch.kind() != fovea_kv::ArchKind::PureGqa
        || arch.is_hybrid
        || !arch.rope_bokeh_supported
        || !arch.global_attn_layers().eq(0..28)
    {
        return Err("invalid GQA architecture".into());
    }
    if info.n_layer != 28 || info.resolved_gaze_layer != 16 || info.resolved_wsig_layer != 18 {
        return Err(format!("Unexpected 0.6B auto-depth: {:?}", info).into());
    }
    if info.open_nvidia_fds != 0 || info.model_load_count != 1 {
        return Err(format!("GPU FD or model_load_count violation: {:?}", info).into());
    }

    let n_sink = kv.set_sinks_text("Rust ABI anchor block.\n")?;
    if n_sink == 0 {
        return Err("set_sinks_text returned 0".into());
    }

    let hud_txt = "HUD:\nrec0: alpha router config\nrec1: beta billing table\n";
    let s0 = hud_txt.find("rec0:").ok_or("span0 missing")? as u32;
    let e0 = (hud_txt[s0 as usize..].find('\n').ok_or("nl0")? as u32) + s0 + 1;
    let s1 = hud_txt.find("rec1:").ok_or("span1 missing")? as u32;
    let e1 = (hud_txt[s1 as usize..].find('\n').ok_or("nl1")? as u32) + s1 + 1;
    let n_hud = kv.set_hud(
        hud_txt,
        &[
            HudSpan { label: "rec0".into(), start: s0, end: e0, is_token_span: false },
            HudSpan { label: "rec1".into(), start: s1, end: e1, is_token_span: false },
        ],
    )?;
    if n_hud == 0 {
        return Err("set_hud returned 0".into());
    }

    // Encode Band-1 pages and inspect W_sig
    let m_bg = kv.pool_encode_page("rust_bg", "Background archive page: code=OLD11.\n")?;
    let m_fg = kv.pool_encode_page("rust_fg", "Foreground active page: code=RUST42.\n")?;
    if m_bg.n_tokens == 0 || m_fg.n_tokens == 0 || m_fg.content_sha256.len() != 64 {
        return Err("invalid page metadata".into());
    }
    let wsig = kv.pool_get_wsig("rust_fg")?;
    if wsig.len() != info.n_embd as usize || !wsig.iter().all(|v| v.is_finite()) {
        return Err("invalid W_sig vector".into());
    }

    // Bounds guard checks
    let err_neg = kv.pool_set_state("rust_bg", PageMode::Bokeh, -1).unwrap_err();
    let err_hi = kv.pool_set_state("rust_bg", PageMode::Bokeh, 4096).unwrap_err();
    if err_neg.status != Status::InvalidArg || err_hi.status != Status::InvalidArg {
        return Err("invalid bokeh delta was not rejected with InvalidArg".into());
    }

    // Mount bokeh +512 and sharp 0
    let mb = kv.pool_set_state("rust_bg", PageMode::Bokeh, 512)?;
    let mf = kv.pool_set_state("rust_fg", PageMode::Sharp, 0)?;
    if mf.pos_min != mb.pos_max + 1 + 512 {
        return Err(format!("bokeh +512 gap mismatch: bg={:?} fg={:?}", mb, mf).into());
    }

    // CKVP0001 save/reload roundtrip
    let tmp_ckvp = std::env::temp_dir().join(format!("fovea_kv_rust_{}.ckvp", std::process::id()));
    let tmp_str = tmp_ckvp.to_string_lossy().into_owned();
    kv.pool_save_ckvp("rust_fg", &tmp_str)?;
    kv.pool_evict("rust_fg")?;
    let m_re = kv.pool_load_ckvp("rust_fg", &tmp_str)?;
    let _ = std::fs::remove_file(&tmp_ckvp);
    if m_re.content_sha256 != m_fg.content_sha256 {
        return Err("CKVP reload sha256 mismatch".into());
    }
    kv.pool_set_state("rust_fg", PageMode::Sharp, 0)?;

    // Unbroken Band-2 stream + </tool_call> stop + stream_append + continuation
    let kva0 = kv.stream_begin("Inspect beta billing table and call tool.\n")?;
    if kva0 == 0 {
        return Err("stream_begin returned kv_active=0".into());
    }
    let mut gcfg = GenConfig::default();
    gcfg.max_tokens = 24;
    gcfg.stop_seqs = vec!["</tool_call>".to_string()];
    gcfg.force_text = Some("<tool_call>{\"id\":\"rust_fg\"}</tool_call>TRAIL".to_string());
    gcfg.capture_eplh = false;

    let r1 = kv.stream_generate(&gcfg)?;
    if r1.stop_reason != StopReason::StopSeq || r1.matched_stop.as_deref() != Some("</tool_call>") {
        return Err(format!("stop_seq failed: {:?}", r1.stop_reason).into());
    }
    if r1.hud_gaze.len() != 2 || r1.page_gaze.len() != 2 || (r1.gaze_mass_sum - 1.0).abs() > 1e-4 {
        return Err(format!("gaze telemetry invalid: sum={}", r1.gaze_mass_sum).into());
    }
    if r1.query_wsig.len() != info.n_embd as usize {
        return Err("query_wsig dimension mismatch".into());
    }

    let (app_nt, kva1) = kv.stream_append("\n<tool_response>code=RUST42</tool_response>\nAnswer: ")?;
    if app_nt == 0 || kva1 != r1.kv_active + app_nt {
        return Err("stream_append accounting mismatch".into());
    }

    let mut gcfg2 = GenConfig::default();
    gcfg2.max_tokens = 4;
    gcfg2.capture_eplh = false;
    gcfg2.capture_wsig = false;
    let r2 = kv.stream_generate(&gcfg2)?;
    if r2.token_ids.is_empty() {
        return Err("continuation generated 0 tokens".into());
    }

    let (dropped, kva2) = kv.stream_evict_ring(4)?;
    if dropped != 4 || kva2 != r2.kv_active - 4 {
        return Err("stream_evict_ring accounting mismatch".into());
    }

    let stats = kv.pool_stats()?;
    if stats.slots_used != 2 || stats.kv_active != kva2 {
        return Err(format!("pool_stats mismatch: {:?}", stats).into());
    }

    // Tokenize / detokenize roundtrip
    let sample = "Rust FFI café_αβγ";
    let toks = kv.tokenize(sample, false)?;
    let decoded = kv.detokenize(&toks)?;
    if decoded != sample {
        return Err(format!("tokenize/detokenize mismatch: {:?}", decoded).into());
    }

    // Clean RAII Drop on exit
    drop(kv);
    Ok(())
}

#[test]
fn rust_v1_0_1_empty_pool_shadow_sinks_gaze_parity() -> Result<(), Box<dyn std::error::Error>> {
    let model = model_06b_path();
    let mut cfg = Config::new(model.to_string_lossy().into_owned());
    cfg.n_ctx = 1024;
    cfg.band0_sink_cap = 256;
    cfg.band1_pool_cap = 256;
    cfg.band1_max_slots = 4;
    cfg.band2_ring_cap = 512;
    cfg.ngl = 0;
    cfg.threads = 4;

    let mut kv_seq = FoveaKv::open(&cfg)?;
    let mut kv_fresh = FoveaKv::open(&cfg)?;
    if kv_seq.model_info()?.open_nvidia_fds != 0 || kv_fresh.model_info()?.open_nvidia_fds != 0 {
        return Err("GPU FD violation in CPU-only regression test".into());
    }

    let sink1 = "<|im_start|>system\nFirst system prompt with fourteen exact tokens.<|im_end|>\n";
    let sink2 = "<|im_start|>system\nSecond distinct system prompt with extra words.<|im_end|>\n";
    let prompt = "Hi";

    // Two consecutive set_sinks_text() calls with empty Band-1 pool (slots_used == 0)
    let _ = kv_seq.set_sinks_text(sink1)?;
    let n2 = kv_seq.set_sinks_text(sink2)?;
    let st = kv_seq.pool_stats()?;
    if st.slots_used != 0 || st.band0_tokens != n2 {
        return Err(format!("unexpected stats after empty-pool shadow sink update: {:?}", st).into());
    }
    let _ = kv_seq.stream_begin(prompt)?;
    let lg_seq = kv_seq.get_logits()?;
    let mut gcfg = GenConfig::default();
    gcfg.max_tokens = 4;
    gcfg.temperature = 0.0;
    gcfg.capture_gaze = true;
    gcfg.capture_wsig = true;
    gcfg.capture_eplh = false;
    let r_seq = kv_seq.stream_generate(&gcfg)?;
    if (r_seq.gaze_mass_sum - 1.0).abs() > 1e-4 || r_seq.gaze_pad_mass.abs() > 1e-6 {
        return Err(format!(
            "attention conservation violated: sum={} pad={}",
            r_seq.gaze_mass_sum, r_seq.gaze_pad_mass
        )
        .into());
    }

    let _ = kv_fresh.set_sinks_text(sink2)?;
    let _ = kv_fresh.stream_begin(prompt)?;
    let lg_fresh = kv_fresh.get_logits()?;
    let r_fresh = kv_fresh.stream_generate(&gcfg)?;
    if r_seq.text != r_fresh.text || r_seq.token_ids != r_fresh.token_ids {
        return Err(format!(
            "output mismatch vs fresh context: seq={:?} fresh={:?}",
            r_seq.text, r_fresh.text
        )
        .into());
    }
    if lg_seq.len() != lg_fresh.len() {
        return Err("vocab size mismatch".into());
    }
    let max_diff = lg_seq
        .iter()
        .zip(lg_fresh.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    if !max_diff.is_finite() || max_diff != 0.0 {
        return Err(format!("expected exact 0.0 logit parity, got max_diff={max_diff}").into());
    }

    Ok(())
}
