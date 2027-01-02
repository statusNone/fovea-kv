// SPDX-License-Identifier: MIT
//! Safe Rust wrapper directly over `include/fovea_kv.h` / `libfovea_kv.so` (ABI v1).
//! Zero external crate dependencies, zero JSON overhead, RAII `Drop` handle cleanup.

use std::ffi::{CStr, CString};
use std::fmt;
use std::os::raw::{c_char, c_int};
use std::ptr;

pub const FOVEA_KV_ABI_VERSION: u32 = 1;
pub const FOVEA_KV_MAX_BOKEH_DELTA: i32 = 2048;
pub const FOVEA_KV_SHA256_HEX_LEN: usize = 65;

pub const FOVEA_KV_BACKEND_ABI_V1: u32 = 1;
pub const FOVEA_KV_CAP_PAGE_TABLE: u64 = 1 << 0;
pub const FOVEA_KV_CAP_ROPE_BOKEH: u64 = 1 << 1;
pub const FOVEA_KV_CAP_NOPE_DIMMER: u64 = 1 << 2;
pub const FOVEA_KV_CAP_GAZE: u64 = 1 << 3;
pub const FOVEA_KV_CAP_WSIG_TAP: u64 = 1 << 4;
pub const FOVEA_KV_CAP_EARLY_ABORT: u64 = 1 << 5;
pub const FOVEA_KV_CAP_ELASTIC_LOOPS: u64 = 1 << 6;
pub const FOVEA_KV_CAP_RECURRENT_ISOLATED: u64 = 1 << 7;
pub const FOVEA_KV_CAP_CKVP_WARM: u64 = 1 << 8;
pub const FOVEA_KV_CAP_CLAMPED_CLOCK: u64 = 1 << 9;
pub const FOVEA_KV_CAP_EARLY_LANDING: u64 = 1 << 10;

pub const FOVEA_KV_COMPASS_ABI_VERSION: u32 = 0x0002_0400;
pub const FOVEA_KV_COMPASS_TOP_K: usize = 8;
pub const FOVEA_KV_COMPASS_INVALID_ID: u32 = 0xFFFF_FFFF;

pub const FOVEA_KV_LM_EMPTY: u8 = 0;
pub const FOVEA_KV_LM_ACTION: u8 = 1;
pub const FOVEA_KV_LM_MOUNTED: u8 = 2;
pub const FOVEA_KV_LM_TOPIC: u8 = 3;
pub const FOVEA_KV_LM_DISTRACTOR: u8 = 4;

pub const FOVEA_KV_COMPASS_ASYNC_NONBLOCKING: i32 = 0;
pub const FOVEA_KV_COMPASS_SYNC_IMMEDIATE: i32 = 1;

pub const FOVEA_KV_COMPASS_POOL_LAST_ROW: i32 = 0;
pub const FOVEA_KV_COMPASS_POOL_MEAN_ALL: i32 = 1;

pub const FOVEA_KV_PACK_ID_MAX: usize = 128;

pub mod sys {
    use std::os::raw::{c_char, c_double, c_float, c_int};

    #[repr(C)]
    pub struct fovea_kv_handle {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct fovea_kv_config_t {
        pub model_path: *const c_char,
        pub eplh_path: *const c_char,
        pub n_ctx: u32,
        pub band0_sink_cap: u32,
        pub band1_pool_cap: u32,
        pub band1_max_slots: u32,
        pub band2_ring_cap: u32,
        pub n_ubatch: u32,
        pub ngl: i32,
        pub threads: i32,
        pub gaze_layer: i32,
        pub wsig_layer: i32,
        pub auto_evict_lru: bool,
        pub enable_taps: bool,
    }

    #[repr(C)]
    #[derive(Default, Debug, Clone, Copy)]
    pub struct fovea_kv_model_info_t {
        pub n_layer: u32,
        pub n_embd: u32,
        pub n_head: u32,
        pub n_head_kv: u32,
        pub vocab_size: u32,
        pub resolved_gaze_layer: u32,
        pub resolved_wsig_layer: u32,
        pub model_load_count: u32,
        pub memory_can_shift: bool,
        pub open_nvidia_fds: i32,
    }

    #[repr(C)]
    #[derive(Debug, Clone)]
    pub struct fovea_kv_arch_info_t {
        pub arch_kind: c_int,
        pub n_layer: u32,
        pub n_global_attn_layers: u32,
        pub is_hybrid: bool,
        pub is_nope: bool,
        pub rope_bokeh_supported: bool,
        pub kv_bytes_per_token: u64,
        pub global_attn_mask: [u64; 64],
    }

    #[repr(C)]
    pub struct fovea_kv_span_t {
        pub label: *const c_char,
        pub start: u32,
        pub end: u32,
        pub is_token_span: bool,
    }

    #[repr(C)]
    pub struct fovea_kv_page_meta_t {
        pub n_tokens: u32,
        pub seq_id: i32,
        pub mode: c_int,
        pub rope_delta: i32,
        pub pos_min: i32,
        pub pos_max: i32,
        pub wsig_dim: u32,
        pub content_sha256: [c_char; super::FOVEA_KV_SHA256_HEX_LEN],
    }

    #[repr(C)]
    #[derive(Default, Debug, Clone, Copy)]
    pub struct fovea_kv_stats_t {
        pub kv_active: u32,
        pub logical_pos: u32,
        pub band0_tokens: u32,
        pub band1_mounted_tokens: u32,
        pub band1_pinned_tokens: u32,
        pub band1_pool_cap: u32,
        pub hud_tokens: u32,
        pub band2_tokens: u32,
        pub slots_used: u32,
        pub slots_max: u32,
        pub evictions_total: u64,
        pub last_mount_us: c_double,
    }

    #[repr(C)]
    pub struct fovea_kv_gen_cfg_t {
        pub max_tokens: u32,
        pub temperature: c_float,
        pub top_p: c_float,
        pub seed: u64,
        pub stop_seqs: *const *const c_char,
        pub n_stop_seqs: usize,
        pub capture_gaze: bool,
        pub capture_wsig: bool,
        pub capture_eplh: bool,
        pub force_text: *const c_char,
    }

    #[repr(C)]
    pub struct fovea_kv_gaze_entry_t {
        pub label: *mut c_char,
        pub raw_mass: c_double,
        pub norm_mass: c_double,
        pub n_tokens: u32,
    }

    #[repr(C)]
    #[derive(Default, Debug, Clone, Copy)]
    pub struct fovea_kv_eplh_t {
        pub valid: bool,
        pub p_gap: c_double,
        pub p_lock: c_double,
        pub p_epi: c_double,
        pub p_skill: c_double,
        pub p_none: c_double,
        pub full_vocab_entropy: c_double,
        pub top1_prob: c_double,
        pub top2_margin: c_double,
    }

    #[repr(C)]
    pub struct fovea_kv_gen_result_t {
        pub text: *mut c_char,
        pub text_len: usize,
        pub token_ids: *mut i32,
        pub n_tokens: usize,
        pub stop_reason: c_int,
        pub matched_stop: *mut c_char,
        pub kv_active: u32,
        pub logical_pos: u32,
        pub hud_gaze: *mut fovea_kv_gaze_entry_t,
        pub n_hud_gaze: usize,
        pub page_gaze: *mut fovea_kv_gaze_entry_t,
        pub n_page_gaze: usize,
        pub gaze_mass_sum: c_double,
        pub gaze_max_head_err: c_double,
        pub gaze_pad_mass: c_double,
        pub query_wsig: *mut c_float,
        pub query_wsig_dim: usize,
        pub eplh: fovea_kv_eplh_t,
        pub elapsed_ms: c_double,
    }

    #[repr(C)]
    pub struct fovea_kv_compass_handle {
        _private: [u8; 0],
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct fovea_kv_compass_hit_t {
        pub seq: u64,
        pub top_ids: [u32; 8],
        pub top_scores: [f32; 8],
        pub top_kinds: [u8; 8],
        pub action_id: u32,
        pub action_score: f32,
        pub mounted_id: u32,
        pub mounted_score: f32,
        pub topic_id: u32,
        pub topic_score: f32,
        pub topic_second_score: f32,
        pub n_active: u32,
        pub status: u32,
        pub reserved: u32,
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct fovea_kv_clock_policy_t {
        pub mode: c_int,
        pub total_loops: u32,
        pub cond_k: u32,
        pub land_at_loop: u32,
    }

    #[repr(C)]
    #[derive(Default, Debug, Clone, Copy, PartialEq)]
    pub struct fovea_kv_loop_gaze_t {
        pub loop_idx: i32,
        pub band1_mass: f32,
        pub delta_3_1_lag2: f32,
        pub delta_3_2: f32,
        pub p1_top_prob: f32,
        pub valid: u32,
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct fovea_kv_pack_cal_t {
        pub pack_id: [c_char; super::FOVEA_KV_PACK_ID_MAX],
        pub model_sha256: [c_char; super::FOVEA_KV_SHA256_HEX_LEN],
        pub tau_gaze: c_double,
        pub tau_delta_3_2: c_double,
        pub tau_wpk_mounted: c_double,
        pub tau_void: c_double,
        pub ema_alpha: c_double,
        pub hub_lambda: c_double,
    }

    #[repr(C)]
    pub struct fovea_kv_backend_v1_t {
        pub struct_size: usize,
        pub abi_version: u32,
        pub capabilities: u64,
        pub name: *const c_char,
        pub destroy: Option<unsafe extern "C" fn(*mut std::ffi::c_void)>,
        pub last_error: Option<unsafe extern "C" fn(*mut std::ffi::c_void) -> *const c_char>,
        pub describe: Option<
            unsafe extern "C" fn(
                *mut std::ffi::c_void,
                *mut fovea_kv_model_info_t,
                *mut fovea_kv_arch_info_t,
            ) -> c_int,
        >,
        pub tokenize: Option<
            unsafe extern "C" fn(
                *mut std::ffi::c_void,
                *const c_char,
                bool,
                *mut i32,
                usize,
                *mut usize,
            ) -> c_int,
        >,
        pub detokenize: Option<
            unsafe extern "C" fn(
                *mut std::ffi::c_void,
                *const i32,
                usize,
                *mut c_char,
                usize,
                *mut usize,
            ) -> c_int,
        >,
        pub encode: Option<
            unsafe extern "C" fn(
                *mut std::ffi::c_void,
                *const i32,
                usize,
                usize,
                *mut *mut std::ffi::c_void,
            ) -> c_int,
        >,
        pub release_page:
            Option<unsafe extern "C" fn(*mut std::ffi::c_void, *mut std::ffi::c_void)>,
        pub page_bytes:
            Option<unsafe extern "C" fn(*mut std::ffi::c_void, *const std::ffi::c_void) -> usize>,
        pub mount: Option<
            unsafe extern "C" fn(*mut std::ffi::c_void, *mut std::ffi::c_void, i32, f32) -> c_int,
        >,
        pub unmount:
            Option<unsafe extern "C" fn(*mut std::ffi::c_void, *mut std::ffi::c_void) -> c_int>,
        pub clear: Option<unsafe extern "C" fn(*mut std::ffi::c_void) -> c_int>,
        pub reset: Option<unsafe extern "C" fn(*mut std::ffi::c_void) -> c_int>,
        pub forward: Option<
            unsafe extern "C" fn(
                *mut std::ffi::c_void,
                *const i32,
                usize,
                u32,
                *mut f32,
                usize,
                i32,
                *mut f32,
                usize,
            ) -> c_int,
        >,
        pub sample: Option<
            unsafe extern "C" fn(*mut std::ffi::c_void, *const f32, usize, *mut i32) -> c_int,
        >,
        pub gaze: Option<
            unsafe extern "C" fn(
                *mut std::ffi::c_void,
                *const std::ffi::c_void,
                u32,
                *mut f32,
            ) -> c_int,
        >,
        pub wsig: Option<
            unsafe extern "C" fn(
                *mut std::ffi::c_void,
                *const i32,
                usize,
                u32,
                bool,
                u32,
                *mut f32,
                usize,
            ) -> c_int,
        >,
        pub save_ckvp: Option<
            unsafe extern "C" fn(
                *mut std::ffi::c_void,
                *const std::ffi::c_void,
                *const c_char,
            ) -> c_int,
        >,
        pub load_ckvp: Option<
            unsafe extern "C" fn(
                *mut std::ffi::c_void,
                *const c_char,
                *mut *mut std::ffi::c_void,
                *mut fovea_kv_page_meta_t,
            ) -> c_int,
        >,
        pub set_clock_policy: Option<
            unsafe extern "C" fn(*mut std::ffi::c_void, *const fovea_kv_clock_policy_t) -> i32,
        >,
        pub read_loop_gaze: Option<
            unsafe extern "C" fn(*mut std::ffi::c_void, i32, *mut fovea_kv_loop_gaze_t) -> i32,
        >,
    }

    extern "C" {
        pub fn fovea_kv_create_with_backend(
            v: *const fovea_kv_backend_v1_t,
            ctx: *mut std::ffi::c_void,
            cfg: *const fovea_kv_config_t,
            out: *mut *mut fovea_kv_handle,
        ) -> c_int;
        pub fn fovea_kv_backend_name(h: *const fovea_kv_handle) -> *const c_char;
        pub fn fovea_kv_backend_caps(h: *const fovea_kv_handle) -> u64;
        pub fn fovea_kv_pool_set_beta(
            h: *mut fovea_kv_handle,
            id: *const c_char,
            beta: f32,
        ) -> c_int;
        pub fn fovea_kv_page_gaze(
            h: *mut fovea_kv_handle,
            id: *const c_char,
            layer: u32,
            mass: *mut f32,
        ) -> c_int;
        pub fn fovea_kv_pool_page_bytes(
            h: *mut fovea_kv_handle,
            id: *const c_char,
            out: *mut usize,
        ) -> c_int;
        pub fn fovea_kv_set_backend_layers(h: *mut fovea_kv_handle, gaze: i32, wsig: i32) -> c_int;
        pub fn fovea_kv_set_backend_loops(h: *mut fovea_kv_handle, k: u32) -> c_int;
        pub fn fovea_kv_forward_tokens(
            h: *mut fovea_kv_handle,
            ids: *const i32,
            n: usize,
            k: u32,
        ) -> c_int;
        pub fn fovea_kv_query_wsig(h: *mut fovea_kv_handle, ids: *const i32, n: usize,
                                   out: *mut f32, width: usize) -> c_int;
        pub fn fovea_kv_read_wsig(
            h: *mut fovea_kv_handle,
            ids: *const i32,
            n: usize,
            layer: u32,
            early: bool,
            k: u32,
            out: *mut f32,
            width: usize,
        ) -> c_int;
        pub fn fovea_kv_abi_version() -> u32;
        pub fn fovea_kv_status_str(st: c_int) -> *const c_char;
        pub fn fovea_kv_load_profile(
            path: *const c_char,
            strict_hash: bool,
            cfg: *mut fovea_kv_config_t,
            bokeh_delta: *mut i32,
        ) -> c_int;
        pub fn fovea_kv_config_default(out: *mut fovea_kv_config_t);
        pub fn fovea_kv_gen_cfg_default(out: *mut fovea_kv_gen_cfg_t);
        pub fn fovea_kv_open(
            cfg: *const fovea_kv_config_t,
            out: *mut *mut fovea_kv_handle,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn fovea_kv_close(h: *mut fovea_kv_handle);
        pub fn fovea_kv_last_error(h: *mut fovea_kv_handle) -> *const c_char;
        pub fn fovea_kv_swa_info(h: *mut fovea_kv_handle, window: *mut u32) -> c_int;
        pub fn fovea_kv_arch_info(h: *mut fovea_kv_handle, out: *mut fovea_kv_arch_info_t) -> c_int;
        pub fn fovea_kv_model_info(h: *mut fovea_kv_handle, out: *mut fovea_kv_model_info_t) -> c_int;
        pub fn fovea_kv_set_sinks_text(
            h: *mut fovea_kv_handle,
            utf8_text: *const c_char,
            out_n_tokens: *mut u32,
        ) -> c_int;
        pub fn fovea_kv_set_hud(
            h: *mut fovea_kv_handle,
            utf8_text: *const c_char,
            spans: *const fovea_kv_span_t,
            n_spans: usize,
            out_n_tokens: *mut u32,
        ) -> c_int;
        pub fn fovea_kv_pool_encode_page(
            h: *mut fovea_kv_handle,
            page_id: *const c_char,
            utf8_text: *const c_char,
            out_meta: *mut fovea_kv_page_meta_t,
        ) -> c_int;
        pub fn fovea_kv_pool_get_wsig(
            h: *mut fovea_kv_handle,
            page_id: *const c_char,
            out_vec: *mut c_float,
            cap: usize,
            out_dim: *mut usize,
        ) -> c_int;
        pub fn fovea_kv_pool_get_page_meta(
            h: *mut fovea_kv_handle,
            page_id: *const c_char,
            out_meta: *mut fovea_kv_page_meta_t,
        ) -> c_int;
        pub fn fovea_kv_pool_set_state(
            h: *mut fovea_kv_handle,
            page_id: *const c_char,
            mode: c_int,
            rope_delta: i32,
        ) -> c_int;
        pub fn fovea_kv_pool_save_ckvp(
            h: *mut fovea_kv_handle,
            page_id: *const c_char,
            path: *const c_char,
        ) -> c_int;
        pub fn fovea_kv_pool_load_ckvp(
            h: *mut fovea_kv_handle,
            page_id: *const c_char,
            path: *const c_char,
            out_meta: *mut fovea_kv_page_meta_t,
        ) -> c_int;
        pub fn fovea_kv_pool_evict(h: *mut fovea_kv_handle, page_id: *const c_char) -> c_int;
        pub fn fovea_kv_pool_clear(h: *mut fovea_kv_handle) -> c_int;
        pub fn fovea_kv_pool_stats(h: *mut fovea_kv_handle, out: *mut fovea_kv_stats_t) -> c_int;
        pub fn fovea_kv_stream_begin(
            h: *mut fovea_kv_handle,
            prompt_utf8: *const c_char,
            out_kv_active: *mut u32,
        ) -> c_int;
        pub fn fovea_kv_stream_append(
            h: *mut fovea_kv_handle,
            utf8_text: *const c_char,
            out_n_tokens: *mut u32,
            out_kv_active: *mut u32,
        ) -> c_int;
        pub fn fovea_kv_stream_generate(
            h: *mut fovea_kv_handle,
            cfg: *const fovea_kv_gen_cfg_t,
            out: *mut fovea_kv_gen_result_t,
        ) -> c_int;
        pub fn fovea_kv_gen_result_free(res: *mut fovea_kv_gen_result_t);
        pub fn fovea_kv_stream_evict_ring(
            h: *mut fovea_kv_handle,
            drop_n_tokens: u32,
            out_dropped: *mut u32,
            out_kv_active: *mut u32,
        ) -> c_int;
        pub fn fovea_kv_stream_reset(h: *mut fovea_kv_handle) -> c_int;
        pub fn fovea_kv_lora_register(
            h: *mut fovea_kv_handle,
            slot_id: i32,
            gguf_path: *const c_char,
            min_layer: u32,
        ) -> c_int;
        pub fn fovea_kv_lora_set_active(
            h: *mut fovea_kv_handle,
            slot_id: i32,
            scale: c_float,
        ) -> c_int;
        pub fn fovea_kv_tokenize(
            h: *mut fovea_kv_handle,
            utf8_text: *const c_char,
            add_special: bool,
            out_ids: *mut i32,
            cap: usize,
            out_n: *mut usize,
        ) -> c_int;
        pub fn fovea_kv_detokenize(
            h: *mut fovea_kv_handle,
            ids: *const i32,
            n: usize,
            out_utf8: *mut c_char,
            cap: usize,
            out_len: *mut usize,
        ) -> c_int;
        pub fn fovea_kv_get_logits(
            h: *mut fovea_kv_handle,
            out_logits: *mut c_float,
            cap: usize,
            out_n: *mut usize,
        ) -> c_int;
        pub fn fovea_kv_set_clock_policy(
            h: *mut fovea_kv_handle,
            policy: *const fovea_kv_clock_policy_t,
        ) -> c_int;
        pub fn fovea_kv_read_loop_gaze(
            h: *mut fovea_kv_handle,
            loop_idx: i32,
            out: *mut fovea_kv_loop_gaze_t,
        ) -> c_int;
        pub fn fovea_kv_load_pack_cal_toml(
            path: *const c_char,
            out: *mut fovea_kv_pack_cal_t,
        ) -> c_int;
        pub fn fovea_kv_save_pack_cal_toml(
            path: *const c_char,
            cal: *const fovea_kv_pack_cal_t,
        ) -> c_int;
        pub fn fovea_kv_attach_compass(
            h: *mut fovea_kv_handle,
            compass: *mut fovea_kv_compass_handle,
            tap_layer: i32,
            pool_mode: i32,
            sync_mode: i32,
        ) -> c_int;
        pub fn fovea_kv_detach_compass(h: *mut fovea_kv_handle) -> c_int;
        pub fn fovea_kv_last_compass_hit(
            h: *mut fovea_kv_handle,
            out_hit: *mut fovea_kv_compass_hit_t,
        ) -> c_int;
        pub fn fovea_kv_compass_create(
            hidden_dim: i32,
            proj_dim: i32,
            max_landmarks: i32,
            top_k: i32,
        ) -> *mut fovea_kv_compass_handle;
        pub fn fovea_kv_compass_destroy(ctx: *mut fovea_kv_compass_handle);
        pub fn fovea_kv_compass_load_wpk_f16(
            ctx: *mut fovea_kv_compass_handle,
            wpk_f16: *const u16,
            bias_f32_opt: *const f32,
        ) -> i32;
        pub fn fovea_kv_compass_upload_landmarks_f16(
            ctx: *mut fovea_kv_compass_handle,
            count: i32,
            l_unit_f16: *const u16,
            ids: *const u32,
            kinds: *const u8,
        ) -> i32;
        pub fn fovea_kv_compass_update_slot_f16(
            ctx: *mut fovea_kv_compass_handle,
            slot: i32,
            id: u32,
            kind: u8,
            vec_unit_f16: *const u16,
        ) -> i32;
        pub fn fovea_kv_compass_set_ema(ctx: *mut fovea_kv_compass_handle, alpha: f32) -> i32;
        pub fn fovea_kv_compass_reset_ema(
            ctx: *mut fovea_kv_compass_handle,
            cuda_stream_opt: *mut std::ffi::c_void,
        ) -> i32;
        pub fn fovea_kv_compass_upload_hub_bias_f32(
            ctx: *mut fovea_kv_compass_handle,
            count: i32,
            hub_bias: *const f32,
            lambda_hub: f32,
        ) -> i32;
        pub fn fovea_kv_compass_set_hub_lambda(
            ctx: *mut fovea_kv_compass_handle,
            lambda_hub: f32,
        ) -> i32;
        pub fn fovea_kv_compass_eval_host(
            ctx: *mut fovea_kv_compass_handle,
            h_hidden_f32: *const f32,
            n_rows: i32,
            pool_mode: i32,
            out_hit: *mut fovea_kv_compass_hit_t,
        ) -> i32;
        pub fn fovea_kv_compass_copy_last_z_f32(
            ctx: *mut fovea_kv_compass_handle,
            h_z_out: *mut f32,
        ) -> i32;
        pub fn fovea_kv_compass_abi_version() -> u32;
        pub fn fovea_kv_compass_cuda_compiled() -> i32;
        pub fn fovea_kv_compass_last_error() -> *const c_char;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Status {
    Ok = 0,
    InvalidArg = 1,
    NotInitialized = 2,
    NotFound = 3,
    PoolFull = 4,
    CtxFull = 5,
    Io = 6,
    Corrupt = 7,
    NonFinite = 8,
    LoraRejected = 9,
    BufferTooSmall = 10,
    Internal = 11,
    Oom = 12,
    RingFull = 13,
}

impl From<c_int> for Status {
    fn from(code: c_int) -> Self {
        match code {
            0 => Status::Ok,
            1 => Status::InvalidArg,
            2 => Status::NotInitialized,
            3 => Status::NotFound,
            4 => Status::PoolFull,
            5 => Status::CtxFull,
            6 => Status::Io,
            7 => Status::Corrupt,
            8 => Status::NonFinite,
            9 => Status::LoraRejected,
            10 => Status::BufferTooSmall,
            12 => Status::Oom,
            13 => Status::RingFull,
            _ => Status::Internal,
        }
    }
}

#[derive(Debug, Clone)]
pub struct FoveaKvError {
    pub status: Status,
    pub message: String,
}

impl fmt::Display for FoveaKvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FoveaKvError({:?}): {}", self.status, self.message)
    }
}

impl std::error::Error for FoveaKvError {}

/// Native status for an operation outside the selected backend's capabilities.
pub const FOVEA_KV_ERR_UNSUPPORTED: i32 = 14;

/// Preserves extension status codes without widening the legacy Status enum.
#[derive(Debug)]
pub struct BackendError {
    pub code: i32,
    pub message: String,
}
impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "backend error {}: {}", self.code, self.message)
    }
}
impl std::error::Error for BackendError {}
impl From<FoveaKvError> for BackendError {
    fn from(err: FoveaKvError) -> Self {
        Self {
            code: err.status as i32,
            message: err.message,
        }
    }
}
impl From<BackendError> for FoveaKvError {
    fn from(err: BackendError) -> Self {
        Self {
            status: Status::from(err.code),
            message: err.to_string(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum PageMode {
    Inactive = 0,
    Sharp = 1,
    Bokeh = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    MaxTokens,
    Eog,
    StopSeq,
    RingLimit,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub model_path: String,
    pub eplh_path: Option<String>,
    pub n_ctx: u32,
    pub band0_sink_cap: u32,
    pub band1_pool_cap: u32,
    pub band1_max_slots: u32,
    pub band2_ring_cap: u32,
    pub n_ubatch: u32,
    pub ngl: i32,
    pub threads: i32,
    pub gaze_layer: i32,
    pub wsig_layer: i32,
    pub auto_evict_lru: bool,
    pub enable_taps: bool,
}

impl Config {
    /// Apply calibrated layers and return the delta for pool_set_state.
    /// With strict_hash, read and verify the full GGUF before applying either layer.
    pub fn load_profile(&mut self, path: &str, strict_hash: bool) -> Result<i32, FoveaKvError> {
        let model = to_cstring(&self.model_path)?;
        let profile = to_cstring(path)?;
        let mut raw = unsafe { std::mem::zeroed::<sys::fovea_kv_config_t>() };
        raw.model_path = model.as_ptr();
        let mut delta = 0;
        let rc = unsafe {
            sys::fovea_kv_load_profile(profile.as_ptr(), strict_hash, &mut raw, &mut delta)
        };
        if rc != 0 {
            return Err(FoveaKvError {
                status: Status::from(rc),
                message: "Cannot load calibration profile".to_owned(),
            });
        }
        self.gaze_layer = raw.gaze_layer;
        self.wsig_layer = raw.wsig_layer;
        Ok(delta)
    }

    pub fn new(model_path: impl Into<String>) -> Self {
        Self {
            model_path: model_path.into(),
            eplh_path: None,
            n_ctx: 4096,
            band0_sink_cap: 256,
            band1_pool_cap: 2048,
            band1_max_slots: 14,
            band2_ring_cap: 1024,
            n_ubatch: 256,
            ngl: 0,
            threads: 8,
            gaze_layer: -1,
            wsig_layer: -1,
            auto_evict_lru: false,
            enable_taps: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct HudSpan {
    pub label: String,
    pub start: u32,
    pub end: u32,
    pub is_token_span: bool,
}

#[derive(Debug, Clone)]
pub struct PageMeta {
    pub n_tokens: u32,
    pub seq_id: i32,
    pub mode: PageMode,
    pub rope_delta: i32,
    pub pos_min: i32,
    pub pos_max: i32,
    pub wsig_dim: u32,
    pub content_sha256: String,
}

#[derive(Debug, Clone)]
pub struct GazeEntry {
    pub label: String,
    pub raw_mass: f64,
    pub norm_mass: f64,
    pub n_tokens: u32,
}

#[derive(Debug, Clone)]
pub struct GenConfig {
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
    pub stop_seqs: Vec<String>,
    pub capture_gaze: bool,
    pub capture_wsig: bool,
    pub capture_eplh: bool,
    pub force_text: Option<String>,
}

impl Default for GenConfig {
    fn default() -> Self {
        Self {
            max_tokens: 128,
            temperature: 0.0,
            top_p: 1.0,
            seed: 1337,
            stop_seqs: Vec::new(),
            capture_gaze: true,
            capture_wsig: true,
            capture_eplh: true,
            force_text: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GenResult {
    pub text: String,
    pub token_ids: Vec<i32>,
    pub stop_reason: StopReason,
    pub matched_stop: Option<String>,
    pub kv_active: u32,
    pub logical_pos: u32,
    pub hud_gaze: Vec<GazeEntry>,
    pub page_gaze: Vec<GazeEntry>,
    pub gaze_mass_sum: f64,
    pub gaze_max_head_err: f64,
    pub gaze_pad_mass: f64,
    pub query_wsig: Vec<f32>,
    pub eplh: sys::fovea_kv_eplh_t,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchKind {
    PureGqa,
    HybridRecurrentRope,
    HybridRecurrentNope,
    UnsupportedSwa,
    UnsupportedRecurrent,
    SwaGlobal,
    Unknown(i32),
}

pub type ArchInfo = sys::fovea_kv_arch_info_t;

impl ArchInfo {
    pub fn kind(&self) -> ArchKind {
        match self.arch_kind {
            0 => ArchKind::PureGqa,
            1 => ArchKind::HybridRecurrentRope,
            2 => ArchKind::HybridRecurrentNope,
            3 => ArchKind::UnsupportedSwa,
            4 => ArchKind::UnsupportedRecurrent,
            5 => ArchKind::SwaGlobal,
            code => ArchKind::Unknown(code),
        }
    }

    pub fn global_attn_layers(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.n_layer.min(4096))
            .filter(|&i| self.global_attn_mask[(i / 64) as usize] & (1 << (i % 64)) != 0)
    }
}

pub type ModelInfo = sys::fovea_kv_model_info_t;
pub type PoolStats = sys::fovea_kv_stats_t;

fn to_cstring(s: &str) -> Result<CString, FoveaKvError> {
    CString::new(s).map_err(|_| FoveaKvError {
        status: Status::InvalidArg,
        message: "interior NUL byte in string".to_string(),
    })
}

fn page_meta_from_raw(raw: &sys::fovea_kv_page_meta_t) -> PageMeta {
    let sha = unsafe { CStr::from_ptr(raw.content_sha256.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    let mode = match raw.mode {
        1 => PageMode::Sharp,
        2 => PageMode::Bokeh,
        _ => PageMode::Inactive,
    };
    PageMeta {
        n_tokens: raw.n_tokens,
        seq_id: raw.seq_id,
        mode,
        rope_delta: raw.rope_delta,
        pos_min: raw.pos_min,
        pos_max: raw.pos_max,
        wsig_dim: raw.wsig_dim,
        content_sha256: sha,
    }
}

pub struct FoveaKv {
    handle: *mut sys::fovea_kv_handle,
    compass: Option<FoveaCompass>,
}

impl FoveaKv {
    pub fn abi_version() -> u32 {
        unsafe { sys::fovea_kv_abi_version() }
    }

    pub fn open(cfg: &Config) -> Result<Self, FoveaKvError> {
        Self::open_internal(cfg, None)
    }

    /// # Safety
    /// All callbacks and the context must satisfy the C ABI and remain valid
    /// until Drop. On failure ownership stays with the caller.
    pub unsafe fn with_backend(
        cfg: &Config,
        v: &sys::fovea_kv_backend_v1_t,
        ctx: *mut std::ffi::c_void,
    ) -> Result<Self, FoveaKvError> {
        Self::open_internal(cfg, Some((v, ctx)))
    }

    fn open_internal(
        cfg: &Config,
        backend: Option<(&sys::fovea_kv_backend_v1_t, *mut std::ffi::c_void)>,
    ) -> Result<Self, FoveaKvError> {
        let model_c = to_cstring(&cfg.model_path)?;
        let eplh_c = match &cfg.eplh_path {
            Some(p) if !p.is_empty() => Some(to_cstring(p)?),
            _ => None,
        };
        let mut raw = unsafe {
            let mut c = std::mem::zeroed::<sys::fovea_kv_config_t>();
            sys::fovea_kv_config_default(&mut c);
            c
        };
        raw.model_path = model_c.as_ptr();
        raw.eplh_path = eplh_c.as_ref().map_or(ptr::null(), |s| s.as_ptr());
        raw.n_ctx = cfg.n_ctx;
        raw.band0_sink_cap = cfg.band0_sink_cap;
        raw.band1_pool_cap = cfg.band1_pool_cap;
        raw.band1_max_slots = cfg.band1_max_slots;
        raw.band2_ring_cap = cfg.band2_ring_cap;
        raw.n_ubatch = cfg.n_ubatch;
        raw.ngl = cfg.ngl;
        raw.threads = cfg.threads;
        raw.gaze_layer = cfg.gaze_layer;
        raw.wsig_layer = cfg.wsig_layer;
        raw.auto_evict_lru = cfg.auto_evict_lru;
        raw.enable_taps = cfg.enable_taps;

        let mut handle: *mut sys::fovea_kv_handle = ptr::null_mut();
        let mut err_buf = [0 as c_char; 512];
        let rc = match backend {
            Some((v, ctx)) => unsafe {
                sys::fovea_kv_create_with_backend(v, ctx, &raw, &mut handle)
            },
            None => unsafe {
                sys::fovea_kv_open(&raw, &mut handle, err_buf.as_mut_ptr(), err_buf.len())
            },
        };
        if rc != 0 || handle.is_null() {
            let msg = unsafe {
                CStr::from_ptr(if backend.is_some() {
                    sys::fovea_kv_last_error(ptr::null_mut())
                } else {
                    err_buf.as_ptr()
                })
            }
            .to_string_lossy()
            .into_owned();
            return Err(FoveaKvError {
                status: Status::from(rc),
                message: msg,
            });
        }
        Ok(Self { handle, compass: None })
    }

    pub fn backend_caps(&self) -> u64 {
        unsafe { sys::fovea_kv_backend_caps(self.handle) }
    }
    pub fn backend_name(&self) -> String {
        unsafe { CStr::from_ptr(sys::fovea_kv_backend_name(self.handle)) }
            .to_string_lossy()
            .into_owned()
    }
    pub fn pool_set_beta(&mut self, id: &str, beta: f32) -> Result<(), BackendError> {
        let id = to_cstring(id)?;
        self.check_backend(unsafe { sys::fovea_kv_pool_set_beta(self.handle, id.as_ptr(), beta) })
    }
    pub fn page_gaze(&self, id: &str, layer: u32) -> Result<f32, BackendError> {
        let id = to_cstring(id)?;
        let mut mass = 0.0;
        self.check_backend(unsafe {
            sys::fovea_kv_page_gaze(self.handle, id.as_ptr(), layer, &mut mass)
        })?;
        Ok(mass)
    }
    pub fn pool_page_bytes(&self, id: &str) -> Result<usize, BackendError> {
        let id = to_cstring(id)?;
        let mut bytes = 0;
        self.check_backend(unsafe {
            sys::fovea_kv_pool_page_bytes(self.handle, id.as_ptr(), &mut bytes)
        })?;
        Ok(bytes)
    }
    pub fn set_backend_layers(&mut self, gaze: i32, wsig: i32) -> Result<(), FoveaKvError> {
        self.check(unsafe { sys::fovea_kv_set_backend_layers(self.handle, gaze, wsig) })
    }
    pub fn set_backend_loops(&mut self, k: u32) -> Result<(), FoveaKvError> {
        self.check(unsafe { sys::fovea_kv_set_backend_loops(self.handle, k) })
    }
    pub fn forward_tokens(&mut self, ids: &[i32], k: u32) -> Result<(), BackendError> {
        self.check_backend(unsafe {
            sys::fovea_kv_forward_tokens(self.handle, ids.as_ptr(), ids.len(), k)
        })
    }
    pub fn query_wsig(&mut self, ids: &[i32]) -> Result<Vec<f32>, FoveaKvError> {
        let mut out = vec![0.0; self.model_info()?.n_embd as usize];
        self.check(unsafe {
            sys::fovea_kv_query_wsig(self.handle, ids.as_ptr(), ids.len(), out.as_mut_ptr(), out.len())
        })?;
        Ok(out)
    }
    pub fn read_wsig(
        &mut self,
        ids: &[i32],
        layer: u32,
        early_abort: bool,
        k: u32,
    ) -> Result<Vec<f32>, BackendError> {
        let mut out = vec![0.0; self.model_info()?.n_embd as usize];
        self.check_backend(unsafe {
            sys::fovea_kv_read_wsig(
                self.handle,
                ids.as_ptr(),
                ids.len(),
                layer,
                early_abort,
                k,
                out.as_mut_ptr(),
                out.len(),
            )
        })?;
        Ok(out)
    }

    fn check_backend(&self, rc: c_int) -> Result<(), BackendError> {
        self.check(rc).map_err(|err| BackendError {
            code: rc,
            message: err.message,
        })
    }

    fn check(&self, rc: c_int) -> Result<(), FoveaKvError> {
        if rc == 0 {
            return Ok(());
        }
        let msg = unsafe {
            let p = sys::fovea_kv_last_error(self.handle);
            if p.is_null() {
                "unknown error".to_string()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        Err(FoveaKvError {
            status: Status::from(rc),
            message: msg,
        })
    }

    pub fn swa_info(&self) -> Result<u32, FoveaKvError> {
        let mut window = 0;
        self.check(unsafe { sys::fovea_kv_swa_info(self.handle, &mut window) })?;
        Ok(window)
    }

    pub fn arch_info(&self) -> Result<ArchInfo, FoveaKvError> {
        let mut info = std::mem::MaybeUninit::uninit();
        self.check(unsafe { sys::fovea_kv_arch_info(self.handle, info.as_mut_ptr()) })?;
        // The successful query writes every field.
        Ok(unsafe { info.assume_init() })
    }

    pub fn model_info(&self) -> Result<ModelInfo, FoveaKvError> {
        let mut info = ModelInfo::default();
        self.check(unsafe { sys::fovea_kv_model_info(self.handle, &mut info) })?;
        Ok(info)
    }

    pub fn set_sinks_text(&mut self, text: &str) -> Result<u32, FoveaKvError> {
        let c = to_cstring(text)?;
        let mut n_tok = 0u32;
        self.check(unsafe { sys::fovea_kv_set_sinks_text(self.handle, c.as_ptr(), &mut n_tok) })?;
        Ok(n_tok)
    }

    pub fn set_hud(&mut self, text: &str, spans: &[HudSpan]) -> Result<u32, FoveaKvError> {
        let text_c = to_cstring(text)?;
        let label_cs: Vec<CString> = spans
            .iter()
            .map(|s| to_cstring(&s.label))
            .collect::<Result<_, _>>()?;
        let raw_spans: Vec<sys::fovea_kv_span_t> = spans
            .iter()
            .zip(label_cs.iter())
            .map(|(s, lc)| sys::fovea_kv_span_t {
                label: lc.as_ptr(),
                start: s.start,
                end: s.end,
                is_token_span: s.is_token_span,
            })
            .collect();
        let mut n_tok = 0u32;
        let ptr = if raw_spans.is_empty() { ptr::null() } else { raw_spans.as_ptr() };
        self.check(unsafe {
            sys::fovea_kv_set_hud(self.handle, text_c.as_ptr(), ptr, raw_spans.len(), &mut n_tok)
        })?;
        Ok(n_tok)
    }

    pub fn pool_encode_page(&mut self, page_id: &str, text: &str) -> Result<PageMeta, FoveaKvError> {
        let pid_c = to_cstring(page_id)?;
        let txt_c = to_cstring(text)?;
        let mut raw = unsafe { std::mem::zeroed::<sys::fovea_kv_page_meta_t>() };
        self.check(unsafe {
            sys::fovea_kv_pool_encode_page(self.handle, pid_c.as_ptr(), txt_c.as_ptr(), &mut raw)
        })?;
        Ok(page_meta_from_raw(&raw))
    }

    pub fn pool_get_wsig(&self, page_id: &str) -> Result<Vec<f32>, FoveaKvError> {
        let pid_c = to_cstring(page_id)?;
        let mut dim = 0usize;
        self.check(unsafe {
            sys::fovea_kv_pool_get_wsig(self.handle, pid_c.as_ptr(), ptr::null_mut(), 0, &mut dim)
        })?;
        let mut vec = vec![0.0f32; dim];
        self.check(unsafe {
            sys::fovea_kv_pool_get_wsig(self.handle, pid_c.as_ptr(), vec.as_mut_ptr(), vec.len(), &mut dim)
        })?;
        Ok(vec)
    }

    pub fn pool_get_page_meta(&self, page_id: &str) -> Result<PageMeta, FoveaKvError> {
        let pid_c = to_cstring(page_id)?;
        let mut raw = unsafe { std::mem::zeroed::<sys::fovea_kv_page_meta_t>() };
        self.check(unsafe { sys::fovea_kv_pool_get_page_meta(self.handle, pid_c.as_ptr(), &mut raw) })?;
        Ok(page_meta_from_raw(&raw))
    }

    pub fn pool_set_state(
        &mut self,
        page_id: &str,
        mode: PageMode,
        rope_delta: i32,
    ) -> Result<PageMeta, FoveaKvError> {
        let pid_c = to_cstring(page_id)?;
        self.check(unsafe {
            sys::fovea_kv_pool_set_state(self.handle, pid_c.as_ptr(), mode as c_int, rope_delta)
        })?;
        self.pool_get_page_meta(page_id)
    }

    pub fn pool_save_ckvp(&self, page_id: &str, path: &str) -> Result<(), FoveaKvError> {
        let pid_c = to_cstring(page_id)?;
        let path_c = to_cstring(path)?;
        self.check(unsafe { sys::fovea_kv_pool_save_ckvp(self.handle, pid_c.as_ptr(), path_c.as_ptr()) })
    }

    pub fn pool_load_ckvp(&mut self, page_id: &str, path: &str) -> Result<PageMeta, FoveaKvError> {
        let pid_c = to_cstring(page_id)?;
        let path_c = to_cstring(path)?;
        let mut raw = unsafe { std::mem::zeroed::<sys::fovea_kv_page_meta_t>() };
        self.check(unsafe {
            sys::fovea_kv_pool_load_ckvp(self.handle, pid_c.as_ptr(), path_c.as_ptr(), &mut raw)
        })?;
        Ok(page_meta_from_raw(&raw))
    }

    pub fn pool_evict(&mut self, page_id: &str) -> Result<(), FoveaKvError> {
        let pid_c = to_cstring(page_id)?;
        self.check(unsafe { sys::fovea_kv_pool_evict(self.handle, pid_c.as_ptr()) })
    }

    pub fn pool_clear(&mut self) -> Result<(), FoveaKvError> {
        self.check(unsafe { sys::fovea_kv_pool_clear(self.handle) })
    }

    pub fn pool_stats(&self) -> Result<PoolStats, FoveaKvError> {
        let mut st = PoolStats::default();
        self.check(unsafe { sys::fovea_kv_pool_stats(self.handle, &mut st) })?;
        Ok(st)
    }

    pub fn stream_begin(&mut self, prompt: &str) -> Result<u32, FoveaKvError> {
        let c = to_cstring(prompt)?;
        let mut kva = 0u32;
        self.check(unsafe { sys::fovea_kv_stream_begin(self.handle, c.as_ptr(), &mut kva) })?;
        Ok(kva)
    }

    pub fn stream_append(&mut self, text: &str) -> Result<(u32, u32), FoveaKvError> {
        let c = to_cstring(text)?;
        let mut nt = 0u32;
        let mut kva = 0u32;
        self.check(unsafe { sys::fovea_kv_stream_append(self.handle, c.as_ptr(), &mut nt, &mut kva) })?;
        Ok((nt, kva))
    }

    pub fn stream_generate(&mut self, cfg: &GenConfig) -> Result<GenResult, FoveaKvError> {
        let stop_cs: Vec<CString> = cfg
            .stop_seqs
            .iter()
            .map(|s| to_cstring(s))
            .collect::<Result<_, _>>()?;
        let stop_ptrs: Vec<*const c_char> = stop_cs.iter().map(|s| s.as_ptr()).collect();
        let force_c = match &cfg.force_text {
            Some(s) if !s.is_empty() => Some(to_cstring(s)?),
            _ => None,
        };

        let mut raw_cfg = unsafe {
            let mut g = std::mem::zeroed::<sys::fovea_kv_gen_cfg_t>();
            sys::fovea_kv_gen_cfg_default(&mut g);
            g
        };
        raw_cfg.max_tokens = cfg.max_tokens;
        raw_cfg.temperature = cfg.temperature;
        raw_cfg.top_p = cfg.top_p;
        raw_cfg.seed = cfg.seed;
        raw_cfg.stop_seqs = if stop_ptrs.is_empty() { ptr::null() } else { stop_ptrs.as_ptr() };
        raw_cfg.n_stop_seqs = stop_ptrs.len();
        raw_cfg.capture_gaze = cfg.capture_gaze;
        raw_cfg.capture_wsig = cfg.capture_wsig;
        raw_cfg.capture_eplh = cfg.capture_eplh;
        raw_cfg.force_text = force_c.as_ref().map_or(ptr::null(), |s| s.as_ptr());

        let mut raw_res = unsafe { std::mem::zeroed::<sys::fovea_kv_gen_result_t>() };
        let rc = unsafe { sys::fovea_kv_stream_generate(self.handle, &raw_cfg, &mut raw_res) };
        if rc != 0 {
            return Err(self.check(rc).unwrap_err());
        }

        let res = unsafe {
            let text = if raw_res.text.is_null() {
                String::new()
            } else {
                CStr::from_ptr(raw_res.text).to_string_lossy().into_owned()
            };
            let token_ids = if raw_res.token_ids.is_null() || raw_res.n_tokens == 0 {
                Vec::new()
            } else {
                std::slice::from_raw_parts(raw_res.token_ids, raw_res.n_tokens).to_vec()
            };
            let matched_stop = if raw_res.matched_stop.is_null() {
                None
            } else {
                Some(CStr::from_ptr(raw_res.matched_stop).to_string_lossy().into_owned())
            };
            let stop_reason = match raw_res.stop_reason {
                1 => StopReason::Eog,
                2 => StopReason::StopSeq,
                3 => StopReason::RingLimit,
                _ => StopReason::MaxTokens,
            };
            let convert_gaze = |ptr_g: *mut sys::fovea_kv_gaze_entry_t, n: usize| -> Vec<GazeEntry> {
                if ptr_g.is_null() || n == 0 {
                    return Vec::new();
                }
                std::slice::from_raw_parts(ptr_g, n)
                    .iter()
                    .map(|e| GazeEntry {
                        label: if e.label.is_null() {
                            String::new()
                        } else {
                            CStr::from_ptr(e.label).to_string_lossy().into_owned()
                        },
                        raw_mass: e.raw_mass,
                        norm_mass: e.norm_mass,
                        n_tokens: e.n_tokens,
                    })
                    .collect()
            };
            let hud_gaze = convert_gaze(raw_res.hud_gaze, raw_res.n_hud_gaze);
            let page_gaze = convert_gaze(raw_res.page_gaze, raw_res.n_page_gaze);
            let query_wsig = if raw_res.query_wsig.is_null() || raw_res.query_wsig_dim == 0 {
                Vec::new()
            } else {
                std::slice::from_raw_parts(raw_res.query_wsig, raw_res.query_wsig_dim).to_vec()
            };
            let out = GenResult {
                text,
                token_ids,
                stop_reason,
                matched_stop,
                kv_active: raw_res.kv_active,
                logical_pos: raw_res.logical_pos,
                hud_gaze,
                page_gaze,
                gaze_mass_sum: raw_res.gaze_mass_sum,
                gaze_max_head_err: raw_res.gaze_max_head_err,
                gaze_pad_mass: raw_res.gaze_pad_mass,
                query_wsig,
                eplh: raw_res.eplh,
                elapsed_ms: raw_res.elapsed_ms,
            };
            sys::fovea_kv_gen_result_free(&mut raw_res);
            out
        };
        Ok(res)
    }

    pub fn stream_evict_ring(&mut self, drop_n_tokens: u32) -> Result<(u32, u32), FoveaKvError> {
        let mut dropped = 0u32;
        let mut kva = 0u32;
        self.check(unsafe {
            sys::fovea_kv_stream_evict_ring(self.handle, drop_n_tokens, &mut dropped, &mut kva)
        })?;
        Ok((dropped, kva))
    }

    pub fn stream_reset(&mut self) -> Result<(), FoveaKvError> {
        self.check(unsafe { sys::fovea_kv_stream_reset(self.handle) })
    }

    pub fn lora_register(&mut self, slot_id: i32, gguf_path: &str, min_layer: u32) -> Result<(), FoveaKvError> {
        let p = to_cstring(gguf_path)?;
        self.check(unsafe { sys::fovea_kv_lora_register(self.handle, slot_id, p.as_ptr(), min_layer) })
    }

    pub fn lora_set_active(&mut self, slot_id: i32, scale: f32) -> Result<(), FoveaKvError> {
        self.check(unsafe { sys::fovea_kv_lora_set_active(self.handle, slot_id, scale) })
    }

    pub fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<i32>, FoveaKvError> {
        let c = to_cstring(text)?;
        let mut n = 0usize;
        self.check(unsafe {
            sys::fovea_kv_tokenize(self.handle, c.as_ptr(), add_special, ptr::null_mut(), 0, &mut n)
        })?;
        let mut ids = vec![0i32; n];
        self.check(unsafe {
            sys::fovea_kv_tokenize(self.handle, c.as_ptr(), add_special, ids.as_mut_ptr(), ids.len(), &mut n)
        })?;
        Ok(ids)
    }

    pub fn detokenize(&self, ids: &[i32]) -> Result<String, FoveaKvError> {
        let mut len = 0usize;
        let p = if ids.is_empty() { ptr::null() } else { ids.as_ptr() };
        self.check(unsafe {
            sys::fovea_kv_detokenize(self.handle, p, ids.len(), ptr::null_mut(), 0, &mut len)
        })?;
        let mut buf = vec![0u8; len + 1];
        self.check(unsafe {
            sys::fovea_kv_detokenize(self.handle, p, ids.len(), buf.as_mut_ptr() as *mut c_char, buf.len(), &mut len)
        })?;
        buf.truncate(len);
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }

    pub fn get_logits(&self) -> Result<Vec<f32>, FoveaKvError> {
        let mut n = 0usize;
        self.check(unsafe { sys::fovea_kv_get_logits(self.handle, ptr::null_mut(), 0, &mut n) })?;
        let mut logits = vec![0.0f32; n];
        self.check(unsafe {
            sys::fovea_kv_get_logits(self.handle, logits.as_mut_ptr(), logits.len(), &mut n)
        })?;
        logits.truncate(n);
        Ok(logits)
    }
}

impl Drop for FoveaKv {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            if self.compass.is_some() {
                unsafe {
                    let _ = sys::fovea_kv_detach_compass(self.handle);
                }
            }
            unsafe { sys::fovea_kv_close(self.handle) };
            self.handle = ptr::null_mut();
        }
        // Drop owned compass strictly after detach/close.
        let _ = self.compass.take();
    }
}

pub type CompassHit = sys::fovea_kv_compass_hit_t;
pub type LoopGaze = sys::fovea_kv_loop_gaze_t;

const _: () = assert!(std::mem::size_of::<CompassHit>() == 120);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum ClockMode {
    Native = 0,
    Clamped = 1,
    EarlyLand = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClockPolicy {
    pub mode: ClockMode,
    pub total_loops: u32,
    pub cond_k: u32,
    pub land_at_loop: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PackCalibration {
    pub pack_id: String,
    pub model_sha256: String,
    pub tau_gaze: f64,
    pub tau_delta_3_2: f64,
    pub tau_wpk_mounted: f64,
    pub tau_void: f64,
    pub ema_alpha: f64,
    pub hub_lambda: f64,
}

impl PackCalibration {
    pub fn load_toml(path: &str) -> Result<Self, FoveaKvError> {
        let path_c = to_cstring(path)?;
        let mut raw = unsafe { std::mem::zeroed::<sys::fovea_kv_pack_cal_t>() };
        let rc = unsafe { sys::fovea_kv_load_pack_cal_toml(path_c.as_ptr(), &mut raw) };
        if rc != 0 {
            return Err(FoveaKvError {
                status: Status::from(rc),
                message: "Cannot load pack calibration TOML".to_owned(),
            });
        }
        let pack_id = unsafe { CStr::from_ptr(raw.pack_id.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let model_sha256 = unsafe { CStr::from_ptr(raw.model_sha256.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        Ok(Self {
            pack_id,
            model_sha256,
            tau_gaze: raw.tau_gaze,
            tau_delta_3_2: raw.tau_delta_3_2,
            tau_wpk_mounted: raw.tau_wpk_mounted,
            tau_void: raw.tau_void,
            ema_alpha: raw.ema_alpha,
            hub_lambda: raw.hub_lambda,
        })
    }

    pub fn save_toml(&self, path: &str) -> Result<(), FoveaKvError> {
        let path_c = to_cstring(path)?;
        let pid_c = to_cstring(&self.pack_id)?;
        let sha_c = to_cstring(&self.model_sha256)?;
        let pid_b = pid_c.as_bytes();
        let sha_b = sha_c.as_bytes();
        if pid_b.len() >= FOVEA_KV_PACK_ID_MAX || sha_b.len() >= FOVEA_KV_SHA256_HEX_LEN {
            return Err(FoveaKvError {
                status: Status::InvalidArg,
                message: "pack_id or model_sha256 exceeds fixed buffer".to_owned(),
            });
        }
        let mut raw = unsafe { std::mem::zeroed::<sys::fovea_kv_pack_cal_t>() };
        for (dst, &b) in raw.pack_id.iter_mut().zip(pid_b.iter()) {
            *dst = b as c_char;
        }
        for (dst, &b) in raw.model_sha256.iter_mut().zip(sha_b.iter()) {
            *dst = b as c_char;
        }
        raw.tau_gaze = self.tau_gaze;
        raw.tau_delta_3_2 = self.tau_delta_3_2;
        raw.tau_wpk_mounted = self.tau_wpk_mounted;
        raw.tau_void = self.tau_void;
        raw.ema_alpha = self.ema_alpha;
        raw.hub_lambda = self.hub_lambda;
        let rc = unsafe { sys::fovea_kv_save_pack_cal_toml(path_c.as_ptr(), &raw) };
        if rc != 0 {
            return Err(FoveaKvError {
                status: Status::from(rc),
                message: "Cannot save pack calibration TOML".to_owned(),
            });
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct FoveaCompass {
    handle: *mut sys::fovea_kv_compass_handle,
    hidden_dim: usize,
    proj_dim: usize,
    max_landmarks: usize,
}

impl FoveaCompass {
    pub fn abi_version() -> u32 {
        unsafe { sys::fovea_kv_compass_abi_version() }
    }

    pub fn cuda_compiled() -> bool {
        unsafe { sys::fovea_kv_compass_cuda_compiled() != 0 }
    }

    fn last_err() -> String {
        unsafe {
            let p = sys::fovea_kv_compass_last_error();
            if p.is_null() {
                "unknown compass error".to_owned()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        }
    }

    fn check(rc: i32) -> Result<(), BackendError> {
        if rc == 0 {
            Ok(())
        } else {
            Err(BackendError {
                code: rc,
                message: Self::last_err(),
            })
        }
    }

    fn checked_i32(val: usize, name: &str) -> Result<i32, BackendError> {
        i32::try_from(val).map_err(|_| BackendError {
            code: -1,
            message: format!("{name} exceeds i32::MAX"),
        })
    }

    pub fn new(
        hidden_dim: usize,
        proj_dim: usize,
        max_landmarks: usize,
        top_k: usize,
    ) -> Result<Self, BackendError> {
        let h_i32 = Self::checked_i32(hidden_dim, "hidden_dim")?;
        let p_i32 = Self::checked_i32(proj_dim, "proj_dim")?;
        let m_i32 = Self::checked_i32(max_landmarks, "max_landmarks")?;
        let k_i32 = Self::checked_i32(top_k, "top_k")?;
        if !(2..=8192).contains(&h_i32)
            || (h_i32 & 1) != 0
            || !(2..=512).contains(&p_i32)
            || (p_i32 & 1) != 0
            || !(1..=65536).contains(&m_i32)
            || k_i32 != 8
        {
            return Err(BackendError {
                code: -1,
                message: "invalid compass dimensions (hidden_dim even 2..=8192, proj_dim even 2..=512, max_landmarks 1..=65536, top_k == 8)".to_owned(),
            });
        }
        let h = unsafe { sys::fovea_kv_compass_create(h_i32, p_i32, m_i32, k_i32) };
        if h.is_null() {
            return Err(BackendError {
                code: -1,
                message: Self::last_err(),
            });
        }
        Ok(Self {
            handle: h,
            hidden_dim: h_i32 as usize,
            proj_dim: p_i32 as usize,
            max_landmarks: m_i32 as usize,
        })
    }

    pub fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    pub fn proj_dim(&self) -> usize {
        self.proj_dim
    }

    pub fn max_landmarks(&self) -> usize {
        self.max_landmarks
    }

    pub fn top_k(&self) -> usize {
        8
    }

    pub fn load_wpk_f16(
        &mut self,
        wpk_f16: &[u16],
        bias_f32: Option<&[f32]>,
    ) -> Result<(), BackendError> {
        let expected = self.proj_dim.checked_mul(self.hidden_dim).ok_or_else(|| BackendError {
            code: -1,
            message: "wpk_f16 dimension overflow".to_owned(),
        })?;
        if wpk_f16.len() != expected {
            return Err(BackendError {
                code: -1,
                message: "wpk_f16 length mismatch".to_owned(),
            });
        }
        let bias_ptr = match bias_f32 {
            Some(b) => {
                if b.len() != self.proj_dim {
                    return Err(BackendError {
                        code: -1,
                        message: "bias_f32 length mismatch".to_owned(),
                    });
                }
                b.as_ptr()
            }
            None => ptr::null(),
        };
        Self::check(unsafe {
            sys::fovea_kv_compass_load_wpk_f16(self.handle, wpk_f16.as_ptr(), bias_ptr)
        })
    }

    pub fn upload_landmarks_f16(
        &mut self,
        l_unit_f16: &[u16],
        ids: &[u32],
        kinds: &[u8],
    ) -> Result<(), BackendError> {
        let count = ids.len();
        let count_i32 = Self::checked_i32(count, "landmark count")?;
        let expected = count.checked_mul(self.proj_dim).ok_or_else(|| BackendError {
            code: -1,
            message: "landmark buffer length overflow".to_owned(),
        })?;
        if count > self.max_landmarks || kinds.len() != count || l_unit_f16.len() != expected {
            return Err(BackendError {
                code: -1,
                message: "landmark upload slice length mismatch".to_owned(),
            });
        }
        let l_ptr = if count == 0 { ptr::null() } else { l_unit_f16.as_ptr() };
        let id_ptr = if count == 0 { ptr::null() } else { ids.as_ptr() };
        let k_ptr = if count == 0 { ptr::null() } else { kinds.as_ptr() };
        Self::check(unsafe {
            sys::fovea_kv_compass_upload_landmarks_f16(
                self.handle,
                count_i32,
                l_ptr,
                id_ptr,
                k_ptr,
            )
        })
    }

    pub fn update_slot_f16(
        &mut self,
        slot: usize,
        id: u32,
        kind: u8,
        vec_unit_f16: &[u16],
    ) -> Result<(), BackendError> {
        let slot_i32 = Self::checked_i32(slot, "slot")?;
        if vec_unit_f16.len() != self.proj_dim {
            return Err(BackendError {
                code: -1,
                message: "slot vector length mismatch".to_owned(),
            });
        }
        Self::check(unsafe {
            sys::fovea_kv_compass_update_slot_f16(
                self.handle,
                slot_i32,
                id,
                kind,
                vec_unit_f16.as_ptr(),
            )
        })
    }

    pub fn set_ema(&mut self, alpha: f32) -> Result<(), BackendError> {
        Self::check(unsafe { sys::fovea_kv_compass_set_ema(self.handle, alpha) })
    }

    pub fn reset_ema(&mut self) -> Result<(), BackendError> {
        Self::check(unsafe { sys::fovea_kv_compass_reset_ema(self.handle, ptr::null_mut()) })
    }

    pub fn upload_hub_bias_f32(
        &mut self,
        hub_bias: &[f32],
        lambda_hub: f32,
    ) -> Result<(), BackendError> {
        let count_i32 = Self::checked_i32(hub_bias.len(), "hub_bias count")?;
        let ptr = if hub_bias.is_empty() { ptr::null() } else { hub_bias.as_ptr() };
        Self::check(unsafe {
            sys::fovea_kv_compass_upload_hub_bias_f32(
                self.handle,
                count_i32,
                ptr,
                lambda_hub,
            )
        })
    }

    pub fn set_hub_lambda(&mut self, lambda_hub: f32) -> Result<(), BackendError> {
        Self::check(unsafe { sys::fovea_kv_compass_set_hub_lambda(self.handle, lambda_hub) })
    }

    pub fn eval_host(
        &mut self,
        hidden_f32: &[f32],
        n_rows: usize,
        pool_mode: i32,
    ) -> Result<CompassHit, BackendError> {
        let n_rows_i32 = Self::checked_i32(n_rows, "n_rows")?;
        let expected = n_rows.checked_mul(self.hidden_dim).ok_or_else(|| BackendError {
            code: -1,
            message: "hidden_f32 length overflow".to_owned(),
        })?;
        if n_rows == 0 || hidden_f32.len() < expected {
            return Err(BackendError {
                code: -1,
                message: "hidden_f32 shorter than n_rows * hidden_dim".to_owned(),
            });
        }
        let mut hit = unsafe { std::mem::zeroed::<CompassHit>() };
        Self::check(unsafe {
            sys::fovea_kv_compass_eval_host(
                self.handle,
                hidden_f32.as_ptr(),
                n_rows_i32,
                pool_mode,
                &mut hit,
            )
        })?;
        Ok(hit)
    }

    pub fn copy_last_z(&self) -> Result<Vec<f32>, BackendError> {
        let mut out = vec![0.0f32; self.proj_dim];
        Self::check(unsafe { sys::fovea_kv_compass_copy_last_z_f32(self.handle, out.as_mut_ptr()) })?;
        Ok(out)
    }
}

impl Drop for FoveaCompass {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { sys::fovea_kv_compass_destroy(self.handle) };
            self.handle = ptr::null_mut();
        }
    }
}

/// Non-replaceable mutable view over a `FoveaCompass` owned by a `FoveaKv` handle.
///
/// The inner reference is private so safe Rust cannot swap or move the underlying
/// `FoveaCompass` out from under the native handle registration.
#[derive(Debug)]
pub struct AttachedCompassMut<'a>(&'a mut FoveaCompass);

impl AttachedCompassMut<'_> {
    pub fn hidden_dim(&self) -> usize {
        self.0.hidden_dim()
    }

    pub fn proj_dim(&self) -> usize {
        self.0.proj_dim()
    }

    pub fn max_landmarks(&self) -> usize {
        self.0.max_landmarks()
    }

    pub fn top_k(&self) -> usize {
        self.0.top_k()
    }

    pub fn load_wpk_f16(
        &mut self,
        wpk_f16: &[u16],
        bias_f32: Option<&[f32]>,
    ) -> Result<(), BackendError> {
        self.0.load_wpk_f16(wpk_f16, bias_f32)
    }

    pub fn upload_landmarks_f16(
        &mut self,
        l_unit_f16: &[u16],
        ids: &[u32],
        kinds: &[u8],
    ) -> Result<(), BackendError> {
        self.0.upload_landmarks_f16(l_unit_f16, ids, kinds)
    }

    pub fn update_slot_f16(
        &mut self,
        slot: usize,
        id: u32,
        kind: u8,
        vec_unit_f16: &[u16],
    ) -> Result<(), BackendError> {
        self.0.update_slot_f16(slot, id, kind, vec_unit_f16)
    }

    pub fn set_ema(&mut self, alpha: f32) -> Result<(), BackendError> {
        self.0.set_ema(alpha)
    }

    pub fn reset_ema(&mut self) -> Result<(), BackendError> {
        self.0.reset_ema()
    }

    pub fn upload_hub_bias_f32(
        &mut self,
        hub_bias: &[f32],
        lambda_hub: f32,
    ) -> Result<(), BackendError> {
        self.0.upload_hub_bias_f32(hub_bias, lambda_hub)
    }

    pub fn set_hub_lambda(&mut self, lambda_hub: f32) -> Result<(), BackendError> {
        self.0.set_hub_lambda(lambda_hub)
    }

    pub fn eval_host(
        &mut self,
        hidden_f32: &[f32],
        n_rows: usize,
        pool_mode: i32,
    ) -> Result<CompassHit, BackendError> {
        self.0.eval_host(hidden_f32, n_rows, pool_mode)
    }

    pub fn copy_last_z(&self) -> Result<Vec<f32>, BackendError> {
        self.0.copy_last_z()
    }
}

impl FoveaKv {
    pub fn set_clock_policy(&mut self, policy: &ClockPolicy) -> Result<(), BackendError> {
        let raw = sys::fovea_kv_clock_policy_t {
            mode: policy.mode as c_int,
            total_loops: policy.total_loops,
            cond_k: policy.cond_k,
            land_at_loop: policy.land_at_loop,
        };
        self.check_backend(unsafe { sys::fovea_kv_set_clock_policy(self.handle, &raw) })
    }

    pub fn read_loop_gaze(&self, loop_idx: i32) -> Result<LoopGaze, BackendError> {
        let mut out = LoopGaze::default();
        self.check_backend(unsafe { sys::fovea_kv_read_loop_gaze(self.handle, loop_idx, &mut out) })?;
        Ok(out)
    }

    /// Transfer ownership of `compass` into this `FoveaKv` handle to observe `l_out-<tap_layer>`.
    /// Returns any previously attached compass only after native commit succeeds.
    /// On error, returns `(err, compass)` while leaving any previously attached compass intact.
    pub fn attach_compass(
        &mut self,
        compass: FoveaCompass,
        tap_layer: i32,
        pool_mode: i32,
        sync_mode: i32,
    ) -> Result<Option<FoveaCompass>, (BackendError, FoveaCompass)> {
        let rc = unsafe {
            sys::fovea_kv_attach_compass(
                self.handle,
                compass.handle,
                tap_layer,
                pool_mode,
                sync_mode,
            )
        };
        if rc != 0 {
            let err = self.check_backend(rc).unwrap_err();
            return Err((err, compass));
        }
        Ok(self.compass.replace(compass))
    }

    /// Detach and return the currently owned `FoveaCompass`, if any.
    /// On error, ownership remains inside `self`.
    pub fn detach_compass(&mut self) -> Result<Option<FoveaCompass>, BackendError> {
        self.check_backend(unsafe { sys::fovea_kv_detach_compass(self.handle) })?;
        Ok(self.compass.take())
    }

    pub fn compass(&self) -> Option<&FoveaCompass> {
        self.compass.as_ref()
    }

    pub fn compass_mut(&mut self) -> Option<AttachedCompassMut<'_>> {
        self.compass.as_mut().map(AttachedCompassMut)
    }

    pub fn last_compass_hit(&mut self) -> Result<CompassHit, BackendError> {
        let mut hit = unsafe { std::mem::zeroed::<CompassHit>() };
        self.check_backend(unsafe { sys::fovea_kv_last_compass_hit(self.handle, &mut hit) })?;
        Ok(hit)
    }
}
