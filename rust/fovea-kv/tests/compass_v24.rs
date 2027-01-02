// SPDX-License-Identifier: MIT
use fovea_kv::{
    sys, ClockMode, ClockPolicy, CompassHit, Config, FoveaCompass, FoveaKv, PackCalibration,
    FOVEA_KV_BACKEND_ABI_V1, FOVEA_KV_CAP_CLAMPED_CLOCK, FOVEA_KV_CAP_EARLY_LANDING,
    FOVEA_KV_CAP_PAGE_TABLE, FOVEA_KV_COMPASS_ABI_VERSION, FOVEA_KV_COMPASS_POOL_LAST_ROW,
    FOVEA_KV_LM_ACTION, FOVEA_KV_LM_TOPIC,
};

fn f32_to_f16(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = (x >> 16) & 0x8000;
    let exp = ((x >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = x & 0x007FFFFF;
    if exp <= 0 {
        return sign as u16;
    }
    if exp >= 31 {
        return (sign | 0x7C00) as u16;
    }
    (sign | ((exp as u32) << 10) | (mant >> 13)) as u16
}

#[test]
fn compass_ema_and_csls_topic_only() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(std::mem::size_of::<CompassHit>(), 120);
    assert_eq!(FoveaCompass::abi_version(), FOVEA_KV_COMPASS_ABI_VERSION);

    let mut c = FoveaCompass::new(4, 2, 8, 8)?;
    let wpk = vec![
        f32_to_f16(1.0), 0, 0, 0,
        0, f32_to_f16(1.0), 0, 0,
    ];
    c.load_wpk_f16(&wpk, None)?;
    let lms = vec![
        f32_to_f16(1.0), 0,
        f32_to_f16(1.0), 0,
        f32_to_f16(0.6), f32_to_f16(0.8),
    ];
    c.upload_landmarks_f16(&lms, &[1, 2, 3], &[FOVEA_KV_LM_ACTION, FOVEA_KV_LM_TOPIC, FOVEA_KV_LM_TOPIC])?;
    c.upload_hub_bias_f32(&[0.5, 0.5, 0.0], 1.0)?;

    let hit = c.eval_host(&[1.0, 0.0, 0.0, 0.0], 1, FOVEA_KV_COMPASS_POOL_LAST_ROW)?;
    assert_eq!(hit.action_id, 1);
    assert!((hit.action_score - 1.0).abs() < 1e-4);
    assert_eq!(hit.topic_id, 3);
    assert!((hit.topic_score - 0.6).abs() < 1e-3);

    // Demote slot 1 -> ACTION then back -> TOPIC clears stale hub_bias.
    c.update_slot_f16(1, 2, FOVEA_KV_LM_ACTION, &lms[2..4])?;
    c.update_slot_f16(1, 2, FOVEA_KV_LM_TOPIC, &lms[2..4])?;
    let hit2 = c.eval_host(&[1.0, 0.0, 0.0, 0.0], 1, FOVEA_KV_COMPASS_POOL_LAST_ROW)?;
    assert_eq!(hit2.topic_id, 2);
    assert!((hit2.topic_score - 1.0).abs() < 1e-4);

    c.set_ema(0.5)?;
    c.reset_ema()?;
    let h_a = c.eval_host(&[1.0, 0.0, 0.0, 0.0], 1, FOVEA_KV_COMPASS_POOL_LAST_ROW)?;
    assert_eq!(h_a.seq, hit2.seq + 1);
    assert!(c.set_ema(f32::NAN).is_err());
    Ok(())
}

#[test]
fn pack_cal_toml_roundtrip() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::temp_dir().join(format!("fovea_rust_cal_{}.toml", std::process::id()));
    let path_s = path.to_string_lossy().into_owned();
    let cal = PackCalibration {
        pack_id: "books30".to_owned(),
        model_sha256: "cc74c2d2a3c6f25dae06f539f5e951b2f84ec498e99e106b187d9227145b369a".to_owned(),
        tau_gaze: 0.1958,
        tau_delta_3_2: 0.61,
        tau_wpk_mounted: 0.457859,
        tau_void: 0.478762,
        ema_alpha: 0.15,
        hub_lambda: 1.0,
    };
    cal.save_toml(&path_s)?;
    let loaded = PackCalibration::load_toml(&path_s)?;
    let _ = std::fs::remove_file(&path);
    assert_eq!(cal, loaded);
    let mut bad_nul = cal.clone();
    bad_nul.pack_id = "bad\0id".to_owned();
    assert!(bad_nul.save_toml(&path_s).is_err());
    let mut bad_sha_nul = cal;
    bad_sha_nul.model_sha256 = "cc74\x0000".to_owned();
    assert!(bad_sha_nul.save_toml(&path_s).is_err());
    assert!(FoveaCompass::new(8194, 4, 8, 8).is_err());
    assert!(FoveaCompass::new((i32::MAX as usize) + 2, 4, 8, 8).is_err());
    Ok(())
}

#[test]
fn backend_v24_clock_policy_and_loop_gaze() -> Result<(), Box<dyn std::error::Error>> {
    unsafe extern "C" fn describe(
        _: *mut std::ffi::c_void,
        m: *mut sys::fovea_kv_model_info_t,
        a: *mut sys::fovea_kv_arch_info_t,
    ) -> i32 {
        (*m).n_layer = 4;
        (*a).n_layer = 4;
        (*m).n_embd = 8;
        (*m).vocab_size = 16;
        0
    }
    unsafe extern "C" fn noop_tok(
        _: *mut std::ffi::c_void,
        _: *const std::os::raw::c_char,
        _: bool,
        _: *mut i32,
        _: usize,
        n: *mut usize,
    ) -> i32 {
        *n = 0;
        0
    }
    unsafe extern "C" fn noop_detok(
        _: *mut std::ffi::c_void,
        _: *const i32,
        _: usize,
        _: *mut std::os::raw::c_char,
        _: usize,
        n: *mut usize,
    ) -> i32 {
        *n = 0;
        0
    }
    unsafe extern "C" fn noop_enc(
        ctx: *mut std::ffi::c_void,
        _: *const i32,
        _: usize,
        _: usize,
        p: *mut *mut std::ffi::c_void,
    ) -> i32 {
        *p = ctx;
        0
    }
    unsafe extern "C" fn noop_rel(_: *mut std::ffi::c_void, _: *mut std::ffi::c_void) {}
    unsafe extern "C" fn noop_bytes(_: *mut std::ffi::c_void, _: *const std::ffi::c_void) -> usize { 0 }
    unsafe extern "C" fn noop_mount(_: *mut std::ffi::c_void, _: *mut std::ffi::c_void, _: i32, _: f32) -> i32 { 0 }
    unsafe extern "C" fn noop_unmount(_: *mut std::ffi::c_void, _: *mut std::ffi::c_void) -> i32 { 0 }
    unsafe extern "C" fn noop_clear(_: *mut std::ffi::c_void) -> i32 { 0 }
    unsafe extern "C" fn noop_reset(_: *mut std::ffi::c_void) -> i32 { 0 }
    unsafe extern "C" fn noop_fwd(
        _: *mut std::ffi::c_void, _: *const i32, _: usize, _: u32,
        _: *mut f32, _: usize, _: i32, _: *mut f32, _: usize,
    ) -> i32 { 0 }
    unsafe extern "C" fn noop_sample(_: *mut std::ffi::c_void, _: *const f32, _: usize, tok: *mut i32) -> i32 {
        *tok = -1;
        0
    }
    unsafe extern "C" fn set_clock(ctx: *mut std::ffi::c_void, pol: *const sys::fovea_kv_clock_policy_t) -> i32 {
        *(ctx as *mut u32) = (*pol).total_loops;
        0
    }
    unsafe extern "C" fn read_gaze(_: *mut std::ffi::c_void, idx: i32, out: *mut sys::fovea_kv_loop_gaze_t) -> i32 {
        (*out).loop_idx = idx;
        (*out).band1_mass = 0.25;
        (*out).delta_3_1_lag2 = 0.2;
        (*out).delta_3_2 = 0.6;
        (*out).p1_top_prob = 0.4;
        (*out).valid = 1;
        0
    }

    let mut last_loops: u32 = 0;
    let table = sys::fovea_kv_backend_v1_t {
        struct_size: std::mem::size_of::<sys::fovea_kv_backend_v1_t>(),
        abi_version: FOVEA_KV_BACKEND_ABI_V1,
        capabilities: FOVEA_KV_CAP_PAGE_TABLE | FOVEA_KV_CAP_CLAMPED_CLOCK | FOVEA_KV_CAP_EARLY_LANDING,
        name: c"rust-v24".as_ptr(),
        destroy: None,
        last_error: None,
        describe: Some(describe),
        tokenize: Some(noop_tok),
        detokenize: Some(noop_detok),
        encode: Some(noop_enc),
        release_page: Some(noop_rel),
        page_bytes: Some(noop_bytes),
        mount: Some(noop_mount),
        unmount: Some(noop_unmount),
        clear: Some(noop_clear),
        reset: Some(noop_reset),
        forward: Some(noop_fwd),
        sample: Some(noop_sample),
        gaze: None,
        wsig: None,
        save_ckvp: None,
        load_ckvp: None,
        set_clock_policy: Some(set_clock),
        read_loop_gaze: Some(read_gaze),
    };
    let cfg = Config::new("");
    let mut kv = unsafe { FoveaKv::with_backend(&cfg, &table, (&mut last_loops as *mut u32).cast()) }?;
    assert!(kv.compass_mut().is_none());
    kv.set_clock_policy(&ClockPolicy {
        mode: ClockMode::Clamped,
        total_loops: 8,
        cond_k: 4,
        land_at_loop: 0,
    })?;
    assert_eq!(last_loops, 8);
    let lg = kv.read_loop_gaze(3)?;
    assert_eq!(lg.loop_idx, 3);
    assert_eq!(lg.valid, 1);
    assert!((lg.delta_3_2 - 0.6).abs() < 1e-6);

    // Safe ownership check: failed attach returns the compass cleanly without losing ownership.
    let c = FoveaCompass::new(8, 2, 4, 8)?;
    let (err, returned_c) = kv
        .attach_compass(c, 0, FOVEA_KV_COMPASS_POOL_LAST_ROW, 1)
        .unwrap_err();
    assert_eq!(err.code, fovea_kv::FOVEA_KV_ERR_UNSUPPORTED);
    drop(returned_c);

    // Ensure AttachedCompassMut exposes safe mutations & dimension getters without &mut FoveaCompass.
    fn _exercise_view(view: &mut fovea_kv::AttachedCompassMut<'_>) -> Result<(), fovea_kv::BackendError> {
        let _ = (view.hidden_dim(), view.proj_dim(), view.max_landmarks(), view.top_k());
        view.set_ema(0.5)?;
        view.reset_ema()?;
        view.set_hub_lambda(0.25)?;
        Ok(())
    }
    if let Ok(model_path) = std::env::var("FOVEA_KV_TEST_MODEL") {
        if !model_path.is_empty() {
            let mut mcfg = Config::new(&model_path);
            mcfg.n_ctx = 512;
            mcfg.band1_pool_cap = 64;
            mcfg.ngl = 0;
            mcfg.threads = 4;
            mcfg.enable_taps = false;
            let mut live = FoveaKv::open(&mcfg)?;
            let dim = live.model_info()?.n_embd as usize;
            let lc = FoveaCompass::new(dim, 8, 8, 8)?;
            assert!(live.attach_compass(lc, 1, FOVEA_KV_COMPASS_POOL_LAST_ROW, 1).unwrap().is_none());
            {
                let mut view = live.compass_mut().expect("attached compass view");
                assert_eq!(view.hidden_dim(), dim);
                assert_eq!(view.proj_dim(), 8);
                assert_eq!(view.max_landmarks(), 8);
                assert_eq!(view.top_k(), 8);
                _exercise_view(&mut view)?;
            }
            let detached = live.detach_compass()?.expect("detached compass");
            assert_eq!(detached.hidden_dim(), dim);
        }
    } else {
        let _ = _exercise_view;
    }
    Ok(())
}
