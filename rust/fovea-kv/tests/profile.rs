// SPDX-License-Identifier: MIT
use fovea_kv::{Config, Status};

#[test]
fn profile_loader() -> Result<(), Box<dyn std::error::Error>> {
    let profile = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/synthetic.fovea.json");
    let mut cfg = Config::new(profile);
    let error = cfg.load_profile(profile, true).unwrap_err();
    assert_eq!(error.status, Status::Corrupt);
    assert_eq!((cfg.gaze_layer, cfg.wsig_layer), (-1, -1));
    assert_eq!(cfg.load_profile(profile, false)?, 256);
    assert_eq!((cfg.gaze_layer, cfg.wsig_layer), (1, 2));
    assert!(cfg.load_profile("bad\0path", false).is_err());
    Ok(())
}
