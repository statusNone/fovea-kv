// SPDX-License-Identifier: MIT
use std::env;
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR")?);
    let root_dir = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .ok_or("missing fovea-kv root directory")?
        .to_path_buf();
    let lib_dir = match env::var("FOVEA_KV_LIB_DIR") {
        Ok(dir) if !dir.trim().is_empty() => PathBuf::from(dir),
        _ => root_dir.join("build"),
    };
    let header_path = root_dir.join("include").join("fovea_kv.h");
    let compass_header_path = root_dir.join("include").join("fovea_kv_compass.h");
    let backend_header_path = root_dir.join("include").join("fovea_kv_backend.h");
    let lib_path = lib_dir.join("libfovea_kv.so");

    println!("cargo:rerun-if-env-changed=FOVEA_KV_LIB_DIR");
    println!("cargo:rerun-if-changed={}", header_path.display());
    println!("cargo:rerun-if-changed={}", compass_header_path.display());
    println!("cargo:rerun-if-changed={}", backend_header_path.display());
    println!("cargo:rerun-if-changed={}", lib_path.display());
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=fovea_kv");
    Ok(())
}
