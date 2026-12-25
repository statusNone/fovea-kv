#!/bin/sh
# SPDX-License-Identifier: MIT
# Usage: hybrid_copy_test.sh BUILD_DIR HYBRID_GGUF
set -eu
build=$(realpath "$1")
model=$(realpath "$2")
shift 2
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"${CXX:-c++}" "$@" -std=c++17 -shared -fPIC "$(dirname "$0")/hybrid_copy_guard.cpp" -ldl -o "$tmp/guard.so"
export LD_LIBRARY_PATH="$build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
LD_PRELOAD="$tmp/guard.so" "$build/fovea-calibrate" "$model" --threads 6 --json --out "$tmp/profile.json"
LD_PRELOAD="$tmp/guard.so" "$build/hybrid_test" "$model"
