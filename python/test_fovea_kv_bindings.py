#!/usr/bin/env python3
"""test_fovea_kv_bindings.py — 100% CPU-Only Verification of FoveaKVDirect & FoveaKVDaemon + Security Regressions.

Runs on FOVEA_KV_TEST_MODEL (defaulting to pinned Qwen3-0.6B-Q8_0.gguf, 28L -> auto gaze=16, wsig=18), verifying:
  - Exact parity between FoveaKVDirect (ctypes) and FoveaKVDaemon (JSON-RPC)
  - Interior NUL rejection on both direct and daemon
  - B1: Immediate non-blocking FIFO rejection (< 200 ms, ERR_CORRUPT) for pool_load_ckvp & open(eplh_path)
  - B3: Unconditional forged-n_tokens CKVP rejection (ERR_CORRUPT) for BOTH enable_taps=False & True
  - B4: Checked CLI integer parsing in fovea-kv-daemon rejecting overflow/negative/out-of-range with rc=2
  - B5: Fresh fovea_kv_last_error() on early INVALID_ARG, whitespace/control/invalid-UTF-8 page_id rejection,
        and finite vs non-finite temperature status codes
  - 0 open NVIDIA FDs, ZERO __pycache__.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import ctypes
import hashlib
import json
import math
import os
import struct
import subprocess
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List

os.environ["CUDA_VISIBLE_DEVICES"] = ""

PY_DIR = Path(__file__).resolve().parent
STAGE_DIR = PY_DIR.parent
REPO_ROOT = STAGE_DIR.parent
if str(PY_DIR) not in sys.path:
    sys.path.insert(0, str(PY_DIR))

from fovea_kv import (
    DEFAULT_DAEMON_PATH,
    FOVEA_KV_ABI_VERSION,
    FoveaKVDaemon,
    FoveaKVDirect,
    FoveaKVError,
    FoveaKVStatus,
    HudSpan,
    PageMode,
)

MODEL_06B = Path(os.environ.get("FOVEA_KV_TEST_MODEL", str(REPO_ROOT / "models" / "gguf" / "Qwen3-0.6B-Q8_0.gguf")))


def count_open_nvidia_fds() -> int:
    fd_dir = Path("/proc/self/fd")
    if not fd_dir.exists():
        return -1
    n = 0
    for entry in fd_dir.iterdir():
        try:
            tgt = os.readlink(entry)
        except OSError:
            continue
        if "/dev/nvidia" in tgt or "nvidia" in tgt.lower():
            n += 1
    return n


def _check(errors: List[str], cond: bool, msg: str) -> None:
    if not cond:
        errors.append(msg)


def _forge_ckvp_ntokens(src_path: Path, dst_path: Path, forged_n_tokens: int) -> None:
    raw = bytearray(src_path.read_bytes())
    struct.pack_into("<I", raw, 12, int(forged_n_tokens))
    wsig_dim = struct.unpack_from("<I", raw, 24)[0]
    kv_len = struct.unpack_from("<Q", raw, 32)[0]
    wsig_start = 136
    wsig_end = wsig_start + wsig_dim * 4
    kv_end = wsig_end + kv_len
    struct.pack_into("<I", raw, 28, zlib.crc32(bytes(raw[wsig_end:kv_end])) & 0xFFFFFFFF)
    h = hashlib.sha256()
    h.update(raw[:104])
    h.update(raw[wsig_start:wsig_end])
    h.update(raw[wsig_end:kv_end])
    raw[104:136] = h.digest()
    dst_path.write_bytes(bytes(raw))


def _exercise_client(client: Any, tag: str, ckvp_tmp: Path, errors: List[str]) -> Dict[str, Any]:
    mi = client.model_info()
    if isinstance(client, FoveaKVDirect):
        arch = client.arch_info()
        _check(errors, arch["global_attn_layers"] == list(range(28)) and not arch["is_hybrid"]
               and arch["rope_bokeh_supported"], "invalid GQA architecture")
    _check(errors, mi["n_layer"] == 28, f"{tag}: expected 28 layers, got {mi['n_layer']}")
    _check(errors, mi["resolved_gaze_layer"] == 16, f"{tag}: expected gaze_layer=16, got {mi['resolved_gaze_layer']}")
    _check(errors, mi["resolved_wsig_layer"] == 18, f"{tag}: expected wsig_layer=18, got {mi['resolved_wsig_layer']}")
    _check(errors, mi["model_load_count"] == 1, f"{tag}: expected model_load_count=1")
    _check(errors, mi["open_nvidia_fds"] == 0, f"{tag}: open_nvidia_fds={mi['open_nvidia_fds']}")

    n_sink = client.set_sinks_text("Anchor block for cross-language binding verification.\n")
    _check(errors, n_sink > 0, f"{tag}: set_sinks_text returned {n_sink}")

    hud_txt = "HUD:\nitem_a: billing invoice formula\nitem_b: network routing table\nEND\n"
    s0 = hud_txt.index("item_a:")
    e0 = hud_txt.index("\n", s0) + 1
    s1 = hud_txt.index("item_b:")
    e1 = hud_txt.index("\n", s1) + 1
    n_hud = client.set_hud(hud_txt, [HudSpan("item_a", s0, e0, False), HudSpan("item_b", s1, e1, False)])
    _check(errors, n_hud > 0, f"{tag}: set_hud returned {n_hud}")

    m_bg = client.pool_encode_page("p_bg", "Archive background record: status=STALE code=OLD0.\n")
    m_fg = client.pool_encode_page("p_fg", "Active foreground record: status=LIVE code=ZETA9.\n")
    _check(errors, m_bg["n_tokens"] > 0 and len(m_bg["content_sha256"]) == 64, f"{tag}: bad p_bg meta")
    _check(errors, m_fg["wsig_dim"] == mi["n_embd"], f"{tag}: wsig_dim mismatch")

    wsig = client.pool_get_wsig("p_fg")
    _check(errors, len(wsig) == mi["n_embd"] and all(math.isfinite(x) for x in wsig), f"{tag}: invalid wsig")

    # Reject invalid bokeh delta
    rejected_neg = False
    try:
        client.pool_set_state("p_bg", PageMode.BOKEH, -1)
    except FoveaKVError as exc:
        rejected_neg = exc.status == int(FoveaKVStatus.ERR_INVALID_ARG)
    _check(errors, rejected_neg, f"{tag}: failed to reject bokeh delta=-1")

    rejected_hi = False
    try:
        client.pool_set_state("p_bg", PageMode.BOKEH, 4096)
    except FoveaKVError as exc:
        rejected_hi = exc.status == int(FoveaKVStatus.ERR_INVALID_ARG)
    _check(errors, rejected_hi, f"{tag}: failed to reject bokeh delta=4096")

    # Mount bokeh +512 and sharp 0
    mb = client.pool_set_state("p_bg", PageMode.BOKEH, 512)
    mf = client.pool_set_state("p_fg", PageMode.SHARP, 0)
    _check(errors, mf["pos_min"] == mb["pos_max"] + 1 + 512, f"{tag}: bokeh +512 gap mismatch")

    # Save & reload CKVP0001
    client.pool_save_ckvp("p_fg", ckvp_tmp)
    client.pool_evict("p_fg")
    m_re = client.pool_load_ckvp("p_fg", ckvp_tmp)
    _check(errors, m_re["content_sha256"] == m_fg["content_sha256"], f"{tag}: CKVP sha256 mismatch")
    client.pool_set_state("p_fg", PageMode.SHARP, 0)

    # Unbroken Band-2 stream + </tool_call> stop + append + ring eviction
    kva0 = client.stream_begin("Check billing invoice formula and invoke tool.\n")
    _check(errors, kva0 > 0, f"{tag}: stream_begin kv_active={kva0}")

    g1 = client.stream_generate(
        max_tokens=24,
        temperature=0.0,
        stop_seqs=["</tool_call>"],
        force_text='<tool_call>{"op":"read","id":"p_fg"}</tool_call>IGNORE',
        capture_gaze=True,
        capture_wsig=True,
        capture_eplh=False,
    )
    _check(errors, g1["stop_reason"] == "STOP_SEQ" and g1["matched_stop"] == "</tool_call>", f"{tag}: stop_seq failed")
    _check(errors, len(g1["hud_gaze"]) == 2 and len(g1["page_gaze"]) == 2, f"{tag}: gaze counts wrong")
    _check(errors, abs(g1["gaze_mass_sum"] - 1.0) <= 1e-4, f"{tag}: gaze mass sum {g1['gaze_mass_sum']}")
    _check(errors, g1["query_wsig_dim"] == mi["n_embd"], f"{tag}: query_wsig_dim wrong")

    app_n, kva1 = client.stream_append("\n<tool_response>ok ZETA9</tool_response>\nAnswer: ")
    _check(errors, app_n > 0 and kva1 == g1["kv_active"] + app_n, f"{tag}: stream_append accounting mismatch")

    g2 = client.stream_generate(max_tokens=4, temperature=0.0, capture_gaze=True, capture_wsig=False, capture_eplh=False)
    _check(errors, g2["n_tokens"] > 0, f"{tag}: continuation generated 0 tokens")

    dropped, kva2 = client.stream_evict_ring(4)
    _check(errors, dropped == 4 and kva2 == g2["kv_active"] - 4, f"{tag}: ring eviction mismatch")

    st = client.pool_stats()
    _check(errors, st["slots_used"] == 2 and st["kv_active"] == kva2, f"{tag}: pool_stats mismatch")

    # Tokenize/detokenize roundtrip
    sample = "café_αβγ: fovea-kv v1"
    ids = client.tokenize(sample, add_special=False)
    rt = client.detokenize(ids)
    _check(errors, rt == sample, f"{tag}: detokenize roundtrip mismatch: {rt!r}")

    client.stream_reset()
    return {
        "n_layer": mi["n_layer"],
        "resolved_gaze_layer": mi["resolved_gaze_layer"],
        "resolved_wsig_layer": mi["resolved_wsig_layer"],
        "g1_text": g1["text"],
        "g2_text": g2["text"],
        "g1_hud_gaze": [round(x["raw_mass"], 6) for x in g1["hud_gaze"]],
        "g1_page_gaze": [round(x["raw_mass"], 6) for x in g1["page_gaze"]],
        "kva_after_ring": kva2,
        "tokenize_len": len(ids),
        "open_nvidia_fds": mi["open_nvidia_fds"],
    }


def _run_security_regressions(tdp: Path, errors: List[str]) -> Dict[str, Any]:
    # B1: FIFO deadlock regression (both pool_load_ckvp and fovea_kv_open(eplh_path=fifo))
    fifo_p = tdp / "evil.fifo"
    os.mkfifo(fifo_p)

    t_b1_0 = time.monotonic()
    b1_eplh_ok = False
    try:
        with FoveaKVDirect(MODEL_06B, eplh_path=fifo_p, n_ctx=512, band1_pool_cap=64, ngl=0, threads=4):
            pass
    except FoveaKVError as exc:
        b1_eplh_ok = (exc.status == int(FoveaKVStatus.ERR_CORRUPT)) and ("regular file" in exc.message)
    b1_eplh_ms = (time.monotonic() - t_b1_0) * 1000.0

    # B1 (pool_load_ckvp) + B3 (forged n_tokens w/ taps OFF & ON) + B5 (fresh last_error & page_id validation)
    valid_ckvp = tdp / "valid_6tok.ckvp"
    forged_ckvp = tdp / "forged_1tok.ckvp"
    b1_ckvp_ok = False
    b1_ckvp_ms = 9999.0
    b3_taps_on_ok = False
    b3_taps_off_ok = False
    b5_direct_ok = False
    b5_daemon_ok = False
    b5_temp_ok = False

    with FoveaKVDirect(MODEL_06B, n_ctx=512, band1_pool_cap=64, band1_max_slots=4, ngl=0, threads=4, enable_taps=True) as kv:
        m_src = kv.pool_encode_page("p_src", "one two three four five six")
        kv.pool_save_ckvp("p_src", valid_ckvp)
        _forge_ckvp_ntokens(valid_ckvp, forged_ckvp, 1 if m_src["n_tokens"] > 1 else 2)

        # B1: pool_load_ckvp on FIFO must fail immediately (< 200 ms) with ERR_CORRUPT
        t_c0 = time.monotonic()
        try:
            kv.pool_load_ckvp("p_fifo", fifo_p)
        except FoveaKVError as exc:
            b1_ckvp_ok = (exc.status == int(FoveaKVStatus.ERR_CORRUPT)) and ("regular file" in exc.message)
        b1_ckvp_ms = (time.monotonic() - t_c0) * 1000.0

        # B3 (enable_taps=True): forged n_tokens must pass header checksums & fail token-span check with ERR_CORRUPT
        try:
            kv.pool_load_ckvp("p_forged_on", forged_ckvp)
        except FoveaKVError as exc:
            b3_taps_on_ok = (exc.status == int(FoveaKVStatus.ERR_CORRUPT)) and ("token span" in exc.message)

        # B5 direct: trigger unrelated error, then verify empty/whitespace/control/invalid-UTF-8 page_id
        # updates last_error freshly instead of leaking prior error!
        try:
            kv.pool_set_state("p_src", PageMode.BOKEH, 999999)
        except FoveaKVError:
            pass
        stale_empty_ok = False
        try:
            kv.pool_encode_page("", "hello")
        except FoveaKVError as exc:
            stale_empty_ok = (exc.status == int(FoveaKVStatus.ERR_INVALID_ARG)) and ("rope_delta" not in exc.message)

        ws_rejected = False
        try:
            kv.pool_encode_page("   ", "hello")
        except FoveaKVError as exc:
            ws_rejected = (exc.status == int(FoveaKVStatus.ERR_INVALID_ARG)) and ("whitespace" in exc.message)

        ctrl_rejected = False
        try:
            kv.pool_encode_page("\t\n", "hello")
        except FoveaKVError as exc:
            ctrl_rejected = (exc.status == int(FoveaKVStatus.ERR_INVALID_ARG)) and ("control" in exc.message)

        # Invalid raw UTF-8 bytes in page_id directly through C ABI
        st_bad_utf8 = kv._lib.fovea_kv_pool_encode_page(kv._h, b"\xff\xfe", b"hello", None)
        msg_bad_utf8 = kv._lib.fovea_kv_last_error(kv._h).decode("utf-8", errors="replace")
        bad_utf8_rejected = (st_bad_utf8 == int(FoveaKVStatus.ERR_INVALID_ARG)) and ("UTF-8" in msg_bad_utf8)

        # B5 temperature status codes: negative finite -> INVALID_ARG, NaN -> NONFINITE
        kv.stream_begin("yes")
        neg_temp_ok = False
        try:
            kv.stream_generate(max_tokens=1, temperature=-1.0)
        except FoveaKVError as exc:
            neg_temp_ok = exc.status == int(FoveaKVStatus.ERR_INVALID_ARG)
        nan_temp_ok = False
        try:
            kv.stream_generate(max_tokens=1, temperature=float("nan"))
        except FoveaKVError as exc:
            nan_temp_ok = exc.status == int(FoveaKVStatus.ERR_NONFINITE)
        b5_temp_ok = neg_temp_ok and nan_temp_ok
        b5_direct_ok = stale_empty_ok and ws_rejected and ctrl_rejected and bad_utf8_rejected

    # B3 (enable_taps=False): forged n_tokens must STILL fail token-span check with ERR_CORRUPT and keep seq 0 healthy!
    with FoveaKVDirect(MODEL_06B, n_ctx=512, band1_pool_cap=64, band1_max_slots=4, ngl=0, threads=4, enable_taps=False) as kv_notap:
        meta = kv_notap.pool_encode_page("source", "one two three four five six")
        kv_notap.pool_save_ckvp("source", valid_ckvp)
        _forge_ckvp_ntokens(valid_ckvp, forged_ckvp, 1 if meta["n_tokens"] > 1 else 2)
        try:
            kv_notap.pool_load_ckvp("p_forged_off", forged_ckvp)
        except FoveaKVError as exc:
            b3_taps_off_ok = (exc.status == int(FoveaKVStatus.ERR_CORRUPT)) and ("token span" in exc.message)
        # Confirm handle & seq 0 remain completely healthy after rejection
        kva_ok = kv_notap.stream_begin("Hello world") > 0
        b3_taps_off_ok = b3_taps_off_ok and kva_ok

    # B5 daemon: fresh last_error on empty page_id + whitespace/control page_id rejection
    with FoveaKVDaemon(MODEL_06B, n_ctx=512, band1_pool_cap=64, band1_max_slots=4, ngl=0, threads=4) as dm:
        dm.pool_encode_page("p0", "hello")
        try:
            dm.pool_set_state("p0", PageMode.BOKEH, 999999)
        except FoveaKVError:
            pass
        dm_empty_ok = False
        try:
            dm.pool_encode_page("", "hello")
        except FoveaKVError as exc:
            dm_empty_ok = (exc.status == int(FoveaKVStatus.ERR_INVALID_ARG)) and ("rope_delta" not in exc.message)
        dm_ws_ok = False
        try:
            dm.pool_encode_page("   ", "hello")
        except FoveaKVError as exc:
            dm_ws_ok = exc.status == int(FoveaKVStatus.ERR_INVALID_ARG)
        dm_ctrl_ok = False
        try:
            dm.pool_encode_page("\t\n", "hello")
        except FoveaKVError as exc:
            dm_ctrl_ok = exc.status == int(FoveaKVStatus.ERR_INVALID_ARG)
        b5_daemon_ok = dm_empty_ok and dm_ws_ok and dm_ctrl_ok

    # B4: Checked CLI integer parsing in fovea-kv-daemon (all must exit rc=2 fast without loading model)
    b4_cases = [
        ["--n-ctx", "4294967808"],
        ["--n-ctx", "-1"],
        ["--n-ctx", "2147483648"],
        ["--threads", "0"],
        ["--ngl", "-1"],
        ["--n-ctx", "512abc"],
    ]
    b4_rcs: List[int] = []
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    for extra in b4_cases:
        cp = subprocess.run(
            [str(DEFAULT_DAEMON_PATH), "--model", str(MODEL_06B)] + extra,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            env=env,
            timeout=5.0,
            check=False,
        )
        b4_rcs.append(int(cp.returncode))
    b4_ok = all(rc == 2 for rc in b4_rcs)

    b1_ok = b1_eplh_ok and b1_ckvp_ok and (b1_ckvp_ms < 200.0)
    b3_ok = b3_taps_on_ok and b3_taps_off_ok
    b5_ok = b5_direct_ok and b5_daemon_ok and b5_temp_ok

    _check(errors, b1_ok, f"B1 FIFO rejection failed: eplh={b1_eplh_ok} ({b1_eplh_ms:.1f}ms) ckvp={b1_ckvp_ok} ({b1_ckvp_ms:.1f}ms)")
    _check(errors, b3_ok, f"B3 forged n_tokens rejection failed: taps_on={b3_taps_on_ok} taps_off={b3_taps_off_ok}")
    _check(errors, b4_ok, f"B4 daemon CLI overflow rejection failed: rcs={b4_rcs}")
    _check(errors, b5_ok, f"B5 stale last_error / page_id / temp failed: direct={b5_direct_ok} daemon={b5_daemon_ok} temp={b5_temp_ok}")

    return {
        "b1_fifo_rejected": b1_ok,
        "b1_ckvp_ms": round(b1_ckvp_ms, 2),
        "b3_forged_ntokens_taps_on": b3_taps_on_ok,
        "b3_forged_ntokens_taps_off": b3_taps_off_ok,
        "b4_cli_overflow_all_rc2": b4_ok,
        "b5_fresh_last_error_and_page_id": b5_ok,
    }


def main() -> int:
    t0 = time.monotonic()
    errors: List[str] = []
    if not MODEL_06B.is_file():
        print(json.dumps({"ok": False, "error": f"Missing {MODEL_06B}"}))
        return 1

    with tempfile.TemporaryDirectory(prefix="fovea_kv_pybind_") as td:
        tdp = Path(td)
        nul_direct_ok = False
        nul_daemon_ok = False
        with FoveaKVDirect(MODEL_06B, n_ctx=2048, band1_pool_cap=512, ngl=0, threads=8) as direct:
            _check(errors, direct.abi_version() == FOVEA_KV_ABI_VERSION, "direct ABI version mismatch")
            res_direct = _exercise_client(direct, "direct", tdp / "direct.ckvp", errors)
            # Regression: Python FoveaKVDirect rejects interior NUL before ctypes!
            caught_n = 0
            for fn in (
                lambda: direct.tokenize("abc\x00def"),
                lambda: direct.pool_encode_page("p\x001", "hello"),
                lambda: direct.stream_begin("hi\x00there"),
            ):
                try:
                    fn()
                except ValueError:
                    caught_n += 1
            nul_direct_ok = caught_n == 3
            _check(errors, nul_direct_ok, f"direct NUL rejection caught {caught_n}/3")

        with FoveaKVDaemon(MODEL_06B, n_ctx=2048, band1_pool_cap=512, ngl=0, threads=8) as daemon:
            res_daemon = _exercise_client(daemon, "daemon", tdp / "daemon.ckvp", errors)
            # Regression: daemon rejects JSON-escaped \u0000 cleanly with INVALID_ARG!
            daemon_py_caught = False
            try:
                daemon.tokenize("abc\x00def")
            except ValueError:
                daemon_py_caught = True
            daemon_wire_caught = False
            if daemon._proc and daemon._proc.stdin:
                daemon._proc.stdin.write('{"cmd":"tokenize","text":"abc\\u0000def"}\n')
                daemon._proc.stdin.flush()
                raw_resp = daemon._readline()
                daemon_wire_caught = (raw_resp.get("ok") is False and raw_resp.get("status") == "INVALID_ARG")
            still_alive = daemon.model_info().get("n_layer") == 28
            nul_daemon_ok = daemon_py_caught and daemon_wire_caught and still_alive
            _check(errors, nul_daemon_ok, "daemon NUL (\\u0000) rejection failed")

        security_regressions = _run_security_regressions(tdp, errors)

    # Cross-mode parity: FoveaKVDirect (ctypes) == FoveaKVDaemon (JSON-RPC)
    _check(errors, res_direct["g1_text"] == res_daemon["g1_text"], "direct vs daemon g1_text mismatch")
    _check(errors, res_direct["g2_text"] == res_daemon["g2_text"], "direct vs daemon g2_text mismatch")
    _check(errors, res_direct["g1_hud_gaze"] == res_daemon["g1_hud_gaze"], "direct vs daemon hud_gaze mismatch")
    _check(errors, res_direct["g1_page_gaze"] == res_daemon["g1_page_gaze"], "direct vs daemon page_gaze mismatch")
    _check(errors, res_direct["kva_after_ring"] == res_daemon["kva_after_ring"], "direct vs daemon kva mismatch")

    nv_fds = count_open_nvidia_fds()
    _check(errors, nv_fds == 0, f"python test opened nvidia fds: {nv_fds}")

    receipt = {
        "schema": "fovea_kv_python_bindings_test_v1",
        "ok": len(errors) == 0,
        "open_nvidia_fds": nv_fds,
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
        "direct": res_direct,
        "daemon": res_daemon,
        "direct_daemon_parity": (
            res_direct["g1_text"] == res_daemon["g1_text"]
            and res_direct["g2_text"] == res_daemon["g2_text"]
            and res_direct["g1_hud_gaze"] == res_daemon["g1_hud_gaze"]
            and res_direct["g1_page_gaze"] == res_daemon["g1_page_gaze"]
        ),
        "nul_rejection_direct": nul_direct_ok,
        "nul_rejection_daemon": nul_daemon_ok,
        "security_regressions": security_regressions,
        "errors": errors,
    }
    out_p = STAGE_DIR / "artifacts" / "python_bindings_receipt.json"
    if out_p.parent.is_dir():
        out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
