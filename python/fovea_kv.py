#!/usr/bin/env python3
"""fovea_kv.py — Zero-dependency Python client for fovea-kv (ABI v1).

Provides BOTH:
  - FoveaKVDirect: in-process ctypes wrapper directly over build/libfovea_kv.so
  - FoveaKVDaemon: subprocess line-delimited JSON-RPC client over build/fovea-kv-daemon

Zero external dependencies, zero preexec_fn, no import-time process mutations.
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import weakref
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

__version__ = "2.4.0"
FOVEA_KV_ABI_VERSION = 1
FOVEA_KV_MAX_BOKEH_DELTA = 2048
FOVEA_KV_SHA256_HEX_LEN = 65

_PKG_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LIB_PATH = Path(os.environ.get("FOVEA_KV_LIB_PATH", str(_PKG_ROOT / "build" / "libfovea_kv.so")))
DEFAULT_DAEMON_PATH = Path(os.environ.get("FOVEA_KV_DAEMON_PATH", str(_PKG_ROOT / "build" / "fovea-kv-daemon")))


class FoveaKVStatus(IntEnum):
    OK = 0
    ERR_INVALID_ARG = 1
    ERR_NOT_INITIALIZED = 2
    ERR_NOT_FOUND = 3
    ERR_POOL_FULL = 4
    ERR_CTX_FULL = 5
    ERR_IO = 6
    ERR_CORRUPT = 7
    ERR_NONFINITE = 8
    ERR_LORA_REJECTED = 9
    ERR_BUFFER_TOO_SMALL = 10
    ERR_INTERNAL = 11
    ERR_OOM = 12
    ERR_RING_FULL = 13
    ERR_UNSUPPORTED = 14


class ArchKind(IntEnum):
    PURE_GQA = 0
    HYBRID_RECURRENT_ROPE = 1
    HYBRID_RECURRENT_NOPE = 2
    SWA_GLOBAL = 5
    UNSUPPORTED_SWA = 3
    UNSUPPORTED_RECURRENT = 4


class PageMode(IntEnum):
    INACTIVE = 0
    SHARP = 1
    BOKEH = 2


class StopReason(IntEnum):
    MAX_TOKENS = 0
    EOG = 1
    STOP_SEQ = 2
    RING_LIMIT = 3


def _cstr_bytes(s: str | Path, field: str = "string") -> bytes:
    txt = str(s)
    if "\x00" in txt:
        raise ValueError(f"interior NUL byte not allowed in {field}")
    return txt.encode("utf-8")


def _check_no_nul(s: str | Path, field: str = "string") -> str:
    txt = str(s)
    if "\x00" in txt:
        raise ValueError(f"interior NUL byte not allowed in {field}")
    return txt


class FoveaKVError(RuntimeError):
    def __init__(self, status: int, message: str) -> None:
        self.status = int(status)
        self.message = str(message)
        super().__init__(f"FoveaKVError(status={self.status}): {self.message}")


# ---------------- Ctypes Mirror Structs (exact match to include/fovea_kv.h) ----------------


class _CConfig(ctypes.Structure):
    _fields_ = [
        ("model_path", ctypes.c_char_p),
        ("eplh_path", ctypes.c_char_p),
        ("n_ctx", ctypes.c_uint32),
        ("band0_sink_cap", ctypes.c_uint32),
        ("band1_pool_cap", ctypes.c_uint32),
        ("band1_max_slots", ctypes.c_uint32),
        ("band2_ring_cap", ctypes.c_uint32),
        ("n_ubatch", ctypes.c_uint32),
        ("ngl", ctypes.c_int32),
        ("threads", ctypes.c_int32),
        ("gaze_layer", ctypes.c_int32),
        ("wsig_layer", ctypes.c_int32),
        ("auto_evict_lru", ctypes.c_bool),
        ("enable_taps", ctypes.c_bool),
    ]


class _CArchInfo(ctypes.Structure):
    _fields_ = [
        ("arch_kind", ctypes.c_int),
        ("n_layer", ctypes.c_uint32),
        ("n_global_attn_layers", ctypes.c_uint32),
        ("is_hybrid", ctypes.c_bool),
        ("is_nope", ctypes.c_bool),
        ("rope_bokeh_supported", ctypes.c_bool),
        ("kv_bytes_per_token", ctypes.c_uint64),
        ("global_attn_mask", ctypes.c_uint64 * 64),
    ]


class _CModelInfo(ctypes.Structure):
    _fields_ = [
        ("n_layer", ctypes.c_uint32),
        ("n_embd", ctypes.c_uint32),
        ("n_head", ctypes.c_uint32),
        ("n_head_kv", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("resolved_gaze_layer", ctypes.c_uint32),
        ("resolved_wsig_layer", ctypes.c_uint32),
        ("model_load_count", ctypes.c_uint32),
        ("memory_can_shift", ctypes.c_bool),
        ("open_nvidia_fds", ctypes.c_int32),
    ]


class _CSpan(ctypes.Structure):
    _fields_ = [
        ("label", ctypes.c_char_p),
        ("start", ctypes.c_uint32),
        ("end", ctypes.c_uint32),
        ("is_token_span", ctypes.c_bool),
    ]


class _CPageMeta(ctypes.Structure):
    _fields_ = [
        ("n_tokens", ctypes.c_uint32),
        ("seq_id", ctypes.c_int32),
        ("mode", ctypes.c_int),
        ("rope_delta", ctypes.c_int32),
        ("pos_min", ctypes.c_int32),
        ("pos_max", ctypes.c_int32),
        ("wsig_dim", ctypes.c_uint32),
        ("content_sha256", ctypes.c_char * FOVEA_KV_SHA256_HEX_LEN),
    ]


class _CStats(ctypes.Structure):
    _fields_ = [
        ("kv_active", ctypes.c_uint32),
        ("logical_pos", ctypes.c_uint32),
        ("band0_tokens", ctypes.c_uint32),
        ("band1_mounted_tokens", ctypes.c_uint32),
        ("band1_pinned_tokens", ctypes.c_uint32),
        ("band1_pool_cap", ctypes.c_uint32),
        ("hud_tokens", ctypes.c_uint32),
        ("band2_tokens", ctypes.c_uint32),
        ("slots_used", ctypes.c_uint32),
        ("slots_max", ctypes.c_uint32),
        ("evictions_total", ctypes.c_uint64),
        ("last_mount_us", ctypes.c_double),
    ]


class _CGenCfg(ctypes.Structure):
    _fields_ = [
        ("max_tokens", ctypes.c_uint32),
        ("temperature", ctypes.c_float),
        ("top_p", ctypes.c_float),
        ("seed", ctypes.c_uint64),
        ("stop_seqs", ctypes.POINTER(ctypes.c_char_p)),
        ("n_stop_seqs", ctypes.c_size_t),
        ("capture_gaze", ctypes.c_bool),
        ("capture_wsig", ctypes.c_bool),
        ("capture_eplh", ctypes.c_bool),
        ("force_text", ctypes.c_char_p),
    ]


class _CGazeEntry(ctypes.Structure):
    _fields_ = [
        ("label", ctypes.c_char_p),
        ("raw_mass", ctypes.c_double),
        ("norm_mass", ctypes.c_double),
        ("n_tokens", ctypes.c_uint32),
    ]


class _CEplh(ctypes.Structure):
    _fields_ = [
        ("valid", ctypes.c_bool),
        ("p_gap", ctypes.c_double),
        ("p_lock", ctypes.c_double),
        ("p_epi", ctypes.c_double),
        ("p_skill", ctypes.c_double),
        ("p_none", ctypes.c_double),
        ("full_vocab_entropy", ctypes.c_double),
        ("top1_prob", ctypes.c_double),
        ("top2_margin", ctypes.c_double),
    ]


class _CGenResult(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_char_p),
        ("text_len", ctypes.c_size_t),
        ("token_ids", ctypes.POINTER(ctypes.c_int32)),
        ("n_tokens", ctypes.c_size_t),
        ("stop_reason", ctypes.c_int),
        ("matched_stop", ctypes.c_char_p),
        ("kv_active", ctypes.c_uint32),
        ("logical_pos", ctypes.c_uint32),
        ("hud_gaze", ctypes.POINTER(_CGazeEntry)),
        ("n_hud_gaze", ctypes.c_size_t),
        ("page_gaze", ctypes.POINTER(_CGazeEntry)),
        ("n_page_gaze", ctypes.c_size_t),
        ("gaze_mass_sum", ctypes.c_double),
        ("gaze_max_head_err", ctypes.c_double),
        ("gaze_pad_mass", ctypes.c_double),
        ("query_wsig", ctypes.POINTER(ctypes.c_float)),
        ("query_wsig_dim", ctypes.c_size_t),
        ("eplh", _CEplh),
        ("elapsed_ms", ctypes.c_double),
    ]


class ClockMode(IntEnum):
    NATIVE = 0
    CLAMPED = 1
    EARLY_LAND = 2


class _CClockPolicy(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_int),
        ("total_loops", ctypes.c_uint32),
        ("cond_k", ctypes.c_uint32),
        ("land_at_loop", ctypes.c_uint32),
    ]


class _CLoopGaze(ctypes.Structure):
    _fields_ = [
        ("loop_idx", ctypes.c_int32),
        ("band1_mass", ctypes.c_float),
        ("delta_3_1_lag2", ctypes.c_float),
        ("delta_3_2", ctypes.c_float),
        ("p1_top_prob", ctypes.c_float),
        ("valid", ctypes.c_uint32),
    ]


FOVEA_KV_PACK_ID_MAX = 128


class _CPackCal(ctypes.Structure):
    _fields_ = [
        ("pack_id", ctypes.c_char * FOVEA_KV_PACK_ID_MAX),
        ("model_sha256", ctypes.c_char * FOVEA_KV_SHA256_HEX_LEN),
        ("tau_gaze", ctypes.c_double),
        ("tau_delta_3_2", ctypes.c_double),
        ("tau_wpk_mounted", ctypes.c_double),
        ("tau_void", ctypes.c_double),
        ("ema_alpha", ctypes.c_double),
        ("hub_lambda", ctypes.c_double),
    ]


class CompassHit(ctypes.Structure):
    _fields_ = [
        ("seq", ctypes.c_uint64),
        ("top_ids", ctypes.c_uint32 * 8),
        ("top_scores", ctypes.c_float * 8),
        ("top_kinds", ctypes.c_uint8 * 8),
        ("action_id", ctypes.c_uint32),
        ("action_score", ctypes.c_float),
        ("mounted_id", ctypes.c_uint32),
        ("mounted_score", ctypes.c_float),
        ("topic_id", ctypes.c_uint32),
        ("topic_score", ctypes.c_float),
        ("topic_second_score", ctypes.c_float),
        ("n_active", ctypes.c_uint32),
        ("status", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


FOVEA_KV_COMPASS_ABI_VERSION = 0x00020400
FOVEA_KV_COMPASS_INVALID_ID = 0xFFFFFFFF
FOVEA_KV_LM_EMPTY = 0
FOVEA_KV_LM_ACTION = 1
FOVEA_KV_LM_MOUNTED = 2
FOVEA_KV_LM_TOPIC = 3
FOVEA_KV_LM_DISTRACTOR = 4
FOVEA_KV_COMPASS_ASYNC_NONBLOCKING = 0
FOVEA_KV_COMPASS_SYNC_IMMEDIATE = 1
FOVEA_KV_COMPASS_POOL_LAST_ROW = 0
FOVEA_KV_COMPASS_POOL_MEAN_ALL = 1


class BackendV1(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t), ("abi_version", ctypes.c_uint32),
        ("capabilities", ctypes.c_uint64), ("name", ctypes.c_char_p),
        ("destroy", ctypes.CFUNCTYPE(None, ctypes.c_void_p)),
        ("last_error", ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p)),
        ("describe", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(_CModelInfo), ctypes.POINTER(_CArchInfo))),
        ("tokenize", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_bool, ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t))),
        ("detokenize", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t, ctypes.POINTER(ctypes.c_char), ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t))),
        ("encode", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p))),
        ("release_page", ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)),
        ("page_bytes", ctypes.CFUNCTYPE(ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p)),
        ("mount", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_float)),
        ("unmount", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)),
        ("clear", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)),
        ("reset", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)),
        ("forward", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_int32, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t)),
        ("sample", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.POINTER(ctypes.c_int32))),
        ("gaze", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float))),
        ("wsig", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t, ctypes.c_uint32, ctypes.c_bool, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t)),
        ("save_ckvp", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p)),
        ("load_ckvp", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(_CPageMeta))),
        ("set_clock_policy", ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(_CClockPolicy))),
        ("read_loop_gaze", ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(_CLoopGaze))),
    ]


FOVEA_KV_BACKEND_ABI_V1 = 1
FOVEA_KV_CAP_PAGE_TABLE = 1 << 0
FOVEA_KV_CAP_ROPE_BOKEH = 1 << 1
FOVEA_KV_CAP_NOPE_DIMMER = 1 << 2
FOVEA_KV_CAP_GAZE = 1 << 3
FOVEA_KV_CAP_WSIG_TAP = 1 << 4
FOVEA_KV_CAP_EARLY_ABORT = 1 << 5
FOVEA_KV_CAP_ELASTIC_LOOPS = 1 << 6
FOVEA_KV_CAP_RECURRENT_ISOLATED = 1 << 7
FOVEA_KV_CAP_CKVP_WARM = 1 << 8
FOVEA_KV_CAP_CLAMPED_CLOCK = 1 << 9
FOVEA_KV_CAP_EARLY_LANDING = 1 << 10


def _bind_lib(lib_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(lib_path))
    handle = ctypes.c_void_p
    lib.fovea_kv_create_with_backend.argtypes = [ctypes.POINTER(BackendV1), handle, ctypes.POINTER(_CConfig), ctypes.POINTER(handle)]
    lib.fovea_kv_backend_caps.argtypes = [handle]
    lib.fovea_kv_backend_caps.restype = ctypes.c_uint64
    lib.fovea_kv_backend_name.argtypes = [handle]
    lib.fovea_kv_backend_name.restype = ctypes.c_char_p
    lib.fovea_kv_pool_set_beta.argtypes = [handle, ctypes.c_char_p, ctypes.c_float]
    lib.fovea_kv_pool_page_bytes.argtypes = [handle, ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.fovea_kv_set_backend_layers.argtypes = [handle, ctypes.c_int32, ctypes.c_int32]
    lib.fovea_kv_set_backend_loops.argtypes = [handle, ctypes.c_uint32]
    lib.fovea_kv_forward_tokens.argtypes = [handle, ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t, ctypes.c_uint32]
    lib.fovea_kv_page_gaze.argtypes = [handle, ctypes.c_char_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)]
    lib.fovea_kv_query_wsig.argtypes = [handle, ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
    lib.fovea_kv_read_wsig.argtypes = [handle, ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t, ctypes.c_uint32, ctypes.c_bool, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
    lib.fovea_kv_abi_version.argtypes = []
    lib.fovea_kv_abi_version.restype = ctypes.c_uint32
    lib.fovea_kv_status_str.argtypes = [ctypes.c_int]
    lib.fovea_kv_status_str.restype = ctypes.c_char_p
    lib.fovea_kv_config_default.argtypes = [ctypes.POINTER(_CConfig)]
    lib.fovea_kv_config_default.restype = None
    lib.fovea_kv_gen_cfg_default.argtypes = [ctypes.POINTER(_CGenCfg)]
    lib.fovea_kv_gen_cfg_default.restype = None
    lib.fovea_kv_open.argtypes = [
        ctypes.POINTER(_CConfig),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.fovea_kv_open.restype = ctypes.c_int
    lib.fovea_kv_close.argtypes = [ctypes.c_void_p]
    lib.fovea_kv_close.restype = None
    lib.fovea_kv_last_error.argtypes = [ctypes.c_void_p]
    lib.fovea_kv_last_error.restype = ctypes.c_char_p
    lib.fovea_kv_swa_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    lib.fovea_kv_swa_info.restype = ctypes.c_int
    lib.fovea_kv_arch_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(_CArchInfo)]
    lib.fovea_kv_arch_info.restype = ctypes.c_int
    lib.fovea_kv_model_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(_CModelInfo)]
    lib.fovea_kv_model_info.restype = ctypes.c_int
    lib.fovea_kv_set_sinks_text.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint32)]
    lib.fovea_kv_set_sinks_text.restype = ctypes.c_int
    lib.fovea_kv_set_hud.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(_CSpan),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.fovea_kv_set_hud.restype = ctypes.c_int
    lib.fovea_kv_pool_encode_page.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(_CPageMeta),
    ]
    lib.fovea_kv_pool_encode_page.restype = ctypes.c_int
    lib.fovea_kv_pool_get_wsig.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.fovea_kv_pool_get_wsig.restype = ctypes.c_int
    lib.fovea_kv_pool_get_page_meta.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(_CPageMeta)]
    lib.fovea_kv_pool_get_page_meta.restype = ctypes.c_int
    lib.fovea_kv_pool_set_state.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int32]
    lib.fovea_kv_pool_set_state.restype = ctypes.c_int
    lib.fovea_kv_pool_save_ckvp.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.fovea_kv_pool_save_ckvp.restype = ctypes.c_int
    lib.fovea_kv_pool_load_ckvp.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(_CPageMeta),
    ]
    lib.fovea_kv_pool_load_ckvp.restype = ctypes.c_int
    lib.fovea_kv_encode_ckvp_isolated.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(_CPageMeta),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.fovea_kv_encode_ckvp_isolated.restype = ctypes.c_int
    lib.fovea_kv_pool_evict.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.fovea_kv_pool_evict.restype = ctypes.c_int
    lib.fovea_kv_pool_clear.argtypes = [ctypes.c_void_p]
    lib.fovea_kv_pool_clear.restype = ctypes.c_int
    lib.fovea_kv_pool_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_CStats)]
    lib.fovea_kv_pool_stats.restype = ctypes.c_int
    lib.fovea_kv_stream_begin.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint32)]
    lib.fovea_kv_stream_begin.restype = ctypes.c_int
    lib.fovea_kv_stream_append.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.fovea_kv_stream_append.restype = ctypes.c_int
    lib.fovea_kv_stream_generate.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_CGenCfg),
        ctypes.POINTER(_CGenResult),
    ]
    lib.fovea_kv_stream_generate.restype = ctypes.c_int
    lib.fovea_kv_gen_result_free.argtypes = [ctypes.POINTER(_CGenResult)]
    lib.fovea_kv_gen_result_free.restype = None
    lib.fovea_kv_stream_evict_ring.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.fovea_kv_stream_evict_ring.restype = ctypes.c_int
    lib.fovea_kv_stream_reset.argtypes = [ctypes.c_void_p]
    lib.fovea_kv_stream_reset.restype = ctypes.c_int
    lib.fovea_kv_lora_register.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_uint32]
    lib.fovea_kv_lora_register.restype = ctypes.c_int
    lib.fovea_kv_lora_set_active.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_float]
    lib.fovea_kv_lora_set_active.restype = ctypes.c_int
    lib.fovea_kv_tokenize.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_bool,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.fovea_kv_tokenize.restype = ctypes.c_int
    lib.fovea_kv_detokenize.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.fovea_kv_detokenize.restype = ctypes.c_int
    lib.fovea_kv_get_logits.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.fovea_kv_get_logits.restype = ctypes.c_int
    lib.fovea_kv_set_clock_policy.argtypes = [handle, ctypes.POINTER(_CClockPolicy)]
    lib.fovea_kv_set_clock_policy.restype = ctypes.c_int
    lib.fovea_kv_read_loop_gaze.argtypes = [handle, ctypes.c_int32, ctypes.POINTER(_CLoopGaze)]
    lib.fovea_kv_read_loop_gaze.restype = ctypes.c_int
    lib.fovea_kv_load_pack_cal_toml.argtypes = [ctypes.c_char_p, ctypes.POINTER(_CPackCal)]
    lib.fovea_kv_load_pack_cal_toml.restype = ctypes.c_int
    lib.fovea_kv_save_pack_cal_toml.argtypes = [ctypes.c_char_p, ctypes.POINTER(_CPackCal)]
    lib.fovea_kv_save_pack_cal_toml.restype = ctypes.c_int
    lib.fovea_kv_attach_compass.argtypes = [handle, handle, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    lib.fovea_kv_attach_compass.restype = ctypes.c_int
    lib.fovea_kv_detach_compass.argtypes = [handle]
    lib.fovea_kv_detach_compass.restype = ctypes.c_int
    lib.fovea_kv_last_compass_hit.argtypes = [handle, ctypes.POINTER(CompassHit)]
    lib.fovea_kv_last_compass_hit.restype = ctypes.c_int
    lib.fovea_kv_compass_create.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    lib.fovea_kv_compass_create.restype = handle
    lib.fovea_kv_compass_destroy.argtypes = [handle]
    lib.fovea_kv_compass_destroy.restype = None
    lib.fovea_kv_compass_load_wpk_f16.argtypes = [handle, ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_float)]
    lib.fovea_kv_compass_load_wpk_f16.restype = ctypes.c_int32
    lib.fovea_kv_compass_upload_landmarks_f16.argtypes = [
        handle, ctypes.c_int32, ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.fovea_kv_compass_upload_landmarks_f16.restype = ctypes.c_int32
    lib.fovea_kv_compass_update_slot_f16.argtypes = [
        handle, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint8, ctypes.POINTER(ctypes.c_uint16),
    ]
    lib.fovea_kv_compass_update_slot_f16.restype = ctypes.c_int32
    lib.fovea_kv_compass_set_ema.argtypes = [handle, ctypes.c_float]
    lib.fovea_kv_compass_set_ema.restype = ctypes.c_int32
    lib.fovea_kv_compass_reset_ema.argtypes = [handle, ctypes.c_void_p]
    lib.fovea_kv_compass_reset_ema.restype = ctypes.c_int32
    lib.fovea_kv_compass_upload_hub_bias_f32.argtypes = [
        handle, ctypes.c_int32, ctypes.POINTER(ctypes.c_float), ctypes.c_float,
    ]
    lib.fovea_kv_compass_upload_hub_bias_f32.restype = ctypes.c_int32
    lib.fovea_kv_compass_set_hub_lambda.argtypes = [handle, ctypes.c_float]
    lib.fovea_kv_compass_set_hub_lambda.restype = ctypes.c_int32
    lib.fovea_kv_compass_eval_host.argtypes = [
        handle, ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(CompassHit),
    ]
    lib.fovea_kv_compass_eval_host.restype = ctypes.c_int32
    lib.fovea_kv_compass_copy_last_z_f32.argtypes = [handle, ctypes.POINTER(ctypes.c_float)]
    lib.fovea_kv_compass_copy_last_z_f32.restype = ctypes.c_int32
    lib.fovea_kv_compass_abi_version.argtypes = []
    lib.fovea_kv_compass_abi_version.restype = ctypes.c_uint32
    lib.fovea_kv_compass_cuda_compiled.argtypes = []
    lib.fovea_kv_compass_cuda_compiled.restype = ctypes.c_int32
    lib.fovea_kv_compass_last_error.argtypes = []
    lib.fovea_kv_compass_last_error.restype = ctypes.c_char_p
    return lib


def _meta_to_dict(m: _CPageMeta) -> Dict[str, Any]:
    mode_map = {0: "INACTIVE", 1: "SHARP", 2: "BOKEH"}
    return {
        "n_tokens": int(m.n_tokens),
        "seq_id": int(m.seq_id),
        "mode": mode_map.get(int(m.mode), "INACTIVE"),
        "rope_delta": int(m.rope_delta),
        "pos_min": int(m.pos_min),
        "pos_max": int(m.pos_max),
        "wsig_dim": int(m.wsig_dim),
        "content_sha256": m.content_sha256.decode("ascii", errors="replace"),
    }


@dataclass
class HudSpan:
    label: str
    start: int
    end: int
    is_token_span: bool = False


@dataclass(frozen=True)
class Calibration:
    gaze_layer: int
    wsig_layer: int
    bokeh_delta: int


@dataclass(frozen=True)
class PackCalibration:
    pack_id: str
    model_sha256: str
    tau_gaze: float
    tau_delta_3_2: float
    tau_wpk_mounted: float
    tau_void: float
    ema_alpha: float
    hub_lambda: float


def load_pack_cal_toml(path: str | Path, *, lib_path: str | Path = DEFAULT_LIB_PATH) -> PackCalibration:
    lib = _bind_lib(Path(lib_path))
    raw = _CPackCal()
    st = lib.fovea_kv_load_pack_cal_toml(_cstr_bytes(path, "path"), ctypes.byref(raw))
    if st != FoveaKVStatus.OK:
        raise FoveaKVError(st, "Cannot load pack calibration TOML")
    return PackCalibration(
        pack_id=raw.pack_id.decode("utf-8"),
        model_sha256=raw.model_sha256.decode("ascii"),
        tau_gaze=float(raw.tau_gaze),
        tau_delta_3_2=float(raw.tau_delta_3_2),
        tau_wpk_mounted=float(raw.tau_wpk_mounted),
        tau_void=float(raw.tau_void),
        ema_alpha=float(raw.ema_alpha),
        hub_lambda=float(raw.hub_lambda),
    )


def save_pack_cal_toml(
    path: str | Path, cal: PackCalibration, *, lib_path: str | Path = DEFAULT_LIB_PATH
) -> None:
    lib = _bind_lib(Path(lib_path))
    pid_b = _cstr_bytes(cal.pack_id, "pack_id")
    sha_b = _cstr_bytes(cal.model_sha256, "model_sha256")
    if len(pid_b) >= FOVEA_KV_PACK_ID_MAX or len(sha_b) >= FOVEA_KV_SHA256_HEX_LEN:
        raise ValueError("pack_id or model_sha256 exceeds fixed buffer")
    raw = _CPackCal()
    raw.pack_id = pid_b
    raw.model_sha256 = sha_b
    raw.tau_gaze = float(cal.tau_gaze)
    raw.tau_delta_3_2 = float(cal.tau_delta_3_2)
    raw.tau_wpk_mounted = float(cal.tau_wpk_mounted)
    raw.tau_void = float(cal.tau_void)
    raw.ema_alpha = float(cal.ema_alpha)
    raw.hub_lambda = float(cal.hub_lambda)
    st = lib.fovea_kv_save_pack_cal_toml(_cstr_bytes(path, "path"), ctypes.byref(raw))
    if st != FoveaKVStatus.OK:
        raise FoveaKVError(st, "Cannot save pack calibration TOML")


class FoveaCompass:
    """In-process ctypes wrapper for the v2.4.0 Fovea W_PK Compass."""

    @staticmethod
    def _checked_dim(val: Any, name: str) -> int:
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"{name} must be an integer")
        return val

    def __init__(
        self,
        hidden_dim: int,
        proj_dim: int,
        max_landmarks: int,
        top_k: int = 8,
        *,
        lib_path: str | Path = DEFAULT_LIB_PATH,
    ) -> None:
        h_dim = self._checked_dim(hidden_dim, "hidden_dim")
        p_dim = self._checked_dim(proj_dim, "proj_dim")
        m_lm = self._checked_dim(max_landmarks, "max_landmarks")
        tk = self._checked_dim(top_k, "top_k")
        if h_dim < 2 or h_dim > 8192 or (h_dim & 1) != 0:
            raise ValueError("hidden_dim must be even and in [2, 8192]")
        if p_dim < 2 or p_dim > 512 or (p_dim & 1) != 0:
            raise ValueError("proj_dim must be even and in [2, 512]")
        if m_lm < 1 or m_lm > 65536:
            raise ValueError("max_landmarks must be in [1, 65536]")
        if tk != 8:
            raise ValueError("top_k must be 8")

        self._lib = _bind_lib(Path(lib_path))
        self._hidden_dim = h_dim
        self._proj_dim = p_dim
        self._max_landmarks = m_lm
        self._attached_to: Optional[weakref.ReferenceType["FoveaKVDirect"]] = None
        ptr = self._lib.fovea_kv_compass_create(h_dim, p_dim, m_lm, tk)
        if not ptr:
            msg = self._lib.fovea_kv_compass_last_error()
            raise FoveaKVError(-1, msg.decode("utf-8", errors="replace") if msg else "compass create failed")
        self._h = ctypes.c_void_p(ptr)

    @property
    def hidden_dim(self) -> int:
        return self._hidden_dim

    @property
    def proj_dim(self) -> int:
        return self._proj_dim

    @property
    def max_landmarks(self) -> int:
        return self._max_landmarks

    def _is_attached(self) -> bool:
        ref = getattr(self, "_attached_to", None)
        if ref is None:
            return False
        owner = ref()
        return owner is not None and bool(getattr(owner, "_h", None) and owner._h.value)

    def _check(self, rc: int) -> None:
        if rc != 0:
            msg = self._lib.fovea_kv_compass_last_error()
            raise FoveaKVError(rc, msg.decode("utf-8", errors="replace") if msg else "compass error")

    def __copy__(self) -> Any:
        raise TypeError("native handle cannot be copied")

    def __deepcopy__(self, memo: Any) -> Any:
        raise TypeError("native handle cannot be copied")

    def __enter__(self) -> "FoveaCompass":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._is_attached():
            raise FoveaKVError(
                FoveaKVStatus.ERR_INVALID_ARG,
                "Cannot close FoveaCompass while attached to an open FoveaKVDirect handle; call detach_compass() first",
            )
        self._attached_to = None
        if getattr(self, "_h", None) and self._h.value:
            self._lib.fovea_kv_compass_destroy(self._h)
            self._h = ctypes.c_void_p(0)

    def __del__(self) -> None:
        try:
            if not self._is_attached() and getattr(self, "_h", None) and self._h.value:
                self._lib.fovea_kv_compass_destroy(self._h)
                self._h = ctypes.c_void_p(0)
        except Exception:
            pass

    def abi_version(self) -> int:
        return int(self._lib.fovea_kv_compass_abi_version())

    def cuda_compiled(self) -> bool:
        return bool(self._lib.fovea_kv_compass_cuda_compiled())

    def load_wpk_f16(self, wpk_f16: Sequence[int], bias_f32: Optional[Sequence[float]] = None) -> None:
        if len(wpk_f16) != self.proj_dim * self.hidden_dim:
            raise ValueError("wpk_f16 length mismatch")
        w_arr = (ctypes.c_uint16 * len(wpk_f16))(*wpk_f16)
        if bias_f32 is not None:
            if len(bias_f32) != self.proj_dim:
                raise ValueError("bias_f32 length mismatch")
            b_arr = (ctypes.c_float * len(bias_f32))(*bias_f32)
            b_ptr = ctypes.cast(b_arr, ctypes.POINTER(ctypes.c_float))
        else:
            b_ptr = ctypes.POINTER(ctypes.c_float)()
        self._check(self._lib.fovea_kv_compass_load_wpk_f16(self._h, w_arr, b_ptr))

    def upload_landmarks_f16(
        self, l_unit_f16: Sequence[int], ids: Sequence[int], kinds: Sequence[int]
    ) -> None:
        n = len(ids)
        if n > self.max_landmarks or len(kinds) != n or len(l_unit_f16) != n * self.proj_dim:
            raise ValueError("landmark upload length mismatch")
        l_arr = (ctypes.c_uint16 * len(l_unit_f16))(*l_unit_f16) if n else None
        i_arr = (ctypes.c_uint32 * n)(*ids) if n else None
        k_arr = (ctypes.c_uint8 * n)(*kinds) if n else None
        self._check(self._lib.fovea_kv_compass_upload_landmarks_f16(self._h, n, l_arr, i_arr, k_arr))

    def update_slot_f16(self, slot: int, lm_id: int, kind: int, vec_unit_f16: Sequence[int]) -> None:
        if len(vec_unit_f16) != self.proj_dim:
            raise ValueError("vec_unit_f16 length mismatch")
        v_arr = (ctypes.c_uint16 * self.proj_dim)(*vec_unit_f16)
        self._check(self._lib.fovea_kv_compass_update_slot_f16(self._h, int(slot), int(lm_id), int(kind), v_arr))

    def set_ema(self, alpha: float) -> None:
        self._check(self._lib.fovea_kv_compass_set_ema(self._h, float(alpha)))

    def reset_ema(self) -> None:
        self._check(self._lib.fovea_kv_compass_reset_ema(self._h, None))

    def upload_hub_bias_f32(self, hub_bias: Sequence[float], lambda_hub: float) -> None:
        n = len(hub_bias)
        arr = (ctypes.c_float * n)(*hub_bias) if n else None
        self._check(self._lib.fovea_kv_compass_upload_hub_bias_f32(self._h, n, arr, float(lambda_hub)))

    def set_hub_lambda(self, lambda_hub: float) -> None:
        self._check(self._lib.fovea_kv_compass_set_hub_lambda(self._h, float(lambda_hub)))

    def eval_host(
        self, hidden_f32: Sequence[float], n_rows: int = 1, pool_mode: int = FOVEA_KV_COMPASS_POOL_LAST_ROW
    ) -> CompassHit:
        if n_rows <= 0 or len(hidden_f32) < n_rows * self.hidden_dim:
            raise ValueError("hidden_f32 shorter than n_rows * hidden_dim")
        arr = (ctypes.c_float * len(hidden_f32))(*hidden_f32)
        hit = CompassHit()
        self._check(self._lib.fovea_kv_compass_eval_host(self._h, arr, int(n_rows), int(pool_mode), ctypes.byref(hit)))
        return hit

    def copy_last_z(self) -> List[float]:
        arr = (ctypes.c_float * self.proj_dim)()
        self._check(self._lib.fovea_kv_compass_copy_last_z_f32(self._h, arr))
        return [float(arr[i]) for i in range(self.proj_dim)]


def load_profile(
    path: str | Path, *, model_path: Optional[str | Path] = None,
    strict_hash: bool = False, lib_path: str | Path = DEFAULT_LIB_PATH,
) -> Calibration:
    """Validate a calibration. Strict mode requires the original model path."""
    lib = _bind_lib(Path(lib_path))
    lib.fovea_kv_load_profile.argtypes = [
        ctypes.c_char_p, ctypes.c_bool, ctypes.POINTER(_CConfig), ctypes.POINTER(ctypes.c_int32)
    ]
    lib.fovea_kv_load_profile.restype = ctypes.c_int
    cfg = _CConfig()
    if model_path is not None:
        cfg.model_path = _cstr_bytes(model_path, "model_path")
    delta = ctypes.c_int32()
    status = lib.fovea_kv_load_profile(
        _cstr_bytes(path, "profile"), strict_hash, ctypes.byref(cfg), ctypes.byref(delta)
    )
    if status != FoveaKVStatus.OK:
        raise FoveaKVError(status, "Cannot load calibration profile")
    return Calibration(cfg.gaze_layer, cfg.wsig_layer, delta.value)


class FoveaKVDirect:
    """In-process ctypes wrapper directly over libfovea_kv.so (zero JSON/IPC overhead)."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        eplh_path: Optional[str | Path] = None,
        n_ctx: int = 4096,
        band0_sink_cap: int = 256,
        band1_pool_cap: int = 2048,
        band1_max_slots: int = 14,
        band2_ring_cap: int = 1024,
        n_ubatch: int = 256,
        ngl: int = 0,
        threads: int = 8,
        gaze_layer: int = -1,
        wsig_layer: int = -1,
        auto_evict_lru: bool = False,
        enable_taps: bool = True,
        lib_path: str | Path = DEFAULT_LIB_PATH,
        profile: Optional[str | Path] = None,
        strict_hash: bool = False,
        backend: Optional[BackendV1] = None,
        backend_ctx: Optional[ctypes.c_void_p] = None,
    ) -> None:
        self._lib = _bind_lib(Path(lib_path))
        self._h = ctypes.c_void_p(0)

        cfg = _CConfig()
        self._lib.fovea_kv_config_default(ctypes.byref(cfg))
        m_b = _cstr_bytes(model_path, "model_path")
        e_b = _cstr_bytes(eplh_path, "eplh_path") if eplh_path else None
        cfg.model_path = m_b
        cfg.eplh_path = e_b
        cfg.n_ctx = int(n_ctx)
        cfg.band0_sink_cap = int(band0_sink_cap)
        cfg.band1_pool_cap = int(band1_pool_cap)
        cfg.band1_max_slots = int(band1_max_slots)
        cfg.band2_ring_cap = int(band2_ring_cap)
        cfg.n_ubatch = int(n_ubatch)
        cfg.ngl = int(ngl)
        cfg.threads = int(threads)
        self.bokeh_delta = 0
        if profile is not None:
            optics = load_profile(profile, model_path=model_path, strict_hash=strict_hash, lib_path=lib_path)
            gaze_layer, wsig_layer = optics.gaze_layer, optics.wsig_layer
            self.bokeh_delta = optics.bokeh_delta
        cfg.gaze_layer = int(gaze_layer)
        cfg.wsig_layer = int(wsig_layer)
        cfg.auto_evict_lru = bool(auto_evict_lru)
        cfg.enable_taps = bool(enable_taps)

        err_buf = ctypes.create_string_buffer(512)
        self._backend = backend
        self._backend_ctx = backend_ctx
        if backend is not None:
            self._check(self._lib.fovea_kv_create_with_backend(ctypes.byref(backend), backend_ctx, ctypes.byref(cfg), ctypes.byref(self._h)))
            return
        st = self._lib.fovea_kv_open(ctypes.byref(cfg), ctypes.byref(self._h), err_buf, len(err_buf))
        if st != FoveaKVStatus.OK or not self._h.value:
            raise FoveaKVError(st, err_buf.value.decode("utf-8", errors="replace"))

    def backend_name(self) -> str:
        return self._lib.fovea_kv_backend_name(self._h).decode()

    def backend_caps(self) -> int:
        return self._lib.fovea_kv_backend_caps(self._h)

    def pool_set_beta(self, page_id: str, beta: float) -> None:
        self._check(self._lib.fovea_kv_pool_set_beta(self._h, _cstr_bytes(page_id), beta))

    def pool_page_bytes(self, page_id: str) -> int:
        size = ctypes.c_size_t()
        self._check(self._lib.fovea_kv_pool_page_bytes(self._h, _cstr_bytes(page_id), ctypes.byref(size)))
        return size.value

    def set_backend_layers(self, gaze: int, wsig: int) -> None:
        self._check(self._lib.fovea_kv_set_backend_layers(self._h, gaze, wsig))

    def set_backend_loops(self, k: int) -> None:
        self._check(self._lib.fovea_kv_set_backend_loops(self._h, k))

    def forward_tokens(self, ids: Sequence[int], k: int = 1) -> None:
        buf = (ctypes.c_int32 * len(ids))(*ids)
        self._check(self._lib.fovea_kv_forward_tokens(self._h, buf, len(ids), k))

    def page_gaze(self, page_id: str, layer: int) -> float:
        mass = ctypes.c_float()
        self._check(self._lib.fovea_kv_page_gaze(self._h, _cstr_bytes(page_id), layer, ctypes.byref(mass)))
        return mass.value

    def query_wsig(self, ids: Sequence[int]) -> List[float]:
        buf = (ctypes.c_int32 * len(ids))(*ids)
        out = (ctypes.c_float * self.model_info()["n_embd"])()
        self._check(self._lib.fovea_kv_query_wsig(self._h, buf, len(ids), out, len(out)))
        return list(out)

    def read_wsig(self, ids: Sequence[int], layer: int, early_abort: bool = False, k: int = 1) -> List[float]:
        buf = (ctypes.c_int32 * len(ids))(*ids)
        out = (ctypes.c_float * self.model_info()["n_embd"])()
        self._check(self._lib.fovea_kv_read_wsig(self._h, buf, len(ids), layer, early_abort, k, out, len(out)))
        return list(out)

    def set_clock_policy(
        self, mode: ClockMode | int, total_loops: int, cond_k: int, land_at_loop: int = 0
    ) -> None:
        pol = _CClockPolicy(int(mode), int(total_loops), int(cond_k), int(land_at_loop))
        self._check(self._lib.fovea_kv_set_clock_policy(self._h, ctypes.byref(pol)))

    def read_loop_gaze(self, loop_idx: int) -> Dict[str, Any]:
        out = _CLoopGaze()
        self._check(self._lib.fovea_kv_read_loop_gaze(self._h, int(loop_idx), ctypes.byref(out)))
        return {
            "loop_idx": int(out.loop_idx),
            "band1_mass": float(out.band1_mass),
            "delta_3_1_lag2": float(out.delta_3_1_lag2),
            "delta_3_2": float(out.delta_3_2),
            "p1_top_prob": float(out.p1_top_prob),
            "valid": bool(out.valid),
        }

    def attach_compass(
        self,
        compass: FoveaCompass,
        tap_layer: int,
        pool_mode: int = FOVEA_KV_COMPASS_POOL_LAST_ROW,
        sync_mode: int = FOVEA_KV_COMPASS_SYNC_IMMEDIATE,
    ) -> None:
        if not getattr(compass, "_h", None) or not compass._h.value:
            raise FoveaKVError(FoveaKVStatus.ERR_INVALID_ARG, "Cannot attach a closed FoveaCompass")
        prev = getattr(self, "_compass", None)
        if compass._is_attached() and compass is not prev:
            raise FoveaKVError(
                FoveaKVStatus.ERR_INVALID_ARG,
                "FoveaCompass is already attached to another open FoveaKVDirect handle",
            )
        # Keep `prev` alive and untouched until native commit succeeds.
        self._check(
            self._lib.fovea_kv_attach_compass(self._h, compass._h, int(tap_layer), int(pool_mode), int(sync_mode))
        )
        if prev is not None and prev is not compass:
            prev._attached_to = None
        self._compass = compass
        compass._attached_to = weakref.ref(self)

    def detach_compass(self) -> None:
        prev = getattr(self, "_compass", None)
        self._check(self._lib.fovea_kv_detach_compass(self._h))
        if prev is not None:
            prev._attached_to = None
        self._compass = None

    def last_compass_hit(self) -> CompassHit:
        hit = CompassHit()
        self._check(self._lib.fovea_kv_last_compass_hit(self._h, ctypes.byref(hit)))
        return hit

    def _check(self, st: int) -> None:
        if st != FoveaKVStatus.OK:
            msg_b = self._lib.fovea_kv_last_error(self._h)
            msg = msg_b.decode("utf-8", errors="replace") if msg_b else "error"
            raise FoveaKVError(st, msg)

    def __copy__(self) -> Any:
        raise TypeError("native handle cannot be copied")

    def __deepcopy__(self, memo: Any) -> Any:
        raise TypeError("native handle cannot be copied")

    def __enter__(self) -> "FoveaKVDirect":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        prev = getattr(self, "_compass", None)
        if getattr(self, "_h", None) and self._h.value:
            if prev is not None:
                try:
                    self._lib.fovea_kv_detach_compass(self._h)
                except Exception:
                    pass
                prev._attached_to = None
            self._lib.fovea_kv_close(self._h)
            self._h = ctypes.c_void_p(0)
        elif prev is not None:
            prev._attached_to = None
        self._compass = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def abi_version(self) -> int:
        return int(self._lib.fovea_kv_abi_version())

    def swa_info(self) -> int:
        window = ctypes.c_uint32()
        self._check(self._lib.fovea_kv_swa_info(self._h, ctypes.byref(window)))
        return window.value

    def arch_info(self) -> Dict[str, Any]:
        a = _CArchInfo()
        self._check(self._lib.fovea_kv_arch_info(self._h, ctypes.byref(a)))
        return {
            "arch_kind": ArchKind(a.arch_kind),
            "n_layer": a.n_layer,
            "n_global_attn_layers": a.n_global_attn_layers,
            "is_hybrid": a.is_hybrid,
            "is_nope": a.is_nope,
            "rope_bokeh_supported": a.rope_bokeh_supported,
            "kv_bytes_per_token": a.kv_bytes_per_token,
            "global_attn_layers": [i for i in range(a.n_layer)
                                   if a.global_attn_mask[i // 64] & (1 << (i % 64))],
        }

    def model_info(self) -> Dict[str, Any]:
        mi = _CModelInfo()
        self._check(self._lib.fovea_kv_model_info(self._h, ctypes.byref(mi)))
        return {
            "abi_version": self.abi_version(),
            "n_layer": int(mi.n_layer),
            "n_embd": int(mi.n_embd),
            "n_head": int(mi.n_head),
            "n_head_kv": int(mi.n_head_kv),
            "vocab_size": int(mi.vocab_size),
            "resolved_gaze_layer": int(mi.resolved_gaze_layer),
            "resolved_wsig_layer": int(mi.resolved_wsig_layer),
            "model_load_count": int(mi.model_load_count),
            "memory_can_shift": bool(mi.memory_can_shift),
            "open_nvidia_fds": int(mi.open_nvidia_fds),
        }

    def set_sinks_text(self, text: str) -> int:
        nt = ctypes.c_uint32(0)
        self._check(self._lib.fovea_kv_set_sinks_text(self._h, _cstr_bytes(text, "text"), ctypes.byref(nt)))
        return int(nt.value)

    def set_hud(self, text: str, spans: Sequence[HudSpan] = ()) -> int:
        nt = ctypes.c_uint32(0)
        txt_b = _cstr_bytes(text, "text")
        if spans:
            arr_t = _CSpan * len(spans)
            c_spans = arr_t()
            keep_bytes: List[bytes] = []
            for i, sp in enumerate(spans):
                lb = _cstr_bytes(sp.label, "span.label")
                keep_bytes.append(lb)
                c_spans[i].label = lb
                c_spans[i].start = int(sp.start)
                c_spans[i].end = int(sp.end)
                c_spans[i].is_token_span = bool(sp.is_token_span)
            ptr = ctypes.cast(c_spans, ctypes.POINTER(_CSpan))
        else:
            ptr = ctypes.POINTER(_CSpan)()
        self._check(self._lib.fovea_kv_set_hud(self._h, txt_b, ptr, len(spans), ctypes.byref(nt)))
        return int(nt.value)

    def pool_encode_page(self, page_id: str, text: str) -> Dict[str, Any]:
        meta = _CPageMeta()
        self._check(
            self._lib.fovea_kv_pool_encode_page(
                self._h, _cstr_bytes(page_id, "page_id"), _cstr_bytes(text, "text"), ctypes.byref(meta)
            )
        )
        return _meta_to_dict(meta)

    def pool_get_wsig(self, page_id: str) -> List[float]:
        dim = ctypes.c_size_t(0)
        pid_b = _cstr_bytes(page_id, "page_id")
        self._check(
            self._lib.fovea_kv_pool_get_wsig(self._h, pid_b, ctypes.POINTER(ctypes.c_float)(), 0, ctypes.byref(dim))
        )
        buf = (ctypes.c_float * dim.value)()
        self._check(self._lib.fovea_kv_pool_get_wsig(self._h, pid_b, buf, dim.value, ctypes.byref(dim)))
        return [float(buf[i]) for i in range(dim.value)]

    def pool_get_page_meta(self, page_id: str) -> Dict[str, Any]:
        meta = _CPageMeta()
        self._check(self._lib.fovea_kv_pool_get_page_meta(self._h, _cstr_bytes(page_id, "page_id"), ctypes.byref(meta)))
        return _meta_to_dict(meta)

    def pool_set_state(self, page_id: str, mode: PageMode | str, rope_delta: int = 0) -> Dict[str, Any]:
        if isinstance(mode, str):
            mode_val = PageMode[mode.upper()]
        else:
            mode_val = PageMode(mode)
        self._check(
            self._lib.fovea_kv_pool_set_state(self._h, _cstr_bytes(page_id, "page_id"), int(mode_val), int(rope_delta))
        )
        return self.pool_get_page_meta(page_id)

    def pool_save_ckvp(self, page_id: str, path: str | Path) -> None:
        self._check(
            self._lib.fovea_kv_pool_save_ckvp(self._h, _cstr_bytes(page_id, "page_id"), _cstr_bytes(path, "path"))
        )

    def pool_load_ckvp(self, page_id: str, path: str | Path) -> Dict[str, Any]:
        meta = _CPageMeta()
        self._check(
            self._lib.fovea_kv_pool_load_ckvp(
                self._h, _cstr_bytes(page_id, "page_id"), _cstr_bytes(path, "path"), ctypes.byref(meta)
            )
        )
        return _meta_to_dict(meta)

    @staticmethod
    def encode_ckvp_isolated(
        model_path: str | Path,
        text: str,
        out_path: str | Path,
        *,
        wsig_layer: int = -1,
        threads: int = 8,
        lib_path: str | Path = DEFAULT_LIB_PATH,
    ) -> Dict[str, Any]:
        lib = _bind_lib(Path(lib_path))
        meta = _CPageMeta()
        err_buf = ctypes.create_string_buffer(512)
        st = lib.fovea_kv_encode_ckvp_isolated(
            _cstr_bytes(model_path, "model_path"),
            _cstr_bytes(text, "text"),
            _cstr_bytes(out_path, "out_path"),
            int(wsig_layer),
            int(threads),
            ctypes.byref(meta),
            err_buf,
            len(err_buf),
        )
        if st != FoveaKVStatus.OK:
            raise FoveaKVError(st, err_buf.value.decode("utf-8", errors="replace"))
        return _meta_to_dict(meta)

    def pool_evict(self, page_id: str) -> None:
        self._check(self._lib.fovea_kv_pool_evict(self._h, _cstr_bytes(page_id, "page_id")))

    def pool_clear(self) -> None:
        self._check(self._lib.fovea_kv_pool_clear(self._h))

    def pool_stats(self) -> Dict[str, Any]:
        s = _CStats()
        self._check(self._lib.fovea_kv_pool_stats(self._h, ctypes.byref(s)))
        return {
            "kv_active": int(s.kv_active),
            "logical_pos": int(s.logical_pos),
            "band0_tokens": int(s.band0_tokens),
            "band1_mounted_tokens": int(s.band1_mounted_tokens),
            "band1_pinned_tokens": int(s.band1_pinned_tokens),
            "band1_pool_cap": int(s.band1_pool_cap),
            "hud_tokens": int(s.hud_tokens),
            "band2_tokens": int(s.band2_tokens),
            "slots_used": int(s.slots_used),
            "slots_max": int(s.slots_max),
            "evictions_total": int(s.evictions_total),
            "last_mount_us": float(s.last_mount_us),
        }

    def stream_begin(self, prompt: str) -> int:
        kva = ctypes.c_uint32(0)
        self._check(self._lib.fovea_kv_stream_begin(self._h, _cstr_bytes(prompt, "prompt"), ctypes.byref(kva)))
        return int(kva.value)

    def stream_append(self, text: str) -> Tuple[int, int]:
        nt = ctypes.c_uint32(0)
        kva = ctypes.c_uint32(0)
        self._check(
            self._lib.fovea_kv_stream_append(self._h, _cstr_bytes(text, "text"), ctypes.byref(nt), ctypes.byref(kva))
        )
        return int(nt.value), int(kva.value)

    def stream_generate(
        self,
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 1337,
        stop_seqs: Sequence[str] = (),
        capture_gaze: bool = True,
        capture_wsig: bool = True,
        capture_eplh: bool = True,
        force_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        gc = _CGenCfg()
        self._lib.fovea_kv_gen_cfg_default(ctypes.byref(gc))
        gc.max_tokens = int(max_tokens)
        gc.temperature = float(temperature)
        gc.top_p = float(top_p)
        gc.seed = int(seed)
        gc.capture_gaze = bool(capture_gaze)
        gc.capture_wsig = bool(capture_wsig)
        gc.capture_eplh = bool(capture_eplh)

        ft_b = _cstr_bytes(force_text, "force_text") if force_text else None
        gc.force_text = ft_b
        stop_bs = [_cstr_bytes(s, "stop_seqs") for s in stop_seqs]
        if stop_bs:
            arr = (ctypes.c_char_p * len(stop_bs))(*stop_bs)
            gc.stop_seqs = ctypes.cast(arr, ctypes.POINTER(ctypes.c_char_p))
            gc.n_stop_seqs = len(stop_bs)
        else:
            gc.stop_seqs = ctypes.POINTER(ctypes.c_char_p)()
            gc.n_stop_seqs = 0

        res = _CGenResult()
        st = self._lib.fovea_kv_stream_generate(self._h, ctypes.byref(gc), ctypes.byref(res))
        if st != FoveaKVStatus.OK:
            self._check(st)
        try:
            sr_map = {0: "MAX_TOKENS", 1: "EOG", 2: "STOP_SEQ", 3: "RING_LIMIT"}
            hud_gaze = [
                {
                    "label": res.hud_gaze[i].label.decode("utf-8", errors="replace") if res.hud_gaze[i].label else "",
                    "raw_mass": float(res.hud_gaze[i].raw_mass),
                    "norm_mass": float(res.hud_gaze[i].norm_mass),
                    "n_tokens": int(res.hud_gaze[i].n_tokens),
                }
                for i in range(int(res.n_hud_gaze))
            ]
            page_gaze = [
                {
                    "label": res.page_gaze[i].label.decode("utf-8", errors="replace") if res.page_gaze[i].label else "",
                    "raw_mass": float(res.page_gaze[i].raw_mass),
                    "norm_mass": float(res.page_gaze[i].norm_mass),
                    "n_tokens": int(res.page_gaze[i].n_tokens),
                }
                for i in range(int(res.n_page_gaze))
            ]
            wsig = [float(res.query_wsig[i]) for i in range(int(res.query_wsig_dim))]
            return {
                "text": res.text.decode("utf-8", errors="replace") if res.text else "",
                "n_tokens": int(res.n_tokens),
                "token_ids": [int(res.token_ids[i]) for i in range(int(res.n_tokens))],
                "stop_reason": sr_map.get(int(res.stop_reason), "MAX_TOKENS"),
                "matched_stop": res.matched_stop.decode("utf-8", errors="replace") if res.matched_stop else None,
                "kv_active": int(res.kv_active),
                "logical_pos": int(res.logical_pos),
                "hud_gaze": hud_gaze,
                "page_gaze": page_gaze,
                "gaze_mass_sum": float(res.gaze_mass_sum),
                "gaze_max_head_err": float(res.gaze_max_head_err),
                "gaze_pad_mass": float(res.gaze_pad_mass),
                "query_wsig": wsig,
                "query_wsig_dim": int(res.query_wsig_dim),
                "eplh": {
                    "top1_prob": float(res.eplh.top1_prob),
                    "top2_margin": float(res.eplh.top2_margin),
                    "valid": bool(res.eplh.valid),
                    "p_gap": float(res.eplh.p_gap),
                    "p_lock": float(res.eplh.p_lock),
                    "p_epi": float(res.eplh.p_epi),
                    "p_skill": float(res.eplh.p_skill),
                    "p_none": float(res.eplh.p_none),
                    "full_vocab_entropy": float(res.eplh.full_vocab_entropy),
                },
                "elapsed_ms": float(res.elapsed_ms),
            }
        finally:
            self._lib.fovea_kv_gen_result_free(ctypes.byref(res))

    def stream_evict_ring(self, drop_n_tokens: int) -> Tuple[int, int]:
        dropped = ctypes.c_uint32(0)
        kva = ctypes.c_uint32(0)
        self._check(
            self._lib.fovea_kv_stream_evict_ring(self._h, int(drop_n_tokens), ctypes.byref(dropped), ctypes.byref(kva))
        )
        return int(dropped.value), int(kva.value)

    def stream_reset(self) -> None:
        self._check(self._lib.fovea_kv_stream_reset(self._h))

    def lora_register(self, slot_id: int, gguf_path: str | Path, min_layer: int = 24) -> None:
        self._check(
            self._lib.fovea_kv_lora_register(self._h, int(slot_id), _cstr_bytes(gguf_path, "gguf_path"), int(min_layer))
        )

    def lora_set_active(self, slot_id: int, scale: float) -> None:
        self._check(self._lib.fovea_kv_lora_set_active(self._h, int(slot_id), float(scale)))

    def tokenize(self, text: str, add_special: bool = False) -> List[int]:
        n = ctypes.c_size_t(0)
        tb = _cstr_bytes(text, "text")
        self._check(
            self._lib.fovea_kv_tokenize(self._h, tb, bool(add_special), ctypes.POINTER(ctypes.c_int32)(), 0, ctypes.byref(n))
        )
        buf = (ctypes.c_int32 * n.value)()
        self._check(self._lib.fovea_kv_tokenize(self._h, tb, bool(add_special), buf, n.value, ctypes.byref(n)))
        return [int(buf[i]) for i in range(n.value)]

    def detokenize(self, ids: Sequence[int]) -> str:
        n_len = ctypes.c_size_t(0)
        arr = (ctypes.c_int32 * len(ids))(*[int(x) for x in ids])
        ptr = ctypes.cast(arr, ctypes.POINTER(ctypes.c_int32)) if ids else ctypes.POINTER(ctypes.c_int32)()
        self._check(self._lib.fovea_kv_detokenize(self._h, ptr, len(ids), None, 0, ctypes.byref(n_len)))
        buf = ctypes.create_string_buffer(n_len.value + 1)
        self._check(self._lib.fovea_kv_detokenize(self._h, ptr, len(ids), buf, len(buf), ctypes.byref(n_len)))
        return buf.raw[: n_len.value].decode("utf-8", errors="replace")

    def get_logits(self) -> List[float]:
        n = ctypes.c_size_t(0)
        self._check(self._lib.fovea_kv_get_logits(self._h, ctypes.POINTER(ctypes.c_float)(), 0, ctypes.byref(n)))
        buf = (ctypes.c_float * n.value)()
        self._check(self._lib.fovea_kv_get_logits(self._h, buf, n.value, ctypes.byref(n)))
        return [float(buf[i]) for i in range(n.value)]


class FoveaKVDaemon:
    """Subprocess JSON-RPC stdio client over build/fovea-kv-daemon."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        eplh_path: Optional[str | Path] = None,
        n_ctx: int = 4096,
        band0_sink_cap: int = 256,
        band1_pool_cap: int = 2048,
        band1_max_slots: int = 14,
        band2_ring_cap: int = 1024,
        n_ubatch: int = 256,
        ngl: int = 0,
        threads: int = 8,
        gaze_layer: int = -1,
        wsig_layer: int = -1,
        auto_evict_lru: bool = False,
        profile: Optional[str | Path] = None,
        daemon_path: str | Path = DEFAULT_DAEMON_PATH,
    ) -> None:
        cmd = [
            str(daemon_path),
            "--model", str(model_path),
            "--n-ctx", str(int(n_ctx)),
            "--band0-cap", str(int(band0_sink_cap)),
            "--band1-cap", str(int(band1_pool_cap)),
            "--band1-slots", str(int(band1_max_slots)),
            "--band2-cap", str(int(band2_ring_cap)),
            "--n-ubatch", str(int(n_ubatch)),
            "--ngl", str(int(ngl)),
            "--threads", str(int(threads)),
            "--gaze-layer", str(int(gaze_layer)),
            "--wsig-layer", str(int(wsig_layer)),
        ]
        if profile is not None:
            cmd.extend(["--profile", str(profile)])
        if eplh_path:
            cmd.extend(["--eplh", str(eplh_path)])
        if auto_evict_lru:
            cmd.append("--auto-evict-lru")

        env = dict(os.environ)
        if int(ngl) == 0:
            env["CUDA_VISIBLE_DEVICES"] = ""

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
        )
        try:
            ready = self._readline()
        except Exception:
            self.close()
            raise
        if not ready.get("ok") or ready.get("event") != "ready":
            self.close()
            raise FoveaKVError(FoveaKVStatus.ERR_INTERNAL, f"daemon failed ready handshake: {ready}")
        self.ready_info: Dict[str, Any] = ready

    def _readline(self) -> Dict[str, Any]:
        if not self._proc or not self._proc.stdout:
            raise FoveaKVError(FoveaKVStatus.ERR_NOT_INITIALIZED, "daemon closed")
        line = self._proc.stdout.readline()
        if not line:
            stderr_txt = self._proc.stderr.read() if self._proc.stderr else ""
            raise FoveaKVError(FoveaKVStatus.ERR_IO, f"daemon EOF: {stderr_txt.strip()}")

        def _reject(val: str) -> Any:
            raise ValueError(f"Non-finite JSON constant: {val}")

        return json.loads(line, parse_constant=_reject)

    def _rpc(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self._proc or not self._proc.stdin:
            raise FoveaKVError(FoveaKVStatus.ERR_NOT_INITIALIZED, "daemon closed")
        self._proc.stdin.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
        self._proc.stdin.flush()
        resp = self._readline()
        if not resp.get("ok"):
            status_name = str(resp.get("status", "INTERNAL"))
            st_code = getattr(FoveaKVStatus, f"ERR_{status_name}", FoveaKVStatus.ERR_INTERNAL)
            raise FoveaKVError(int(st_code), str(resp.get("error", "unknown daemon error")))
        return resp

    def __enter__(self) -> "FoveaKVDaemon":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin:
                proc.stdin.write('{"cmd":"shutdown"}\n')
                proc.stdin.flush()
                proc.wait(timeout=10.0)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=5.0)
            except Exception:
                pass
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream:
                    try:
                        stream.close()
                    except Exception:
                        pass
            self._proc = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def load_profile(self, path: str | Path, strict_hash: bool = True) -> int:
        return int(self._rpc({"cmd": "load_profile", "path": str(path), "strict_hash": strict_hash})["bokeh_delta"])

    def arch_info(self) -> Dict[str, Any]:
        return self._rpc({"cmd": "arch_info"})

    def swa_info(self) -> int:
        return int(self._rpc({"cmd": "swa_info"})["window"])

    def pool_get_page_meta(self, page_id: str) -> Dict[str, Any]:
        return self._rpc({"cmd": "pool_get_page_meta", "page_id": _check_no_nul(page_id, "page_id")})

    def get_logits(self) -> List[float]:
        return self._rpc({"cmd": "get_logits"})["logits"]

    def model_info(self) -> Dict[str, Any]:
        return self._rpc({"cmd": "model_info"})

    def set_sinks_text(self, text: str) -> int:
        return int(self._rpc({"cmd": "set_sinks_text", "text": _check_no_nul(text, "text")})["n_tokens"])

    def set_hud(self, text: str, spans: Sequence[HudSpan] = ()) -> int:
        sp_json = [
            {
                "label": _check_no_nul(sp.label, "span.label"),
                "start": int(sp.start),
                "end": int(sp.end),
                "is_token_span": bool(sp.is_token_span),
            }
            for sp in spans
        ]
        return int(self._rpc({"cmd": "set_hud", "text": _check_no_nul(text, "text"), "spans": sp_json})["n_tokens"])

    def pool_encode_page(self, page_id: str, text: str) -> Dict[str, Any]:
        return self._rpc(
            {"cmd": "pool_encode_page", "page_id": _check_no_nul(page_id, "page_id"), "text": _check_no_nul(text, "text")}
        )

    def pool_get_wsig(self, page_id: str) -> List[float]:
        return [float(x) for x in self._rpc({"cmd": "pool_get_wsig", "page_id": _check_no_nul(page_id, "page_id")})["wsig"]]

    def pool_set_state(self, page_id: str, mode: PageMode | str, rope_delta: int = 0) -> Dict[str, Any]:
        mstr = mode.upper() if isinstance(mode, str) else PageMode(mode).name
        return self._rpc(
            {"cmd": "pool_set_state", "page_id": _check_no_nul(page_id, "page_id"), "mode": mstr, "rope_delta": int(rope_delta)}
        )

    def pool_save_ckvp(self, page_id: str, path: str | Path) -> None:
        self._rpc({"cmd": "pool_save_ckvp", "page_id": _check_no_nul(page_id, "page_id"), "path": _check_no_nul(path, "path")})

    def pool_load_ckvp(self, page_id: str, path: str | Path) -> Dict[str, Any]:
        return self._rpc(
            {"cmd": "pool_load_ckvp", "page_id": _check_no_nul(page_id, "page_id"), "path": _check_no_nul(path, "path")}
        )

    def pool_evict(self, page_id: str) -> None:
        self._rpc({"cmd": "pool_evict", "page_id": _check_no_nul(page_id, "page_id")})

    def pool_clear(self) -> None:
        self._rpc({"cmd": "pool_clear"})

    def pool_stats(self) -> Dict[str, Any]:
        return self._rpc({"cmd": "pool_stats"})

    def stream_begin(self, prompt: str) -> int:
        return int(self._rpc({"cmd": "stream_begin", "prompt": _check_no_nul(prompt, "prompt")})["kv_active"])

    def stream_append(self, text: str) -> Tuple[int, int]:
        r = self._rpc({"cmd": "stream_append", "text": _check_no_nul(text, "text")})
        return int(r["n_tokens"]), int(r["kv_active"])

    def stream_generate(
        self,
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 1337,
        stop_seqs: Sequence[str] = (),
        capture_gaze: bool = True,
        capture_wsig: bool = True,
        capture_eplh: bool = True,
        force_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        req: Dict[str, Any] = {
            "cmd": "stream_generate",
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "seed": int(seed),
            "stop_seqs": [_check_no_nul(s, "stop_seqs") for s in stop_seqs],
            "capture_gaze": bool(capture_gaze),
            "capture_wsig": bool(capture_wsig),
            "capture_eplh": bool(capture_eplh),
        }
        if force_text:
            req["force_text"] = _check_no_nul(force_text, "force_text")
        return self._rpc(req)

    def stream_evict_ring(self, drop_n_tokens: int) -> Tuple[int, int]:
        r = self._rpc({"cmd": "stream_evict_ring", "drop_n_tokens": int(drop_n_tokens)})
        return int(r["dropped"]), int(r["kv_active"])

    def stream_reset(self) -> None:
        self._rpc({"cmd": "stream_reset"})

    def lora_register(self, slot_id: int, gguf_path: str | Path, min_layer: int = 24) -> None:
        self._rpc(
            {"cmd": "lora_register", "slot_id": int(slot_id), "gguf_path": _check_no_nul(gguf_path, "gguf_path"), "min_layer": int(min_layer)}
        )

    def lora_set_active(self, slot_id: int, scale: float) -> None:
        self._rpc({"cmd": "lora_set_active", "slot_id": int(slot_id), "scale": float(scale)})

    def tokenize(self, text: str, add_special: bool = False) -> List[int]:
        return [
            int(x)
            for x in self._rpc({"cmd": "tokenize", "text": _check_no_nul(text, "text"), "add_special": bool(add_special)})["ids"]
        ]

    def detokenize(self, ids: Sequence[int]) -> str:
        return str(self._rpc({"cmd": "detokenize", "ids": [int(x) for x in ids]})["text"])
