"""Exercise a calibrated interleaved-cache model through the release C ABI."""
import argparse
import json
import tempfile
from pathlib import Path

from fovea_kv import FoveaKVDirect, FoveaKVError, FoveaKVStatus, PageMode, load_profile


def require(value, message):
    if not value:
        raise RuntimeError(message)


def rejects(operation):
    try:
        operation()
    except FoveaKVError as exc:
        require(exc.status == FoveaKVStatus.ERR_INVALID_ARG, str(exc))
        return
    raise RuntimeError("unsafe operation succeeded")


def run(model, profile, ngl=0, taps=True):
    with FoveaKVDirect(model, profile=profile, strict_hash=True, n_ctx=4608,
                       band2_ring_cap=0, band1_max_slots=4, threads=4, ngl=ngl, enable_taps=taps) as h:
        window = h.swa_info()
        require(window == 4096, "wrong Gemma window")
        require(bool(h.model_info()["open_nvidia_fds"]) == bool(ngl), "device isolation")
        arch = h.arch_info()
        require(arch["global_attn_layers"] == list(range(1, 26, 2)), "global mask")
        require(arch["kv_bytes_per_token"] == 106496, "full-layer payload")
        require(h._lib.fovea_kv_arch_info(h._h, None) == FoveaKVStatus.ERR_INVALID_ARG and
                b"non-null" in h._lib.fovea_kv_last_error(h._h), "missing API error")
        h.pool_encode_page("entry", "The value is red.")
        h.pool_set_state("entry", PageMode.SHARP)
        h.stream_begin("What is the value?")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.ckvp"
            h.pool_save_ckvp("entry", path)
            h.stream_reset()
            h.pool_clear()
            h.pool_load_ckvp("entry", path)
            h.pool_set_state("entry", PageMode.SHARP)
        h.stream_begin("What is the value?")
        long_text = " a" * (window + 1)
        require(len(h.tokenize(long_text)) > window, "invalid overflow fixture")
        before = h.pool_stats()
        rejects(lambda: h.stream_begin(long_text))
        rejects(lambda: h.stream_append(long_text))
        rejects(lambda: h.stream_generate(max_tokens=window))
        rejects(lambda: h.pool_set_state("entry", PageMode.BOKEH, 17))
        require(h.pool_stats() == before, "overflow mutated stream")
        h.stream_append(" Answer")
        h.stream_reset()
        if h.bokeh_delta:
            h.pool_set_state("entry", PageMode.BOKEH, h.bokeh_delta)
            for index in range(window // h.bokeh_delta):
                page = str(index)
                h.pool_encode_page(page, "More text.")
                if (index + 2) * h.bokeh_delta >= window:
                    rejects(lambda: h.pool_set_state(page, PageMode.BOKEH, h.bokeh_delta))
                    require(h.pool_get_page_meta(page)["mode"] == "INACTIVE", "mount rollback")
                    break
                h.pool_set_state(page, PageMode.BOKEH, h.bokeh_delta)
        h.stream_begin("Fresh query")
        require(h.stream_generate(max_tokens=1)["gaze_max_head_err"] <= 1e-6, "gaze")
    data = json.loads(Path(profile).read_text())
    with tempfile.TemporaryDirectory() as folder:
        candidate = Path(folder) / "candidate.json"
        if data["bokeh_supported"]:
            candidate.write_text(json.dumps(dict(data, bokeh16_continuation_error=1.0)))
            try:
                load_profile(candidate, model_path=model, strict_hash=True)
            except FoveaKVError as exc:
                require(exc.status == FoveaKVStatus.ERR_CORRUPT, str(exc))
            else:
                raise RuntimeError("accepted positive optics with failed continuation parity")
        data.update(bokeh_supported=False, bokeh_mode="nope_paginate",
                    bokeh_delta=0, recommended_bokeh_delta=0, bokeh_sweep=[])
        candidate.write_text(json.dumps(data))
        with FoveaKVDirect(model, profile=candidate, strict_hash=True, threads=4,
                           ngl=ngl, enable_taps=taps) as sharp:
            require(not sharp.arch_info()["rope_bokeh_supported"], "fallback optics")
            sharp.pool_encode_page("page", "Red.")
            rejects(lambda: sharp.pool_set_state("page", PageMode.BOKEH, 16))
            sharp.pool_set_state("page", PageMode.SHARP)
            sharp.stream_begin("The color is")
    print("SWA public ABI, cache round-trip, overflow rollback and continuation passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("profile")
    parser.add_argument("--ngl", type=int, default=0)
    parser.add_argument("--no-taps", action="store_true")
    args = parser.parse_args()
    run(args.model, args.profile, args.ngl, not args.no_taps)
