"""Verify matching-kernel warm hits and atomic cross-kernel misses on native handles."""
import argparse
import os
from pathlib import Path
import tempfile

from fovea_kv import FoveaKVDirect, FoveaKVError


def run(args):
    def engine(mode):
        if mode == "fallback":
            os.environ["FOVEA_TEST_FLASH_FALLBACK"] = "gpu" if args.ngl else "cpu"
        else:
            os.environ.pop("FOVEA_TEST_FLASH_FALLBACK", None)
        return FoveaKVDirect(args.model, enable_taps=mode == "tapped", ngl=args.ngl,
                             n_ctx=512, n_ubatch=128, band1_max_slots=2, threads=4)

    def query(h):
        h.pool_set_state("page", "SHARP")
        h.stream_begin("yes")
        before = h.get_logits()
        h.stream_append(" blue")
        return before, h.get_logits()

    with tempfile.TemporaryDirectory() as root:
        files = {}
        cold = {}
        for mode in ("fused", "fallback", "tapped"):
            path = Path(root) / (mode + ".ckvp")
            with engine(mode) as h:
                stats = h.pool_stats()
                assert all(stats[key] == 0 for key in (
                    "kv_active", "logical_pos", "band0_tokens", "band1_mounted_tokens",
                    "band1_pinned_tokens", "hud_tokens", "band2_tokens", "slots_used"))
                try:
                    h.get_logits()
                except FoveaKVError as exc:
                    assert "no valid logits" in str(exc), str(exc)
                else:
                    raise AssertionError("pristine handle exposed probe logits")
                h.set_sinks_text("yes")
                h.pool_encode_page("page", "cat")
                h.pool_save_ckvp("page", path)
                cold[mode] = query(h)
            files[mode] = path
        assert cold["tapped"] == cold["fallback"]
        for mode in files:
            with engine(mode) as h:
                h.set_sinks_text("yes")
                h.pool_load_ckvp("page", files[mode])
                h.pool_set_state("page", "SHARP")
                h.stream_begin("yes")
                before, after = cold[mode]
                assert h.get_logits() == before
                stats = h.pool_stats()
                candidates = dict(files)
                if mode == "fused":
                    candidates.update(legacy_tapped=args.legacy_tapped, legacy_untapped=args.legacy_untapped)
                for source, path in candidates.items():
                    if path is None:
                        continue
                    if source == mode or (mode == "fallback" and source == "tapped"):
                        continue
                    try:
                        h.pool_load_ckvp("other", path)
                    except FoveaKVError as exc:
                        assert "Flash Attention" in str(exc), str(exc)
                    else:
                        raise AssertionError(f"{source} -> {mode} admitted")
                    assert h.pool_stats() == stats and h.get_logits() == before
                h.stream_append(" blue")
                assert h.get_logits() == after
        for path in (files["tapped"], args.legacy_tapped, args.legacy_untapped):
            if path:
                with engine("fallback") as h:
                    h.set_sinks_text("yes")
                    h.pool_load_ckvp("page", path)
                    assert query(h) == cold["fallback"]
        if args.isolated:
            path = Path(root) / "isolated.ckvp"
            FoveaKVDirect.encode_ckvp_isolated(args.model, "cat", path)
            controls = []
            for mode in ("tapped", "fallback"):
                with engine(mode) as h:
                    h.pool_load_ckvp("page", path)
                    controls.append(query(h))
            assert controls[0] == controls[1]
    print("matching-kernel warm and continuation logit error 0.000000; "
          "cross-kernel rejection preserved pool, logits and continuation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--ngl", type=int, default=0)
    parser.add_argument("--legacy-tapped")
    parser.add_argument("--legacy-untapped")
    parser.add_argument("--isolated", action="store_true")
    run(parser.parse_args())
