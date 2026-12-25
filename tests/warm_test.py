"""Compare complete hybrid continuations across fresh cold and warm contexts."""
import argparse
import hashlib
from contextlib import contextmanager, nullcontext
import os
import math
from pathlib import Path
import statistics
import struct
import tempfile
import time

from fovea_kv import FoveaKVDirect, FoveaKVError


@contextmanager
def no_forward():
    """The optional hybrid_copy_guard interposer enforces this scope."""
    os.environ["FOVEA_TEST_NO_FORWARD"] = "1"
    try:
        yield
    finally:
        del os.environ["FOVEA_TEST_NO_FORWARD"]


def check(model, ngl, folder, profile, trials, pure_model):
    pages = ["An amber key opens the observatory. ", "The blue key opens the library. "]
    paths = [folder / f"page-{i}.ckvp" for i in range(len(pages))]

    def engine():
        return FoveaKVDirect(model, ngl=ngl, n_ctx=4096, band1_max_slots=2,
                             profile=profile, threads=6, n_ubatch=128)

    reference = []
    for warm in (False, True):
        with engine() as h:
            info = h.model_info()
            if ngl == 0 and info["open_nvidia_fds"] != 0:
                raise ValueError("CPU isolation failed")
            if ngl > 0 and info["open_nvidia_fds"] <= 0:
                raise ValueError("GPU run opened no NVIDIA devices")
            h.set_sinks_text("Read the reference.\n")
            for i, text in enumerate(pages):
                if warm:
                    with paths[i].open("rb") as fd, no_forward():
                        fd.seek(3)
                        h.pool_load_ckvp(str(i), f"/proc/self/fd/{fd.fileno()}")
                        if fd.tell() != 3:
                            raise ValueError("descriptor offset changed")
                else:
                    h.pool_encode_page(str(i), text)
                    h.pool_save_ckvp(str(i), paths[i])
            result = [h.pool_get_wsig(str(i)) for i in range(2)]
            if not warm:
                raw = paths[0].read_bytes()
                if raw[:8] != b"CKVP0002" or hashlib.sha256(raw[:-32]).digest() != raw[-32:]:
                    raise ValueError("bad envelope")
                tokens = h.tokenize(pages[0])
                sinks = h.tokenize("Read the reference.\n")
                prefix = struct.pack(f"<{len(sinks)}i", *sinks)
                if raw[48:80] != hashlib.sha256(prefix).digest():
                    raise ValueError("wrong sink token binding")
                header = struct.unpack_from("<5IQ", raw, 176)
                if header[:5] != (len(sinks), len(sinks), len(tokens), info["resolved_wsig_layer"], len(result[0])):
                    raise ValueError("wrong page metadata")
                if list(struct.unpack_from(f"<{len(tokens)}i", raw, 204)) != tokens:
                    raise ValueError("wrong token sequence")
                floats = struct.pack(f"<{len(result[0])}f", *result[0])
                start = 204 + 4 * len(tokens)
                if raw[start:start+len(floats)] != floats or start+len(floats)+header[5]+32 != len(raw):
                    raise ValueError("wrong signature or native payload size")
            for placement in ("single", "both", "relocated"):
                if placement == "relocated" and h.arch_info()["is_nope"]:
                    continue
                h.stream_reset()
                with no_forward() if warm and placement == "single" else nullcontext():
                    h.pool_set_state("0", "BOKEH" if placement == "relocated" else "SHARP",
                                     2048 if placement == "relocated" else 0)
                if placement != "single":
                    h.pool_set_state("1", "SHARP")
                h.stream_begin("Which key?")
                result.append(h.get_logits())
                out = h.stream_generate(force_text=" blue", max_tokens=1)
                if len(out["page_gaze"]) != (1 if placement == "single" else 2):
                    raise ValueError("missing gaze")
                result.extend([out["page_gaze"], h.get_logits()])
                h.stream_append(" again")
                result.append(h.get_logits())
            # The second mounted page has moved. Saving it must leave the live
            # stream usable and produce an image that mounts at canonical base.
            canonical = folder / "canonical.ckvp"
            h.pool_save_ckvp("1", canonical)
            if h.get_logits() != result[-1]:
                raise ValueError("saving a relocated page changed live logits")
            h.stream_reset()
            h.pool_clear()
            h.pool_load_ckvp("1", canonical)
            h.pool_set_state("1", "SHARP")
            h.stream_begin("Where is the library?")
            result.append(h.get_logits())
            if warm:
                for i, (got, expected) in enumerate(zip(result, reference, strict=True)):
                    if got != expected:
                        error = max(abs(a-b) for a,b in zip(got,expected)) if isinstance(got[0], float) else (got,expected)
                        raise ValueError(f"parity mismatch at {i}: {error}")
            else:
                reference = result
    print(f"exact signature, gaze, vocabulary logits and continuation; ngl={ngl}, "
          f"open_nvidia_fds={info['open_nvidia_fds']}", flush=True)

    if pure_model:
        def reject(engine, path):
            try:
                engine.pool_load_ckvp("wrong-format", path)
            except FoveaKVError:
                return
            raise ValueError("wrong format accepted")

        pure_path = folder / "pure.ckvp"
        with FoveaKVDirect(pure_model, ngl=0, n_ctx=4096, band1_max_slots=2, threads=6) as pure:
            if pure.model_info()["open_nvidia_fds"]:
                raise ValueError("CPU isolation failed")
            reject(pure, paths[0])
            for count in (32, 60):
                meta = pure.pool_encode_page("reference", pages[0] * count)
                pure.pool_save_ckvp("reference", pure_path)
                with pure_path.open("rb") as src:
                    header = src.read(40)
                if header[:8] != b"CKVP0001":
                    raise ValueError("wrong pure writer")
                print("CKVP0001 tokens", meta["n_tokens"], "bytes", pure_path.stat().st_size,
                      "payload", struct.unpack_from("<Q", header, 32)[0], flush=True)
        with engine() as h:
            reject(h, pure_path)

    if trials:
        with engine() as h:
            h.set_sinks_text("Read the reference.\n")
            for repetitions in (32, 60):
                sample = pages[0] * repetitions
                cold, warm = [], []
                for i in range(trials + 1):
                    start = time.perf_counter()
                    meta = h.pool_encode_page("bench", sample)
                    encoded = time.perf_counter()
                    h.pool_save_ckvp("bench", paths[0])
                    h.pool_evict("bench")
                    start_warm = time.perf_counter()
                    h.pool_load_ckvp("bench", paths[0])
                    h.pool_set_state("bench", "SHARP")
                    mounted = time.perf_counter()
                    h.pool_evict("bench")
                    if i:
                        cold.append((encoded-start)*1000)
                        warm.append((mounted-start_warm)*1000)
                def summary(xs):
                    return [round(statistics.median(xs), 3), round(sorted(xs)[math.ceil(.95*len(xs))-1], 3)]
                print("tokens", meta["n_tokens"], "bytes", paths[0].stat().st_size,
                      "cold_ms", summary(cold), "warm_ms", summary(warm), "n", trials, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--profile")
    parser.add_argument("--ngl", type=int, default=0)
    parser.add_argument("--trials", type=int, default=0)
    parser.add_argument("--pure-model", help="Full-attention GGUF for CPU cross-format controls")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        check(args.model, args.ngl, Path(tmp), args.profile, args.trials, args.pure_model)
