"""Measure end-to-end prompt prefill and forced decode on a single live handle."""
import argparse
from statistics import median
from time import perf_counter

from fovea_kv import FoveaKVDirect


def run(args):
    with FoveaKVDirect(args.model, n_ctx=512, band1_max_slots=2, threads=4,
                       n_ubatch=128, ngl=args.ngl, enable_taps=args.taps) as handle:
        prompt = " blue" * 128
        output = " green" * 16
        n_prompt = len(handle.tokenize(prompt))
        n_decode = len(handle.tokenize(output))
        prefill = []
        decode = []
        for _ in range(4):
            handle.stream_reset()
            start = perf_counter()
            handle.stream_begin(prompt)
            handle.get_logits()  # synchronize the last row before timing decode
            middle = perf_counter()
            result = handle.stream_generate(force_text=output, max_tokens=n_decode,
                                            capture_gaze=False, capture_wsig=False)
            if len(result["token_ids"]) != n_decode:
                raise ValueError("forced decode length mismatch")
            handle.get_logits()
            stop = perf_counter()
            prefill.append(n_prompt / (middle - start))
            decode.append(n_decode / (stop - middle))
        print(f"ngl={args.ngl} taps={args.taps} tokens={n_prompt}/{n_decode} "
              f"prefill={median(prefill[1:]):.2f} decode={median(decode[1:]):.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--ngl", type=int, default=0)
    parser.add_argument("--taps", action="store_true")
    run(parser.parse_args())
