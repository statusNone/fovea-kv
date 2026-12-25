# SPDX-License-Identifier: MIT
"""Run paired Gemma retrieval and recency trials against a supplied JSON benchmark."""
import argparse
import json
import re
from pathlib import Path

from fovea_kv import FoveaKVDirect, PageMode


def first_value(text, item):
    line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    words = re.findall(r"[a-z0-9_-]+", line.split("<")[0].lower())
    return bool(words and words[0] == item["gold"].lower()
                and (item.get("foil") or "").lower() not in words[:6])


def run(model, profile, benchmark, ngl):
    data = json.loads(Path(benchmark).read_text())
    counts = {}
    leaks = 0
    conservation = 0.0
    with FoveaKVDirect(model, profile=profile, strict_hash=True, ngl=ngl, n_ctx=4096,
                       n_ubatch=128, band1_max_slots=3, threads=4) as kv:
        sink = "<bos>" + data["sink_text"]
        if kv.tokenize(sink) != kv.tokenize(data["sink_text"], add_special=True):
            raise ValueError("sink tokenization differs from the benchmark")
        items = [(kind, item) for kind in ("test_a", "test_b") for item in data[kind]]
        gold = max(len(kv.tokenize(item["gold"])) for _, item in items)
        limit = max(24, 6 * gold)
        for kind, item in items:
            query = item["query"]
            leaks += int(bool(re.search(r"\b" + re.escape(item["gold"]) + r"\b", query, re.I)))
            kv.stream_reset()
            kv.pool_clear()
            kv.set_sinks_text(sink)

            def answer(arm):
                nonlocal conservation
                kv.stream_begin(query)
                result = kv.stream_generate(max_tokens=limit)
                conservation = max(conservation, result["gaze_max_head_err"],
                                   abs(result["gaze_mass_sum"] - 1), abs(result["gaze_pad_mass"]))
                wins = counts.setdefault(arm, [0, 0])
                wins[0] += first_value(result["text"], item)
                wins[1] += 1
                kv.stream_reset()

            if kind == "test_a":
                answer("closed")
            for i, page in enumerate(item["pages"]):
                kv.pool_encode_page(str(i), page)
                kv.pool_set_state(str(i), PageMode.SHARP)
            answer("sharp" if kind == "test_a" else "flat_conflict")
            if kind == "test_b" and kv.bokeh_delta:
                kv.pool_set_state("0", PageMode.BOKEH, kv.bokeh_delta)
                answer("bokeh_conflict")

    print(json.dumps(dict(scores=counts, band2_leaks=leaks, conservation=conservation,
                          max_gold_tokens=gold, max_new_tokens=limit)))
    if leaks or conservation > 1e-6:
        raise ValueError("query leak or attention conservation failure")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "profile", "benchmark"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--ngl", type=int, default=0)
    args = parser.parse_args()
    run(args.model, args.profile, args.benchmark, args.ngl)
