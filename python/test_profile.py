# SPDX-License-Identifier: MIT
import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from fovea_kv import Calibration, DEFAULT_LIB_PATH, FoveaKVDirect, FoveaKVError, PageMode, load_profile

PROFILE = Path(__file__).resolve().parents[1] / "tests" / "synthetic.fovea.json"


class ProfileTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("FOVEA_KV_TEST_MODEL"), "set FOVEA_KV_TEST_MODEL")
    def test_live_calibration(self):
        model = Path(os.environ["FOVEA_KV_TEST_MODEL"]).resolve()
        cli = DEFAULT_LIB_PATH.resolve().with_name("fovea-calibrate")
        command = [cli, model, "--ngl", "0", "--threads", "6", "--json"]
        with tempfile.TemporaryDirectory() as folder:
            data = subprocess.check_output(command, cwd=folder)
            obj = json.loads(data)
            digest = hashlib.sha256()
            with model.open("rb") as source:
                for block in iter(lambda: source.read(1 << 20), b""):
                    digest.update(block)
            path = Path(folder) / (digest.hexdigest() + ".fovea.json")
            self.assertEqual(path.read_bytes(), data)
            self.assertEqual(data, subprocess.check_output(command, cwd=folder))
            self.assertTrue(obj["compatible"])
            self.assertLessEqual(obj["conservation_error"], 1e-6)
            self.assertEqual(obj["open_nvidia_fds"], 0)
            self.assertEqual(obj["gaze_metric"], "rotated_target_minus_max")
            n = obj["n_layer"]
            last = min(n - 2, 17 * n // 20)
            first = min(last, (2 * n + 4) // 5)
            candidates = [i for i, value in enumerate(obj["per_layer_wsig_margin"]) if value is not None]
            self.assertEqual(candidates, list(range(first, last + 1)))
            for name, key in [("gaze", "gaze"), ("wsig", "wsig_margin")]:
                values = obj["per_layer_" + key]
                self.assertEqual(len(values), obj["n_layer"])
                peak = values.index(max(x for x in values if x is not None))
                self.assertEqual(peak, obj["peak_" + name + "_layer"])
            with FoveaKVDirect(model, profile=path, strict_hash=True, ngl=0) as kv:
                info = kv.model_info()
                self.assertEqual(info["resolved_gaze_layer"], obj["peak_gaze_layer"])
                self.assertEqual(info["resolved_wsig_layer"], obj["peak_wsig_layer"])
                self.assertEqual(kv.bokeh_delta, obj["recommended_bokeh_delta"])
                queries = ["What color is assigned to box B? Answer:", "Which color belongs to box B? Answer:"]
                lengths = [len(kv.tokenize(query)) for query in queries]
            self.check_peak_contrast(model, obj, queries, lengths)

    def check_peak_contrast(self, model, obj, queries, lengths):
        # Reconstruct the reported peak with ordinary single-layer taps. Set
        # the ring cap to each prompt length to read gaze before generation.
        pages = [
            ("target", "The code for box B is red.\n"),
            ("table", "The table is made of wood.\n"),
            ("train", "The train leaves at noon.\n"),
        ]
        margins = []
        peak = obj["peak_gaze_layer"]
        for query, length in zip(queries, lengths):
            with FoveaKVDirect(model, gaze_layer=peak, wsig_layer=0, ngl=0, threads=6,
                               band1_max_slots=4, band2_ring_cap=length) as kv:
                for offset in range(3):
                    for label, text in pages[offset:] + pages[:offset]:
                        kv.pool_encode_page(label, text)
                        kv.pool_set_state(label, PageMode.SHARP)
                    kv.stream_begin(query)
                    result = kv.stream_generate(max_tokens=1)
                    self.assertEqual(result["n_tokens"], 0)
                    mass = {p["label"]: p["raw_mass"] for p in result["page_gaze"]}
                    self.assertGreaterEqual(sum(mass.values()), 0.10)
                    margins.append(mass["target"] - max(mass["table"], mass["train"]))
                    kv.stream_reset()
                    kv.pool_clear()
        self.assertGreater(sum(margins), 0)
        self.assertAlmostEqual(obj["per_layer_gaze"][peak], sum(margins) / len(margins), delta=1e-6)

    def test_strict_hash(self):
        with tempfile.TemporaryDirectory() as root:
            model = Path(root) / "model"
            model.write_bytes(b"abc")
            self.assertEqual(load_profile(PROFILE, model_path=model, strict_hash=True), Calibration(1, 2, 256))
            model.write_bytes(b"abd")
            with self.assertRaises(FoveaKVError):
                load_profile(PROFILE, model_path=model, strict_hash=True)
            self.assertEqual(load_profile(PROFILE, model_path=model).bokeh_delta, 256)

    def test_reject_missing_model_or_bad_json(self):
        with self.assertRaises(FoveaKVError):
            load_profile(PROFILE, strict_hash=True)
        with self.assertRaises(FoveaKVError):
            load_profile(__file__)
        with self.assertRaises(ValueError):
            load_profile("invalid\0path")


if __name__ == "__main__":
    unittest.main()
