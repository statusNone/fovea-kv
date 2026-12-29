"""Offline model-backed checks for persistent KV binding and relocation."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from fovea_kv import FoveaKVDirect, FoveaKVError, FoveaKVStatus, load_profile

MODEL = os.environ.get("FOVEA_KV_TEST_MODEL")
SWA = os.environ.get("FOVEA_KV_TEST_SWA")
PROFILE = Path(__file__).resolve().parents[1] / "tests" / "synthetic.fovea.json"


class SnapshotTests(unittest.TestCase):
    @unittest.skipUnless(MODEL, "set FOVEA_KV_TEST_MODEL")
    def test_query_signature_preserves_stream_and_excludes_mounted_pages(self):
        def capture(page):
            with FoveaKVDirect(MODEL, n_ctx=512, threads=4) as kv:
                kv.set_sinks_text("Answer concisely.")
                query = "Which color is most common?"
                ids = kv.tokenize(query)
                baseline = kv.query_wsig(ids)
                kv.stream_begin(query)
                generated = kv.stream_generate(max_tokens=1, capture_gaze=False)
                self.assertEqual(baseline, generated["query_wsig"])
                kv.stream_reset()
                meta = kv.pool_encode_page("color", page)
                kv.pool_set_state("color", "SHARP")
                kv.stream_begin("What color?")
                logits = kv.get_logits()
                counts = kv.pool_stats()
                observed = kv.query_wsig(ids)
                self.assertEqual(counts, kv.pool_stats())
                self.assertEqual(logits, kv.get_logits())
                self.assertGreater(kv.stream_append(" Continue.")[0], 0)
                return meta["n_tokens"], observed, logits

        # Keep physical placement identical and change only the mounted content.
        red = capture("Red is the most common color.")
        blue = capture("Blue is the most common color.")
        self.assertEqual(red[:2], blue[:2])
        self.assertNotEqual(red[2], blue[2])

    @unittest.skipUnless(MODEL, "set FOVEA_KV_TEST_MODEL")
    def test_displaced_page_roundtrip_smaller_context(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "entry.ckvp"
            with FoveaKVDirect(MODEL, n_ctx=1024, band0_sink_cap=400, band1_pool_cap=16) as kv:
                kv.set_sinks_text(" blue" * 300)
                kv.pool_encode_page("entry", "red boat")
                origin = Path(folder) / "origin.ckvp"
                kv.pool_save_ckvp("entry", origin)
                self.assertGreater(kv.pool_set_state("entry", "SHARP")["pos_min"], 256)
                kv.stream_begin("yes")
                before = kv.get_logits()
                kv.pool_save_ckvp("entry", path)
                self.assertEqual(kv.get_logits(), before)
                self.assertEqual(path.read_bytes(), origin.read_bytes())
                kv.stream_reset()
                kv.pool_clear()
                kv.pool_load_ckvp("entry", path)
                kv.pool_set_state("entry", "SHARP")
                kv.stream_begin("yes")
                self.assertEqual(kv.get_logits(), before)
                kv.pool_save_ckvp("entry", path)
                self.assertEqual(path.read_bytes(), origin.read_bytes())
            with FoveaKVDirect(MODEL, n_ctx=256, band1_pool_cap=16) as kv:
                kv.pool_load_ckvp("entry", path)
                self.assertEqual(kv.pool_set_state("entry", "SHARP")["pos_min"], 0)
                kv.stream_begin("yes")
                self.assertEqual(len(kv.get_logits()), kv.model_info()["vocab_size"])

    @unittest.skipUnless(MODEL, "set FOVEA_KV_TEST_MODEL")
    def test_tap_mode_binds_snapshot(self):
        self.check_snapshot_modes(MODEL, hybrid=False)

    @unittest.skipUnless(os.environ.get("FOVEA_KV_TEST_HYBRID"), "requires hybrid GGUF")
    def test_hybrid_tap_mode_binds_snapshot(self):
        self.check_snapshot_modes(os.environ["FOVEA_KV_TEST_HYBRID"], hybrid=True)

    @unittest.skipUnless(SWA, "requires sliding-window GGUF")
    def test_swa_tap_mode_binds_snapshot(self):
        self.check_snapshot_modes(SWA, hybrid=False, swa=True)

    def check_snapshot_modes(self, model, hybrid, swa=False):
        def engine(mode):
            return FoveaKVDirect(model, enable_taps=mode, n_ctx=512, band1_max_slots=2,
                                 ngl=int(os.environ.get("FOVEA_KV_TEST_NGL", "0")))

        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / f"{mode}.ckvp" for mode in (False, True)]
            isolated = Path(folder) / "isolated.ckvp"
            if not (hybrid or swa):
                FoveaKVDirect.encode_ckvp_isolated(model, "red boat", isolated)
            cold = {}
            next_logits = {}
            for mode in (False, True):
                with engine(mode) as kv:
                    if not swa:
                        kv.set_sinks_text("Answer.")
                    kv.pool_encode_page("entry", "red boat")
                    self.assertEqual(any(kv.pool_get_wsig("entry")), mode)
                    if not mode:
                        with self.assertRaises(FoveaKVError) as error:
                            kv.query_wsig(kv.tokenize("yes"))
                        self.assertEqual(error.exception.status, FoveaKVStatus.ERR_UNSUPPORTED)
                    kv.pool_save_ckvp("entry", paths[mode])
                    kv.pool_set_state("entry", "SHARP")
                    kv.stream_begin("yes")
                    cold[mode] = kv.get_logits()
                    kv.stream_append(" again")
                    next_logits[mode] = kv.get_logits()
            for mode in (False, True):
                with engine(mode) as kv:
                    if not swa:
                        kv.set_sinks_text("Answer.")
                    kv.pool_load_ckvp("entry", paths[mode])
                    kv.pool_set_state("entry", "SHARP")
                    kv.stream_begin("yes")
                    self.assertEqual(cold[mode], kv.get_logits())
                    before = kv.pool_stats()
                    for path in ([paths[not mode]] if mode or hybrid or swa else [paths[True], isolated]):
                        with self.assertRaisesRegex(FoveaKVError, "Flash Attention"):
                            kv.pool_load_ckvp("incompatible", path)
                        self.assertEqual(before, kv.pool_stats())
                        self.assertEqual(cold[mode], kv.get_logits())
                    kv.stream_append(" again")
                    self.assertEqual(next_logits[mode], kv.get_logits())
                    if mode and not (hybrid or swa):
                        kv.pool_load_ckvp("isolated", isolated)

    @unittest.skipUnless(SWA, "set FOVEA_KV_TEST_SWA")
    def test_isolated_encoder_rejects_sliding_window(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "page.ckvp"
            with self.assertRaisesRegex(FoveaKVError, "requires full attention"):
                FoveaKVDirect.encode_ckvp_isolated(SWA, "test", dest)
            self.assertFalse(dest.exists())

    @unittest.skipUnless(SWA, "set FOVEA_KV_TEST_SWA")
    def test_sliding_window_sink_change_retires_pages(self):
        with tempfile.TemporaryDirectory() as folder, FoveaKVDirect(SWA, n_ctx=512) as kv:
            path = Path(folder) / "entry.ckvp"
            kv.pool_encode_page("empty_prefix", "red boat")
            kv.pool_save_ckvp("empty_prefix", path)
            kv.set_sinks_text("blue")
            self.assertEqual(kv.pool_stats()["slots_used"], 0)
            with self.assertRaises(FoveaKVError):
                kv.pool_load_ckvp("mismatch", path)
            kv.pool_encode_page("conditioned", "red boat")
            with self.assertRaises(FoveaKVError):
                kv.pool_save_ckvp("conditioned", path)
            kv.pool_set_state("conditioned", "SHARP")
            kv.set_sinks_text("green")
            self.assertEqual(kv.pool_stats()["band1_pinned_tokens"], 0)

    @unittest.skipUnless(os.environ.get("FOVEA_KV_TEST_HYBRID") and shutil.which("llama-gguf-split"),
                         "requires GGUF splitter and hybrid model")
    def test_hybrid_shards_bind_warm_snapshot(self):
        model = os.environ["FOVEA_KV_TEST_HYBRID"]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            subprocess.run(["llama-gguf-split", "--split-max-tensors", "32", model,
                            str(root / "weights")], check=True, capture_output=True)
            shards = sorted(root.glob("*.gguf"))
            self.assertGreater(len(shards), 1)
            path = root / "warm.ckvp"
            with FoveaKVDirect(shards[0], n_ctx=512, band1_max_slots=3) as kv:
                kv.pool_encode_page("entry", "red boat")
                kv.pool_save_ckvp("entry", path)
                self.assertEqual(path.read_bytes()[:8], b"CKVP0002")
            with shards[-1].open("ab") as stream:
                stream.write(b"x")
            with FoveaKVDirect(shards[0], n_ctx=512, band1_max_slots=3) as kv:
                with self.assertRaises(FoveaKVError):
                    kv.pool_load_ckvp("entry", path)

    @unittest.skipUnless(MODEL and shutil.which("llama-gguf-split"), "requires GGUF splitter and model")
    def test_later_shard_binds_profile_and_snapshot(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            subprocess.run(["llama-gguf-split", "--split-max-tensors", "128", MODEL,
                            str(root / "weights")], check=True, capture_output=True)
            shards = sorted(root.glob("*.gguf"))
            self.assertGreater(len(shards), 1)
            digests = []
            for shard in shards:
                with shard.open("rb") as stream:
                    digests.append(hashlib.file_digest(stream, "sha256").digest())
            profile = json.loads(PROFILE.read_text())
            profile["gguf_sha256"] = hashlib.sha256(b"".join(digests)).hexdigest()
            metadata = root / "profile.json"
            metadata.write_text(json.dumps(profile))
            load_profile(metadata, model_path=shards[0], strict_hash=True)
            snapshot = root / "entry.ckvp"
            with FoveaKVDirect(shards[0], n_ctx=256) as kv:
                kv.pool_encode_page("entry", "red boat")
                kv.pool_save_ckvp("entry", snapshot)
            # A trailing byte changes the content identity and leaves tensors usable.
            with shards[-1].open("ab") as stream:
                stream.write(b"x")
            with self.assertRaises(FoveaKVError):
                load_profile(metadata, model_path=shards[0], strict_hash=True)
            with FoveaKVDirect(shards[0], n_ctx=256) as kv:
                with self.assertRaises(FoveaKVError):
                    kv.pool_load_ckvp("entry", snapshot)
