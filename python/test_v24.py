# SPDX-License-Identifier: MIT
import copy
import ctypes
import math
import os
import struct
import tempfile
import unittest
from pathlib import Path

from fovea_kv import (
    BackendV1,
    ClockMode,
    CompassHit,
    FOVEA_KV_BACKEND_ABI_V1,
    FOVEA_KV_CAP_CLAMPED_CLOCK,
    FOVEA_KV_CAP_EARLY_LANDING,
    FOVEA_KV_CAP_PAGE_TABLE,
    FOVEA_KV_COMPASS_ABI_VERSION,
    FOVEA_KV_COMPASS_POOL_LAST_ROW,
    FOVEA_KV_LM_ACTION,
    FOVEA_KV_LM_TOPIC,
    FoveaCompass,
    FoveaKVDirect,
    FoveaKVError,
    PackCalibration,
    load_pack_cal_toml,
    save_pack_cal_toml,
)


def _f16(v: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(v)))[0]


class V24Tests(unittest.TestCase):
    def test_compass_host_csls_and_ema(self):
        self.assertEqual(ctypes.sizeof(CompassHit), 120)
        with FoveaCompass(4, 2, 8, 8) as c:
            self.assertEqual(c.abi_version(), FOVEA_KV_COMPASS_ABI_VERSION)
            wpk = [_f16(1.0), 0, 0, 0, 0, _f16(1.0), 0, 0]
            c.load_wpk_f16(wpk)
            lms = [_f16(1.0), 0, _f16(1.0), 0, _f16(0.6), _f16(0.8)]
            c.upload_landmarks_f16(lms, [10, 20, 21], [FOVEA_KV_LM_ACTION, FOVEA_KV_LM_TOPIC, FOVEA_KV_LM_TOPIC])
            c.upload_hub_bias_f32([0.5, 0.5, 0.0], 1.0)
            hit = c.eval_host([1.0, 0.0, 0.0, 0.0], 1, FOVEA_KV_COMPASS_POOL_LAST_ROW)
            self.assertEqual(hit.action_id, 10)
            self.assertAlmostEqual(hit.action_score, 1.0, places=4)
            self.assertEqual(hit.topic_id, 21)
            self.assertAlmostEqual(hit.topic_score, 0.6, places=3)

            c.update_slot_f16(1, 20, FOVEA_KV_LM_ACTION, lms[2:4])
            c.update_slot_f16(1, 20, FOVEA_KV_LM_TOPIC, lms[2:4])
            hit2 = c.eval_host([1.0, 0.0, 0.0, 0.0], 1, FOVEA_KV_COMPASS_POOL_LAST_ROW)
            self.assertEqual(hit2.topic_id, 20)
            self.assertAlmostEqual(hit2.topic_score, 1.0, places=4)

            c.set_ema(0.25)
            c.reset_ema()
            c.eval_host([0.0, 1.0, 0.0, 0.0])
            z = c.copy_last_z()
            self.assertAlmostEqual(z[1], 1.0, places=4)
            with self.assertRaises(FoveaKVError):
                c.set_ema(math.nan)

    def test_pack_cal_toml_and_symlink_rejection(self):
        cal = PackCalibration(
            pack_id="books30",
            model_sha256="cc74c2d2a3c6f25dae06f539f5e951b2f84ec498e99e106b187d9227145b369a",
            tau_gaze=0.1958,
            tau_delta_3_2=0.61,
            tau_wpk_mounted=0.457859,
            tau_void=0.478762,
            ema_alpha=0.15,
            hub_lambda=1.0,
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "books30.cal.toml"
            link = Path(td) / "link.cal.toml"
            save_pack_cal_toml(p, cal)
            self.assertEqual(load_pack_cal_toml(p), cal)
            os.symlink(p, link)
            with self.assertRaises(FoveaKVError):
                load_pack_cal_toml(link)
            with self.assertRaises(FoveaKVError):
                save_pack_cal_toml(link, cal)

    def test_backend_v24_clock_and_gaze(self):
        table = BackendV1()
        table.struct_size = ctypes.sizeof(table)
        table.abi_version = FOVEA_KV_BACKEND_ABI_V1
        table.capabilities = (
            FOVEA_KV_CAP_PAGE_TABLE | FOVEA_KV_CAP_CLAMPED_CLOCK | FOVEA_KV_CAP_EARLY_LANDING
        )
        table.name = b"py-v24"
        seen = []
        functions = dict(BackendV1._fields_)

        def describe(_, model, arch):
            model.contents.n_layer = arch.contents.n_layer = 4
            model.contents.n_embd = 8
            model.contents.vocab_size = 16
            return 0

        def set_clock(_, pol):
            seen.append((pol.contents.mode, pol.contents.total_loops, pol.contents.cond_k, pol.contents.land_at_loop))
            return 0

        def read_gaze(_, idx, out):
            out.contents.loop_idx = idx
            out.contents.band1_mass = 0.3
            out.contents.delta_3_1_lag2 = 0.25
            out.contents.delta_3_2 = 0.65
            out.contents.p1_top_prob = 0.35
            out.contents.valid = 1
            return 0

        table.describe = functions["describe"](describe)
        table.set_clock_policy = functions["set_clock_policy"](set_clock)
        table.read_loop_gaze = functions["read_loop_gaze"](read_gaze)
        for field in ("tokenize", "detokenize", "encode", "release_page", "page_bytes",
                      "mount", "unmount", "clear", "reset", "forward", "sample"):
            setattr(table, field, functions[field](lambda *_: 0))

        with FoveaKVDirect("", backend=table, backend_ctx=ctypes.c_void_p(1)) as kv:
            kv.set_clock_policy(ClockMode.CLAMPED, 6, 4)
            kv.set_clock_policy(ClockMode.EARLY_LAND, 4, 4, 2)
            lg = kv.read_loop_gaze(3)
        self.assertEqual(seen, [(1, 6, 4, 0), (2, 4, 4, 2)])
        self.assertEqual(lg["loop_idx"], 3)
        self.assertTrue(lg["valid"])
        self.assertAlmostEqual(lg["delta_3_2"], 0.65, places=5)

    def test_compass_immutable_dims_and_attachment_safety(self):
        with self.assertRaises(ValueError):
            FoveaCompass(8194, 2, 4, 8)
        with self.assertRaises(ValueError):
            FoveaCompass(True, 2, 4, 8)
        with FoveaCompass(4, 2, 8, 8) as c:
            with self.assertRaises(AttributeError):
                c.hidden_dim = 16
            with self.assertRaises(AttributeError):
                c.proj_dim = 16
            with self.assertRaises(AttributeError):
                c.max_landmarks = 16
            with self.assertRaises(TypeError):
                copy.copy(c)
            with self.assertRaises(TypeError):
                copy.deepcopy(c)

        table = BackendV1()
        table.struct_size = ctypes.sizeof(table)
        table.abi_version = FOVEA_KV_BACKEND_ABI_V1
        table.capabilities = FOVEA_KV_CAP_PAGE_TABLE
        table.name = b"py-copy-guard"
        functions = dict(BackendV1._fields_)

        def describe(_, model, arch):
            model.contents.n_layer = arch.contents.n_layer = 2
            model.contents.n_embd = 8
            model.contents.vocab_size = 16
            return 0

        table.describe = functions["describe"](describe)
        for field in ("tokenize", "detokenize", "encode", "release_page", "page_bytes",
                      "mount", "unmount", "clear", "reset", "forward", "sample"):
            setattr(table, field, functions[field](lambda *_: 0))

        with FoveaKVDirect("", backend=table, backend_ctx=ctypes.c_void_p(1)) as kv_mock:
            with self.assertRaises(TypeError):
                copy.copy(kv_mock)
            with self.assertRaises(TypeError):
                copy.deepcopy(kv_mock)

        model = os.environ.get("FOVEA_KV_TEST_MODEL")
        if model:
            with FoveaKVDirect(model, n_ctx=512, band1_pool_cap=64, ngl=0, threads=4, enable_taps=False) as kv:
                with self.assertRaises(TypeError):
                    copy.copy(kv)
                with self.assertRaises(TypeError):
                    copy.deepcopy(kv)
                dim = kv.model_info()["n_embd"]
                c1 = FoveaCompass(dim, 8, 8, 8)
                c_bad = FoveaCompass(dim + 2, 8, 8, 8)
                kv.attach_compass(c1, 1)
                # Cannot close while attached!
                with self.assertRaises(FoveaKVError):
                    c1.close()
                # Failed replacement must keep c1 attached and alive!
                with self.assertRaises(FoveaKVError):
                    kv.attach_compass(c_bad, 1)
                self.assertTrue(c1._is_attached())
                self.assertIs(kv._compass, c1)
                c_bad.close()
                kv.detach_compass()
                self.assertFalse(c1._is_attached())
                c1.close()
