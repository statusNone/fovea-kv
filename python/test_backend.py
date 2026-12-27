# SPDX-License-Identifier: MIT
import ctypes
import unittest

from fovea_kv import (
    BackendV1, FoveaKVDirect, FoveaKVError, FoveaKVStatus,
    FOVEA_KV_BACKEND_ABI_V1, FOVEA_KV_CAP_PAGE_TABLE,
)


class BackendTests(unittest.TestCase):
    def test_callback_lifetime_and_validation(self):
        table = BackendV1()
        context = ctypes.c_void_p(7)
        with self.assertRaisesRegex(FoveaKVError, "struct_size"):
            FoveaKVDirect("", backend=table, backend_ctx=context)

        table.struct_size = ctypes.sizeof(table)
        table.abi_version = FOVEA_KV_BACKEND_ABI_V1
        table.capabilities = FOVEA_KV_CAP_PAGE_TABLE
        table.name = b"python-test"
        destroyed = []

        def describe(_, model, arch):
            model.contents.n_layer = arch.contents.n_layer = 1
            model.contents.n_embd = model.contents.vocab_size = 2
            return 0

        functions = dict(BackendV1._fields_)
        table.describe = functions["describe"](describe)
        table.destroy = functions["destroy"](destroyed.append)
        for field in ("tokenize", "detokenize", "encode", "release_page", "page_bytes",
                      "mount", "unmount", "clear", "reset", "forward", "sample"):
            setattr(table, field, functions[field](lambda *_: 0))
        with FoveaKVDirect("", backend=table, backend_ctx=context) as driver:
            self.assertEqual(driver.backend_name(), "python-test")
            self.assertEqual(driver.backend_caps(), FOVEA_KV_CAP_PAGE_TABLE)
            with self.assertRaises(FoveaKVError) as raised:
                driver.pool_set_beta("page", 0)
            self.assertEqual(raised.exception.status, FoveaKVStatus.ERR_UNSUPPORTED)
        self.assertEqual(destroyed, [7])
