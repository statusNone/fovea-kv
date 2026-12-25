# SPDX-License-Identifier: MIT
"""Exercise the stock loader with tiny zero-weight SWA and recurrent GGUFs."""
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from fovea_kv import DEFAULT_LIB_PATH, FoveaKVDirect, FoveaKVError


def fixture(path, arch, period=None):
    def string(value):
        return struct.pack("<Q", len(value)) + value.encode("ascii")

    def align(data):
        return data + bytes(-len(data) % 32)

    parameters = {
        "context_length": 512, "block_count": 2, "embedding_length": 32,
        "feed_forward_length": 64, "attention.head_count": 1,
        "attention.layer_norm_rms_epsilon": 1e-5, "vocab_size": 32,
    }
    layers = {"attn_norm.weight": (32,)}
    if arch == "gemma2":
        parameters["attention.sliding_window"] = 128
        if period is not None:
            parameters["attention.sliding_window_pattern"] = period
        for name in ["attn_q", "attn_k", "attn_v", "attn_output"]:
            layers[name + ".weight"] = (32, 32)
        for name in ["post_attention_norm", "ffn_norm", "post_ffw_norm"]:
            layers[name + ".weight"] = (32,)
        layers.update({"ffn_gate.weight": (32, 64), "ffn_up.weight": (32, 64),
                       "ffn_down.weight": (64, 32)})
    else:
        parameters.update({"ssm.conv_kernel": 4, "ssm.inner_size": 64,
                           "ssm.state_size": 16, "ssm.time_step_rank": 2})
        layers.update({"ssm_in.weight": (32, 128), "ssm_conv1d.weight": (4, 64),
                       "ssm_conv1d.bias": (64,), "ssm_x.weight": (64, 34),
                       "ssm_dt.weight": (2, 64), "ssm_dt.bias": (64,), "ssm_a": (16, 64),
                       "ssm_d": (64,), "ssm_out.weight": (64, 32)})
    tensors = {"token_embd.weight": (32, 32), "output_norm.weight": (32,)}
    for layer in range(2):
        tensors.update({f"blk.{layer}.{name}": dims for name, dims in layers.items()})
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(parameters) + 2)
    for key, value in [("general.architecture", arch), ("tokenizer.ggml.model", "none")]:
        header += string(key) + struct.pack("<I", 8) + string(value)
    for key, value in parameters.items():
        header += string(arch + "." + key)
        header += struct.pack("<II", 4, value) if isinstance(value, int) else struct.pack("<If", 6, value)
    data = b""
    for name, dims in tensors.items():
        header += string(name) + struct.pack("<I", len(dims))
        header += struct.pack("<" + "Q" * len(dims) + "IQ", *dims, 0, len(data))
        data = align(data + bytes(4 * math.prod(dims)))
    path.write_bytes(align(header) + data)


class ArchitectureTests(unittest.TestCase):
    def test_unsupported(self):
        with tempfile.TemporaryDirectory() as folder:
            for arch, period, reason in [("gemma2", 0, "unsupported attention layout"),
                                         ("gemma2", 2, "lacks a tokenizer"),
                                         ("mamba", None, "pure recurrent")]:
                with self.subTest(arch=arch):
                    model = Path(folder) / (arch + ".gguf")
                    fixture(model, arch, period)
                    cli = DEFAULT_LIB_PATH.resolve().with_name("fovea-calibrate")
                    run = subprocess.run([cli, model, "--json"], capture_output=True, cwd=folder)
                    self.assertEqual(run.returncode, 1, run.stderr)
                    report = json.loads(run.stdout)
                    self.assertIs(report["compatible"], False)
                    self.assertIn(reason, report["reason"], run.stderr)
                    with self.assertRaisesRegex(FoveaKVError, reason):
                        FoveaKVDirect(model)
                    self.assertFalse(list(Path(folder).glob("*.json")))
