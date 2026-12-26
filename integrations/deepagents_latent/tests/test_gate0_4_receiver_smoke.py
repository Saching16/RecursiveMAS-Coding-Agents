"""End-to-end unit tests for Gate 0.4 receiver smoke CLI (`gate0_4_receiver_smoke.py`).

Run with: .venv/bin/python -m unittest discover -s integrations/deepagents_latent/tests -p 'test_*.py' -v
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import tempfile
import unittest

_INTEGRATIONS_DIR = str(pathlib.Path(__file__).resolve().parents[2])
if _INTEGRATIONS_DIR not in sys.path:
    sys.path.insert(0, _INTEGRATIONS_DIR)

from deepagents_latent.scripts import gate0_4_receiver_smoke as gate04

REQUIRED_ARTIFACT_KEYS = (
    "latent_shape",
    "latent_norm",
    "cos_in_out",
    "receiver_injection_delta",
    "dtype",
    "device",
    "seed",
    "all_finite",
)


class Gate04ReceiverSmokeTests(unittest.TestCase):
    def test_cli_smoke_emits_valid_json_with_nonzero_receiver_delta(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gate04_test_") as tmp:
            out_path = pathlib.Path(tmp) / "smoke_results.json"
            rc = gate04.main(
                [
                    "--smoke",
                    "--seed",
                    "42",
                    "--latent_steps",
                    "4",
                    "--max_new_tokens",
                    "6",
                    "--output_json",
                    str(out_path),
                    "--quiet",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_path.is_file())

            payload = json.loads(out_path.read_text(encoding="utf-8"))
            for key in REQUIRED_ARTIFACT_KEYS:
                self.assertIn(key, payload, f"missing required JSON key: {key}")

            self.assertTrue(payload["all_finite"])
            self.assertEqual(payload["latent_shape"], [4, 48])
            self.assertEqual(payload["dtype"], "float32")
            self.assertEqual(payload["device"], "cpu")
            self.assertEqual(payload["seed"], 42)
            self.assertTrue(math.isfinite(payload["latent_norm"]))
            self.assertGreater(payload["latent_norm"], 0.0)
            self.assertTrue(math.isfinite(payload["cos_in_out"]))
            self.assertTrue(math.isfinite(payload["receiver_injection_delta"]))
            self.assertGreater(
                payload["receiver_injection_delta"],
                0.0,
                "receiver logits must measurably shift under latent injection (no silent text fallback)",
            )
            self.assertGreater(payload["receiver_generated_tokens"], 0)

    def test_same_hidden_dim_uses_direct_cos_in_out(self) -> None:
        payload = gate04.run_smoke_probe(
            seed=7,
            latent_steps=3,
            sender_hidden=32,
            receiver_hidden=32,
            max_new_tokens=4,
        )
        self.assertTrue(payload["all_finite"])
        self.assertEqual(payload["cos_in_out_mode"], "direct")
        self.assertEqual(payload["latent_shape"], [3, 32])
        self.assertTrue(math.isfinite(payload["cos_in_out"]))
        self.assertGreater(payload["receiver_injection_delta"], 0.0)

    def test_deterministic_with_fixed_seed(self) -> None:
        r1 = gate04.run_smoke_probe(seed=42, latent_steps=3, max_new_tokens=4)
        r2 = gate04.run_smoke_probe(seed=42, latent_steps=3, max_new_tokens=4)
        self.assertEqual(r1["latent_norm"], r2["latent_norm"])
        self.assertEqual(r1["cos_in_out"], r2["cos_in_out"])
        self.assertEqual(r1["receiver_injection_delta"], r2["receiver_injection_delta"])


if __name__ == "__main__":
    unittest.main()
