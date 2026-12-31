"""Unit tests for the Step 5b controls and both Binding A link directions."""

from __future__ import annotations

import pathlib
import sys
import unittest

_INTEGRATIONS_DIR = str(pathlib.Path(__file__).resolve().parents[2])
if _INTEGRATIONS_DIR not in sys.path:
    sys.path.insert(0, _INTEGRATIONS_DIR)

import torch

from deepagents_latent.controls import CASES, run_controls
from deepagents_latent.latent_backend import LatentRecursiveBackend


class ControlTests(unittest.TestCase):
    def setUp(self) -> None:
        self.backend = LatentRecursiveBackend.from_synthetic_smoke(latent_steps=3)

    def _run(self, reply) -> dict:
        self.backend.endpoints["orchestrator"].model.generate = lambda **kwargs: reply(kwargs["inputs_embeds"])
        return run_controls(self.backend, latent_steps=3, max_new_tokens=4)

    def test_gate_passes_when_output_depends_on_the_bundle(self) -> None:
        report = self._run(lambda embeds: (embeds.double().abs().sum() * 1e6).long().abs().remainder(200).reshape(1, 1) + 3)
        self.assertGreater(report["divergence_rate_own_vs_shuffled"], 0.5)
        self.assertGreater(report["divergence_rate_own_vs_null"], 0.5)
        self.assertTrue(report["gate_passed"])
        self.assertEqual(len(report["cases"]), len(CASES))

    def test_gate_fails_when_the_bundle_is_ignored(self) -> None:
        self.assertFalse(self._run(lambda embeds: torch.tensor([[7, 8]]))["gate_passed"])

    def test_gate_fails_when_only_the_row_count_matters(self) -> None:
        report = self._run(lambda embeds: torch.tensor([[embeds.size(1) % 200 + 3]]))
        self.assertEqual(report["divergence_rate_own_vs_null"], 1.0)
        self.assertEqual(report["divergence_rate_own_vs_shuffled"], 0.0)
        self.assertFalse(report["gate_passed"])

    def test_both_link_directions_match_the_receiver_width(self) -> None:
        for source, target, key in (("worker", "orchestrator", "outer_2s"), ("orchestrator", "worker", "outer_s2")):
            bundle = self.backend.produce_handoff(source, target, "Fix the parser.")
            self.assertEqual(bundle.edge_key, key)
            self.assertEqual(list(bundle.tensor.shape), [3, self.backend.endpoints[target].hidden_size])
            self.assertTrue(torch.isfinite(bundle.tensor).all())


if __name__ == "__main__":
    unittest.main()
