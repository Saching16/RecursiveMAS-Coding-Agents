"""End-to-end unit tests for Exp 0 harness runner (`run_exp0.py`) and handoff schema validation.

Run with: .venv/bin/python -m unittest discover -s integrations/deepagents_latent/tests -p 'test_*.py' -v
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import shutil
import sys
import tempfile
import unittest
from unittest import mock

_INTEGRATIONS_DIR = str(pathlib.Path(__file__).resolve().parents[2])
if _INTEGRATIONS_DIR not in sys.path:
    sys.path.insert(0, _INTEGRATIONS_DIR)

from deepagents_latent import run_exp0
from deepagents_latent.latent_middleware import (
    LATENT_STUB_TEXT,
    REQUIRED_HANDOFF_FIELDS,
    validate_handoff_records,
)


def _snapshot_tree(root: pathlib.Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    }


class Exp0HarnessTests(unittest.TestCase):
    def test_shared_graph_config_differs_only_in_delegation_backend(self) -> None:
        text_cfg = run_exp0.build_shared_graph_config("text_da")
        latent_cfg = run_exp0.build_shared_graph_config("latent_da")

        self.assertNotEqual(text_cfg["delegation_backend"], latent_cfg["delegation_backend"])
        text_rest = {k: v for k, v in text_cfg.items() if k != "delegation_backend"}
        latent_rest = {k: v for k, v in latent_cfg.items() if k != "delegation_backend"}
        self.assertEqual(text_rest, latent_rest)
        self.assertEqual(text_cfg["roles"], ["plan", "implement", "review"])
        self.assertEqual(text_cfg["transitions"], [["plan", "implement"], ["implement", "review"]])

    def test_run_exp0_text_da_and_latent_da_smoke_and_fixture_isolation(self) -> None:
        before_fixture = _snapshot_tree(run_exp0.GOLDEN_REPO_DIR)

        with tempfile.TemporaryDirectory(prefix="exp0_smoke_test_") as tmp:
            tmp_path = pathlib.Path(tmp)
            text_out = tmp_path / "text_da"
            latent_out = tmp_path / "latent_da"

            rc_text = run_exp0.main(
                [
                    "--condition",
                    "text_da",
                    "--smoke",
                    "--output_dir",
                    str(text_out),
                    "--seed",
                    "42",
                    "--device",
                    "cpu",
                    "--max_new_tokens",
                    "6",
                    "--quiet",
                ]
            )
            self.assertEqual(rc_text, 0)

            rc_latent = run_exp0.main(
                [
                    "--condition",
                    "latent_da",
                    "--smoke",
                    "--output_dir",
                    str(latent_out),
                    "--seed",
                    "42",
                    "--device",
                    "cpu",
                    "--latent_steps",
                    "3",
                    "--max_new_tokens",
                    "6",
                    "--quiet",
                ]
            )
            self.assertEqual(rc_latent, 0)

            # Verify text_da artifacts & handoff log schema.
            text_summary = json.loads((text_out / "run_summary.json").read_text(encoding="utf-8"))
            self.assertTrue(text_summary["schema_valid"])
            self.assertEqual(text_summary["schema_errors"], [])
            self.assertEqual(text_summary["handoff_count"], 2)
            self.assertEqual(text_summary["test_result"]["total_tests"], 8)
            self.assertEqual(
                text_summary["test_result"]["failures"] + text_summary["test_result"]["errors"], 3
            )
            self.assertIn("sandbox", text_summary["test_result"]["sandbox_mode"])

            text_records = [
                json.loads(line)
                for line in (text_out / "handoffs.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(
                validate_handoff_records(
                    text_records,
                    expected_condition="text_da",
                    expected_transitions=run_exp0.TRANSITIONS,
                ),
                [],
            )
            for rec in text_records:
                for field in REQUIRED_HANDOFF_FIELDS:
                    self.assertIn(field, rec)
                self.assertTrue(rec["text_handoff"].strip())
                self.assertIsNone(rec["latent_shape"])

            # Verify latent_da artifacts & handoff log schema.
            latent_summary = json.loads((latent_out / "run_summary.json").read_text(encoding="utf-8"))
            self.assertTrue(latent_summary["schema_valid"])
            self.assertEqual(latent_summary["schema_errors"], [])
            self.assertEqual(latent_summary["handoff_count"], 2)
            self.assertGreater(latent_summary["injection_deltas"]["plan->implement"], 0.0)
            self.assertGreater(latent_summary["injection_deltas"]["implement->review"], 0.0)

            latent_records = [
                json.loads(line)
                for line in (latent_out / "handoffs.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(
                validate_handoff_records(
                    latent_records,
                    expected_condition="latent_da",
                    expected_transitions=run_exp0.TRANSITIONS,
                ),
                [],
            )
            for rec in latent_records:
                self.assertEqual(rec["text_handoff"], LATENT_STUB_TEXT)
                self.assertIsInstance(rec["latent_shape"], list)
                self.assertEqual(rec["latent_shape"][0], 3)
                self.assertTrue(math.isfinite(rec["latent_norm"]))
                self.assertGreater(rec["latent_norm"], 0.0)
                self.assertTrue(math.isfinite(rec["cos_in_out"]))

        after_fixture = _snapshot_tree(run_exp0.GOLDEN_REPO_DIR)
        self.assertEqual(before_fixture, after_fixture, "golden fixture must never be mutated")

    def test_every_role_prompt_lists_the_tools_in_both_arms(self) -> None:
        for condition in ("text_da", "latent_da"):
            prompts: list[str] = []

            def record(*args, **kwargs):
                result = original(*args, **kwargs)
                prompts.append(result.llm_output["rendered_prompt"])
                return result

            original = run_exp0.generate_bound
            with self.subTest(condition=condition), tempfile.TemporaryDirectory() as tmp:
                with mock.patch.object(run_exp0, "generate_bound", record):
                    run_exp0.run_exp0(
                        condition, smoke=True, output_dir=pathlib.Path(tmp), latent_steps=2, max_new_tokens=2
                    )
                self.assertEqual(len(prompts), len(run_exp0.ROLES))
                for prompt in prompts:
                    for tool in run_exp0.TOOL_NAMES:
                        self.assertIn(f'"name": "{tool}"', prompt)

    def test_sandboxed_env_strips_secrets_and_runs_golden_tests(self) -> None:
        os.environ["RMAS_FAKE_API_SECRET_TOKEN"] = "super-secret-value"
        try:
            with tempfile.TemporaryDirectory(prefix="exp0_sbx_env_") as tmp:
                ws = pathlib.Path(tmp) / "repo"
                shutil.copytree(run_exp0.GOLDEN_REPO_DIR, ws)
                sanitized = run_exp0._sanitized_subprocess_env(pathlib.Path(tmp))
                self.assertNotIn("RMAS_FAKE_API_SECRET_TOKEN", sanitized)
                self.assertEqual(sanitized["PYTHONNOUSERSITE"], "1")

                res = run_exp0.run_sandboxed_tests(ws, timeout_seconds=15)
                self.assertEqual(res["total_tests"], 8)
                self.assertFalse(res["passed"])
                self.assertFalse(res["timed_out"])
                if sys.platform == "darwin" and pathlib.Path("/usr/bin/sandbox-exec").is_file():
                    self.assertIn(
                        res["sandbox_mode"],
                        ("macos_sandbox_exec", "sanitized_subprocess_fallback"),
                    )
        finally:
            os.environ.pop("RMAS_FAKE_API_SECRET_TOKEN", None)

    def test_validate_handoff_records_rejects_invalid_entries(self) -> None:
        bad_text = [
            {
                "run_id": "r1",
                "task_id": "t1",
                "condition": "text_da",
                "source_role": "plan",
                "target_role": "implement",
                "handoff_index": 0,
                "text_handoff": "   ",
                "latent_shape": None,
                "latent_norm": None,
                "cos_in_out": None,
                "prompt_tokens": 5,
                "completion_tokens": 3,
                "wall_clock_seconds": 0.1,
                "gpu_seconds": None,
                "error": None,
            }
        ]
        self.assertTrue(validate_handoff_records(bad_text, expected_condition="text_da"))

        bad_latent = [
            {
                "run_id": "r1",
                "task_id": "t1",
                "condition": "latent_da",
                "source_role": "plan",
                "target_role": "implement",
                "handoff_index": 0,
                "text_handoff": LATENT_STUB_TEXT,
                "latent_shape": [4, 32],
                "latent_norm": 1.0,
                "cos_in_out": float("nan"),
                "prompt_tokens": 5,
                "completion_tokens": 3,
                "wall_clock_seconds": 0.1,
                "gpu_seconds": None,
                "error": None,
            }
        ]
        self.assertTrue(validate_handoff_records(bad_latent, expected_condition="latent_da"))


if __name__ == "__main__":
    unittest.main()
