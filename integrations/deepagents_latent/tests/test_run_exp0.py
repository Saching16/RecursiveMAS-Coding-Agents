"""End-to-end tests for the Exp 0 runner (`run_exp0.py`).

The graph tests need `integrations/deepagents_latent/requirements.txt` and are skipped without it.
"""

from __future__ import annotations

import importlib.util
import json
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

import torch

from deepagents_latent import hf_chat_model, run_exp0
from deepagents_latent.handoff_log import LATENT_STUB_TEXT

HAS_DEEPAGENTS = importlib.util.find_spec("deepagents") is not None


class RunnerTests(unittest.TestCase):
    def test_arms_differ_only_in_delegation_backend(self) -> None:
        text, latent = (run_exp0.build_graph_config(c) for c in run_exp0.CONDITIONS)
        self.assertEqual({k for k in text if text[k] != latent[k]}, {"delegation_backend"})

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


@unittest.skipUnless(HAS_DEEPAGENTS, "deepagents is not installed")
class GraphTests(unittest.TestCase):
    def setUp(self) -> None:
        # Import before `_run` patches the renderer, or the middleware would bind the patched one.
        import deepagents_latent.graph  # noqa: F401

        tmp = tempfile.TemporaryDirectory(prefix="exp0_test_")
        self.addCleanup(tmp.cleanup)
        self.out = pathlib.Path(tmp.name)

    def _run(self, condition: str, **kwargs) -> tuple[dict, list[dict], list[str]]:
        """Run one arm. Returns its summary, its handoff records and every prompt a model saw."""
        prompts: list[str] = []

        def record(*args, **kw):
            prompts.append(render(*args, **kw))
            return prompts[-1]

        render = hf_chat_model.render_prompt_text
        with mock.patch.object(hf_chat_model, "render_prompt_text", record):
            summary = run_exp0.run_exp0(condition, smoke=True, output_dir=self.out / condition, **kwargs)
        lines = (self.out / condition / "handoffs.jsonl").read_text(encoding="utf-8").splitlines()
        return summary, [json.loads(line) for line in lines], prompts

    def test_both_arms_complete_with_valid_logs(self) -> None:
        before = run_exp0.hash_fixture(run_exp0.GOLDEN_REPO_DIR)
        runs = {c: self._run(c, latent_steps=3) for c in run_exp0.CONDITIONS}
        for condition, (summary, records, _) in runs.items():
            with self.subTest(condition):
                self.assertIsNone(summary["crash"])
                self.assertEqual(summary["schema_errors"], [])
                self.assertTrue(summary["metrics"]["delegated"])
                self.assertTrue(summary["test_result"]["passed"])
                self.assertEqual(summary["diff_changed_files"], ["srcpkg/report.py", "srcpkg/stats.py"])
                self.assertEqual([r["round_index"] for r in records], [0, 1])
                self.assertEqual({r["fixture_hash"] for r in records}, {before})
                self.assertIn("mebibytes per second", records[0]["text_handoff"])
                calls = summary["metrics"]["calls"]
                self.assertEqual((calls[0]["agent"], calls[0]["tool_calls"]), ("orchestrator", ["task"]))
                self.assertEqual({c["agent"] for c in calls}, {"orchestrator", "worker"})
                self.assertTrue(all(c["output_preview"] for c in calls if c["kind"] == "generate"))
        self.assertEqual(run_exp0.hash_fixture(run_exp0.GOLDEN_REPO_DIR), before)

        text_records, latent_records = runs["text_da"][1], runs["latent_da"][1]
        for record in text_records:
            self.assertEqual(record["text_handoff_seen_by_receiver"], record["text_handoff"])
        for record in latent_records:
            self.assertEqual(record["text_handoff_seen_by_receiver"], LATENT_STUB_TEXT)
            self.assertEqual(record["outer_link_key"], "outer_2s")
            saved = torch.load(self.out / "latent_da" / record["latent_artifact_path"], weights_only=True)
            self.assertEqual(list(saved.shape), [3, 48])

    def test_arms_give_the_models_the_same_prompts_except_the_handoff(self) -> None:
        text, latent = (self._run(c, latent_steps=2)[2] for c in run_exp0.CONDITIONS)
        self.assertEqual(len(text), len(latent))
        orchestrator = [i for i, p in enumerate(text) if '"name": "task"' in p]
        for index, prompt in enumerate(text):
            # Until the worker has returned, `task` is the orchestrator's only tool.
            self.assertEqual('"name": "run_tests"' in prompt, index != orchestrator[0])
            self.assertEqual('"name": "edit_file"' in prompt, index not in orchestrator)
        self.assertEqual(len(orchestrator), 4)
        for index, (a, b) in enumerate(zip(text, latent)):
            if index not in orchestrator[1:]:
                self.assertEqual(a, b)
        # Round two still carries the first bundle, as the text arm still carries the first message.
        self.assertEqual([latent[i].count(hf_chat_model.LATENT_SLOT) for i in orchestrator], [0, 1, 2, 2])
        for handoff in ("Added throughput_mib_s, in mebibytes", "summarize() now reports"):
            self.assertIn(handoff, text[orchestrator[-1]])
            self.assertFalse(any(handoff in latent[i] for i in orchestrator))
        # The default Deep Agents subagent would be an unlogged route.
        self.assertIn("\\n- worker: ", text[0])
        self.assertNotIn("\\n- general-purpose: ", text[0])

    def test_run_without_a_task_call_is_not_reported_as_delegated(self) -> None:
        scripts = {"orchestrator": ["I finished without the worker."], "worker": []}
        with mock.patch("deepagents_latent.smoke_models.golden_scripts", return_value=scripts):
            summary, records, _ = self._run("text_da")
        self.assertEqual(records, [])
        self.assertFalse(summary["metrics"]["delegated"])
        self.assertFalse(summary["schema_valid"])

    def test_orchestrator_cannot_edit_or_skip_delegation_and_arms_match_until_the_first_handoff(self) -> None:
        edit = "<tool_call>\n<function=edit_file>\n<parameter=file_path>\n/srcpkg/stats.py\n</parameter>\n</function>\n</tool_call>"
        tests = "<tool_call>\n<function=run_tests>\n</function>\n</tool_call>"
        prompts = {}
        for condition in run_exp0.CONDITIONS:
            scripts = {"orchestrator": [tests, edit, "Done."], "worker": []}
            with mock.patch("deepagents_latent.smoke_models.golden_scripts", return_value=scripts):
                summary, _, prompts[condition] = self._run(condition)
            self.assertIsNone(summary["crash"])
            self.assertEqual(summary["diff_changed_files"], [])
        self.assertIn("run_tests is not available. Available tools: task.", prompts["text_da"][1])
        self.assertIn("edit_file is not available", prompts["text_da"][2])
        self.assertEqual(prompts["text_da"], prompts["latent_da"])

    def test_failed_delegation_keeps_the_logs(self) -> None:
        with mock.patch(
            "deepagents_latent.latent_backend.LatentRecursiveBackend.produce_handoff",
            side_effect=FloatingPointError("NaN in rollout"),
        ):
            summary, records, _ = self._run("latent_da")
        self.assertEqual(summary["crash"]["type"], "FloatingPointError")
        self.assertEqual(records[0]["error"]["type"], "FloatingPointError")

    def test_model_call_limit_ends_the_run(self) -> None:
        summary, records, _ = self._run("text_da", max_model_calls=2)
        self.assertIsNone(summary["crash"])
        self.assertLessEqual(len(records), 2)


if __name__ == "__main__":
    unittest.main()
