"""Unit tests for the Exp 0 handoff schema."""

from __future__ import annotations

import pathlib
import re
import sys
import unittest

_INTEGRATIONS_DIR = str(pathlib.Path(__file__).resolve().parents[2])
if _INTEGRATIONS_DIR not in sys.path:
    sys.path.insert(0, _INTEGRATIONS_DIR)

from deepagents_latent.handoff_log import (
    LATENT_FIELDS,
    LATENT_STUB_TEXT,
    REQUIRED_FIELDS,
    HandoffRecord,
    validate_handoff_records,
)

PROTOCOL = pathlib.Path(__file__).resolve().parents[3] / "experiments" / "exp0-harness-spike.md"


def _record(condition: str = "latent_da", **changes) -> dict:
    record = {
        "handoff_id": "h0", "run_id": "r", "task_id": "t", "condition": condition, "binding": "mixture_pair",
        "arm_config": {"latent_steps": 4, "text_budget_tokens": None, "toolmessage_mode": "stub", "seed": 42},
        "source_role": "worker", "target_role": "orchestrator", "source_model": "a", "target_model": "b",
        "handoff_index": 0, "round_index": 0, "fixture_hash": "f", "text_handoff": "done",
        "text_handoff_seen_by_receiver": LATENT_STUB_TEXT if condition == "latent_da" else "done",
        "prompt_tokens": 1, "completion_tokens": 1, "wall_clock_seconds": 0.1, "error": None,
        "outer_link_key": "outer_2s", "latent_shape": [4, 48], "latent_norm": 1.0, "latent_artifact_path": "x.pt",
        "cos_in_out": 0.1, "effective_latent_steps": 4, "receiver_consumed_latent": True,
    }  # fmt: skip
    return {**record, **changes}


class HandoffSchemaTests(unittest.TestCase):
    def test_fields_match_the_protocol_table(self) -> None:
        section = PROTOCOL.read_text(encoding="utf-8").split("## Handoff Log Schema")[1].split("\n## ")[0]
        required, latent = set(), set()
        for line in section.splitlines():
            if not line.startswith("| `"):
                continue
            _, names, need, *_ = line.split("|")
            {"yes": required, "latent only": latent}.get(need.strip(), set()).update(re.findall(r"`(\w+)`", names))
        self.assertEqual(set(REQUIRED_FIELDS), required)
        self.assertEqual(set(LATENT_FIELDS), latent)
        self.assertLessEqual(required | latent, set(HandoffRecord.__dataclass_fields__))

    def test_accepts_valid_records(self) -> None:
        self.assertEqual(validate_handoff_records([_record()], condition="latent_da"), [])
        self.assertEqual(validate_handoff_records([_record("text_da")], condition="text_da"), [])
        crashed = _record(error={"type": "OOM"}, latent_shape=None, text_handoff=None)
        self.assertEqual(validate_handoff_records([crashed], condition="latent_da"), [])

    def test_rejects_each_violation(self) -> None:
        cases = {
            "receiver did not consume": {"receiver_consumed_latent": False},
            "text other than the stub": {"text_handoff_seen_by_receiver": "done"},
            "never saw": {"text_handoff_seen_by_receiver": None},
            "8 requested": {"arm_config": {**_record()["arm_config"], "latent_steps": 8}},
            "disagrees with effective": {"latent_shape": [3, 48]},
            "cos_in_out is not finite": {"cos_in_out": float("nan")},
            "null without a reason": {"cos_in_out": None},
            "fixture_hash is empty": {"fixture_hash": ""},
            "arm_config must have": {"arm_config": {}},
            "expected 0": {"handoff_index": 1},
        }
        for message, change in cases.items():
            with self.subTest(message):
                errors = validate_handoff_records([_record(**change)], condition="latent_da")
                self.assertEqual(len(errors), 1, errors)
                self.assertIn(message, errors[0])
        truncated = _record("text_da", text_handoff_seen_by_receiver="do")
        self.assertIn("differs", validate_handoff_records([truncated], condition="text_da")[0])
        self.assertEqual(validate_handoff_records([], condition="text_da"), ["no handoff records present"])
        self.assertIn("missing", validate_handoff_records([{}], condition="text_da")[0])
        missing_file = validate_handoff_records([_record()], condition="latent_da", artifact_root=pathlib.Path("/nope"))
        self.assertIn("artifact is missing", missing_file[0])


if __name__ == "__main__":
    unittest.main()
