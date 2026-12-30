"""Exp 0 handoff log: the record schema in `experiments/exp0-harness-spike.md`, and its validation."""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

LATENT_STUB_TEXT = "result delivered via latent channel"
LATENT_CONDITIONS = ("latent_da", "latent_text_da", "shuffled_da")
VALID_CONDITIONS = ("text_da", "text_da_cap", *LATENT_CONDITIONS)

REQUIRED_FIELDS = (
    "handoff_id",
    "run_id",
    "task_id",
    "condition",
    "arm_config",
    "binding",
    "source_role",
    "target_role",
    "source_model",
    "target_model",
    "handoff_index",
    "round_index",
    "text_handoff",
    "text_handoff_seen_by_receiver",
    "fixture_hash",
    "prompt_tokens",
    "completion_tokens",
    "wall_clock_seconds",
    "error",
)
LATENT_FIELDS = (
    "outer_link_key",
    "latent_shape",
    "latent_norm",
    "latent_artifact_path",
    "cos_in_out",
    "effective_latent_steps",
    "receiver_consumed_latent",
)
ARM_CONFIG_KEYS = ("latent_steps", "text_budget_tokens", "toolmessage_mode", "seed")


@dataclass
class HandoffRecord:
    """One worker -> orchestrator delegation boundary."""

    handoff_id: str
    run_id: str
    task_id: str
    condition: str
    arm_config: dict[str, Any]
    binding: str
    source_role: str
    target_role: str
    source_model: str
    target_model: str
    handoff_index: int
    round_index: int
    fixture_hash: str
    task_description: str
    text_handoff: str | None = None
    # What the receiver's prompt held, read at its next model call. None until then.
    text_handoff_seen_by_receiver: str | None = None
    outer_link_key: str | None = None
    latent_shape: list[int] | None = None
    latent_norm: float | None = None
    # Relative to the directory that holds `handoffs.jsonl`.
    latent_artifact_path: str | None = None
    cos_in_out: float | None = None
    cos_in_out_null_reason: str | None = None
    effective_latent_steps: int | None = None
    receiver_consumed_latent: bool | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    wall_clock_seconds: float | None = None
    gpu_seconds: float | None = None
    error: dict[str, str] | None = None


class HandoffLog:
    """Collects one run's records. Parallel `task` calls may write from several threads."""

    def __init__(self, **run_fields: Any) -> None:
        self._run_fields = run_fields
        self._lock = threading.Lock()
        self.records: list[HandoffRecord] = []

    @property
    def arm_config(self) -> dict[str, Any]:
        return self._run_fields["arm_config"]

    def add(self, **fields: Any) -> HandoffRecord:
        with self._lock:
            record = HandoffRecord(handoff_index=len(self.records), **self._run_fields, **fields)
            self.records.append(record)
        return record

    def get(self, handoff_id: str) -> HandoffRecord:
        return next(r for r in self.records if r.handoff_id == handoff_id)

    def write_jsonl(self, path: Path) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for record in self.records:
                handle.write(json.dumps(asdict(record), sort_keys=True) + "\n")


def _is_finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _latent_errors(rec: Mapping[str, Any], artifact_root: Path | None) -> list[str]:
    errors: list[str] = []
    shape, steps = rec["latent_shape"], rec["effective_latent_steps"]
    if not (isinstance(shape, list) and len(shape) == 2 and all(_is_count(d) and d > 0 for d in shape)):
        errors.append(f"latent_shape must be [latent_steps, target_hidden], got {shape!r}")
    elif shape[0] != steps:
        errors.append(f"latent_shape {shape} disagrees with effective_latent_steps={steps!r}")
    if steps != rec["arm_config"].get("latent_steps"):
        errors.append(f"effective_latent_steps={steps!r} but {rec['arm_config'].get('latent_steps')!r} requested")
    if not _is_finite(rec["latent_norm"]):
        errors.append(f"latent_norm is not finite: {rec['latent_norm']!r}")
    if rec["cos_in_out"] is None:
        if not rec.get("cos_in_out_null_reason"):
            errors.append("cos_in_out is null without a reason")
    elif not _is_finite(rec["cos_in_out"]):
        errors.append(f"cos_in_out is not finite: {rec['cos_in_out']!r}")
    if not rec["outer_link_key"]:
        errors.append("outer_link_key is empty")
    if rec["receiver_consumed_latent"] is not True:
        errors.append("receiver did not consume the latent bundle")
    path = rec["latent_artifact_path"]
    if not path or (artifact_root is not None and not (artifact_root / path).is_file()):
        errors.append(f"latent artifact is missing: {path!r}")
    return errors


def validate_handoff_records(
    records: Sequence[Mapping[str, Any]],
    *,
    condition: str,
    expected_count: int | None = None,
    artifact_root: Path | None = None,
) -> list[str]:
    """Return every schema violation, or an empty list when the log is usable downstream."""
    if not records:
        return ["no handoff records present"]
    errors: list[str] = []
    if expected_count is not None and len(records) != expected_count:
        errors.append(f"expected {expected_count} handoffs, got {len(records)}")
    if len({r.get("handoff_id") for r in records}) != len(records):
        errors.append("handoff_id values are not unique")

    latent = condition in LATENT_CONDITIONS
    for pos, rec in enumerate(records):
        required = REQUIRED_FIELDS + (LATENT_FIELDS if latent else ())
        missing = [f for f in required if f not in rec]
        if missing:
            errors.append(f"record[{pos}] missing required fields: {missing}")
            continue
        found: list[str] = []
        if rec["condition"] != condition or condition not in VALID_CONDITIONS:
            found.append(f"invalid condition {rec['condition']!r}")
        for name in (
            "handoff_id", "run_id", "task_id", "binding", "source_role", "target_role",
            "source_model", "target_model", "fixture_hash",
        ):  # fmt: skip
            if not isinstance(rec[name], str) or not rec[name].strip():
                found.append(f"{name} is empty")
        if not isinstance(rec["arm_config"], Mapping) or any(k not in rec["arm_config"] for k in ARM_CONFIG_KEYS):
            found.append(f"arm_config must have {list(ARM_CONFIG_KEYS)}")
        elif rec["handoff_index"] != pos:
            found.append(f"handoff_index={rec['handoff_index']!r}, expected {pos}")
        elif not _is_count(rec["round_index"]):
            found.append(f"invalid round_index={rec['round_index']!r}")
        elif rec["error"] is not None:
            # A crashed delegation has no result to describe.
            if not isinstance(rec["error"], Mapping) or not rec["error"].get("type"):
                found.append("error must be null or an object with a type")
        else:
            if not isinstance(rec["text_handoff"], str) or (not latent and not rec["text_handoff"].strip()):
                found.append("text_handoff is empty")
            seen = rec["text_handoff_seen_by_receiver"]
            if not isinstance(seen, str):
                found.append("the receiver never saw this handoff")
            elif condition == "latent_da" and seen != LATENT_STUB_TEXT:
                found.append("the latent arm showed the receiver text other than the stub")
            elif condition == "text_da" and seen != rec["text_handoff"].rstrip():
                found.append("the receiver saw text that differs from text_handoff")
            for name in ("prompt_tokens", "completion_tokens"):
                if not _is_count(rec[name]):
                    found.append(f"invalid {name}={rec[name]!r}")
            if not _is_finite(rec["wall_clock_seconds"]):
                found.append(f"invalid wall_clock_seconds={rec['wall_clock_seconds']!r}")
            if latent:
                found.extend(_latent_errors(rec, artifact_root))
        errors.extend(f"record[{pos}] {message}" for message in found)
    return errors
