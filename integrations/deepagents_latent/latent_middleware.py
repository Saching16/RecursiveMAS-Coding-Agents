"""Delegation-boundary middleware and schema-validated state transport for Exp 0.

Supports `text_da` (natural-language handoff) and `latent_da` (post-outer-link
latent bundle + minimal `ToolMessage` stub per `PLAN.md` §6).

Avoids the `PrivateStateAttr` trap (`PLAN.md` §11): `PrivateStateAttr` is
`OmitFromSchema(input=True, output=True)`, which causes LangGraph to silently
strip input keys passed to `.invoke()`. Instead, this module uses `OmitFromOutput`
when `langgraph` is installed and an explicit state container fallback otherwise,
ensuring callers can always pass latent bundles INTO a role/subagent while keeping
raw tensors out of serialized public outputs.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Annotated, Any, TypedDict

from .latent_backend import LatentBundle

LATENT_STUB_TEXT = "result delivered via latent channel"
VALID_CONDITIONS = ("text_da", "latent_da", "latent_plus_text_da")

REQUIRED_HANDOFF_FIELDS = (
    "run_id",
    "task_id",
    "condition",
    "source_role",
    "target_role",
    "handoff_index",
    "text_handoff",
    "latent_shape",
    "latent_norm",
    "cos_in_out",
    "prompt_tokens",
    "completion_tokens",
    "wall_clock_seconds",
    "gpu_seconds",
    "error",
)


class _FallbackOmitFromOutput:
    """Fallback metadata marker matching LangGraph's `OmitFromOutput` intent."""

    input: bool = False
    output: bool = True


def _resolve_omit_from_output() -> tuple[Any, bool]:
    for module_name in ("langgraph.channels", "langgraph.graph", "langgraph.types"):
        try:
            mod = __import__(module_name, fromlist=["OmitFromOutput"])
            marker = getattr(mod, "OmitFromOutput", None)
            if marker is not None:
                return marker, True
        except ImportError:
            continue
    return _FallbackOmitFromOutput, False


OmitFromOutput, HAS_LANGGRAPH_OMIT = _resolve_omit_from_output()


class DelegationStateSchema(TypedDict, total=False):
    """LangGraph-compatible state schema using `OmitFromOutput` (never `PrivateStateAttr`)."""

    condition: str
    messages: list[Any]
    text_handoffs: list[str]
    pending_latent_bundle: Annotated[Any, OmitFromOutput]
    handoff_records: list[dict[str, Any]]
    round_index: int


@dataclass
class HandoffRecord:
    """Exact Exp 0 handoff log record (`experiments/exp0-harness-spike.md` §Handoff Log Schema)."""

    run_id: str
    task_id: str
    condition: str
    source_role: str
    target_role: str
    handoff_index: int
    text_handoff: str
    latent_shape: list[int] | None
    latent_norm: float | None
    cos_in_out: float | None
    prompt_tokens: int
    completion_tokens: int
    wall_clock_seconds: float
    gpu_seconds: float | None
    error: str | None
    round_index: int = 0
    edge_key: str | None = None
    receiver_injection_delta: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DelegationState:
    """Explicit state container preserving latent inputs across `.invoke()` boundaries."""

    run_id: str
    task_id: str
    condition: str
    messages: list[Any] = field(default_factory=list)
    text_handoffs: list[str] = field(default_factory=list)
    pending_latent_bundle: LatentBundle | None = None
    handoff_records: list[HandoffRecord] = field(default_factory=list)
    round_index: int = 0

    def apply_input(self, incoming: Mapping[str, Any]) -> "DelegationState":
        """Accept caller-supplied state keys without silently dropping `pending_latent_bundle`."""
        if "messages" in incoming and incoming["messages"] is not None:
            self.messages = list(incoming["messages"])
        if "text_handoffs" in incoming and incoming["text_handoffs"] is not None:
            self.text_handoffs = list(incoming["text_handoffs"])
        if "pending_latent_bundle" in incoming:
            self.pending_latent_bundle = incoming["pending_latent_bundle"]
        if "round_index" in incoming and incoming["round_index"] is not None:
            self.round_index = int(incoming["round_index"])
        return self

    def to_public_output(self) -> dict[str, Any]:
        """Serialize state while omitting raw tensor payloads (`OmitFromOutput` semantics)."""
        return {
            "run_id": self.run_id,
            "task_id": self.task_id,
            "condition": self.condition,
            "text_handoffs": list(self.text_handoffs),
            "handoff_records": [r.to_dict() for r in self.handoff_records],
            "round_index": self.round_index,
        }


@dataclass
class ModelCallRequest:
    """Minimal `ModelRequest`-shaped carrier for `wrap_model_call` middleware."""

    messages: list[Any]
    state: DelegationState | dict[str, Any]
    kwargs: dict[str, Any] = field(default_factory=dict)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def validate_handoff_records(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_condition: str | None = None,
    expected_transitions: Sequence[tuple[str, str]] | None = None,
) -> list[str]:
    """Validate handoff records against `experiments/exp0-harness-spike.md` schema.

    Returns a list of human-readable error strings; an empty list means 100% valid.
    """
    errors: list[str] = []
    if not records:
        return ["no handoff records present"]

    prev_index = -1
    observed_transitions: list[tuple[str, str]] = []

    for pos, rec in enumerate(records):
        missing = [k for k in REQUIRED_HANDOFF_FIELDS if k not in rec]
        if missing:
            errors.append(f"record[{pos}] missing required fields: {missing}")
            continue

        cond = rec["condition"]
        if cond not in VALID_CONDITIONS:
            errors.append(f"record[{pos}] invalid condition: {cond!r}")
        if expected_condition is not None and cond != expected_condition:
            errors.append(f"record[{pos}] expected condition {expected_condition!r}, got {cond!r}")

        if not isinstance(rec["run_id"], str) or not rec["run_id"].strip():
            errors.append(f"record[{pos}] empty run_id")
        if not isinstance(rec["task_id"], str) or not rec["task_id"].strip():
            errors.append(f"record[{pos}] empty task_id")
        if not isinstance(rec["source_role"], str) or not rec["source_role"].strip():
            errors.append(f"record[{pos}] empty source_role")
        if not isinstance(rec["target_role"], str) or not rec["target_role"].strip():
            errors.append(f"record[{pos}] empty target_role")

        idx = rec["handoff_index"]
        if not isinstance(idx, int) or isinstance(idx, bool) or idx <= prev_index:
            errors.append(f"record[{pos}] non-monotonic handoff_index={idx!r} (prev={prev_index})")
        else:
            prev_index = idx

        observed_transitions.append((str(rec["source_role"]), str(rec["target_role"])))

        if not isinstance(rec["text_handoff"], str):
            errors.append(f"record[{pos}] text_handoff must be str")
        elif cond == "text_da" and not rec["text_handoff"].strip():
            errors.append(f"record[{pos}] text_handoff must be non-empty for text_da")
        elif cond == "latent_da" and not rec["text_handoff"].strip():
            errors.append(
                f"record[{pos}] text_handoff should record stub/reason when empty by design in latent_da"
            )

        if cond in ("latent_da", "latent_plus_text_da"):
            shape = rec["latent_shape"]
            if (
                not isinstance(shape, list)
                or not shape
                or not all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in shape)
            ):
                errors.append(f"record[{pos}] invalid latent_shape={shape!r} for {cond}")
            if not _is_finite_number(rec["latent_norm"]):
                errors.append(f"record[{pos}] non-finite latent_norm={rec['latent_norm']!r} for {cond}")
            if not _is_finite_number(rec["cos_in_out"]):
                errors.append(f"record[{pos}] non-finite cos_in_out={rec['cos_in_out']!r} for {cond}")

        for tok_field in ("prompt_tokens", "completion_tokens"):
            val = rec[tok_field]
            if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                errors.append(f"record[{pos}] invalid {tok_field}={val!r}")

        if not _is_finite_number(rec["wall_clock_seconds"]) or float(rec["wall_clock_seconds"]) < 0:
            errors.append(f"record[{pos}] invalid wall_clock_seconds={rec['wall_clock_seconds']!r}")

        gpu_s = rec["gpu_seconds"]
        if gpu_s is not None and (not _is_finite_number(gpu_s) or float(gpu_s) < 0):
            errors.append(f"record[{pos}] invalid gpu_seconds={gpu_s!r}")

        if rec["error"] is not None and not isinstance(rec["error"], (str, dict)):
            errors.append(f"record[{pos}] invalid error={rec['error']!r}")

    if expected_transitions is not None and observed_transitions != list(expected_transitions):
        errors.append(
            f"transitions mismatch: expected {list(expected_transitions)}, got {observed_transitions}"
        )

    return errors


class LatentDelegationMiddleware:
    """Bridges delegation state (`text_da` / `latent_da`) into model calls and handoff logs."""

    def __init__(self, condition: str) -> None:
        if condition not in VALID_CONDITIONS:
            raise ValueError(f"Unsupported condition: {condition!r}; expected one of {VALID_CONDITIONS}")
        self.condition = condition

    def emit_handoff(
        self,
        state: DelegationState,
        *,
        source_role: str,
        target_role: str,
        text_output: str,
        prompt_tokens: int,
        completion_tokens: int,
        wall_clock_seconds: float,
        latent_bundle: LatentBundle | None = None,
        gpu_seconds: float | None = None,
        error: str | None = None,
    ) -> HandoffRecord:
        """Record one delegation boundary and stage the payload for `target_role`."""
        handoff_index = len(state.handoff_records)

        if self.condition == "text_da":
            text_payload = text_output.strip() or f"[{source_role} -> {target_role} handoff]"
            state.text_handoffs.append(text_payload)
            state.pending_latent_bundle = None
            record = HandoffRecord(
                run_id=state.run_id,
                task_id=state.task_id,
                condition=self.condition,
                source_role=source_role,
                target_role=target_role,
                handoff_index=handoff_index,
                text_handoff=text_payload,
                latent_shape=None,
                latent_norm=None,
                cos_in_out=None,
                prompt_tokens=int(prompt_tokens),
                completion_tokens=int(completion_tokens),
                wall_clock_seconds=float(wall_clock_seconds),
                gpu_seconds=gpu_seconds,
                error=error,
                round_index=state.round_index,
            )
        else:
            if latent_bundle is None:
                raise ValueError(f"latent_bundle is required for condition={self.condition!r}")
            text_payload = (
                LATENT_STUB_TEXT
                if self.condition == "latent_da"
                else (text_output.strip() or LATENT_STUB_TEXT)
            )
            state.text_handoffs.append(text_payload)
            state.pending_latent_bundle = latent_bundle
            record = HandoffRecord(
                run_id=state.run_id,
                task_id=state.task_id,
                condition=self.condition,
                source_role=source_role,
                target_role=target_role,
                handoff_index=handoff_index,
                text_handoff=text_payload,
                latent_shape=list(latent_bundle.latent_shape),
                latent_norm=float(latent_bundle.latent_norm),
                cos_in_out=float(latent_bundle.cos_in_out),
                prompt_tokens=int(prompt_tokens),
                completion_tokens=int(completion_tokens),
                wall_clock_seconds=float(wall_clock_seconds + latent_bundle.wall_clock_seconds),
                gpu_seconds=latent_bundle.gpu_seconds if gpu_seconds is None else gpu_seconds,
                error=error,
                round_index=latent_bundle.round_index,
                edge_key=latent_bundle.edge_key,
            )

        state.handoff_records.append(record)
        return record

    def wrap_model_call(
        self,
        request: ModelCallRequest,
        handler: Callable[[ModelCallRequest], Any],
    ) -> Any:
        """Read `pending_latent_bundle` from `request.state` and bind it onto the model call."""
        bundle: LatentBundle | None
        if isinstance(request.state, DelegationState):
            bundle = request.state.pending_latent_bundle
        elif isinstance(request.state, Mapping):
            bundle = request.state.get("pending_latent_bundle")
        else:
            bundle = getattr(request.state, "pending_latent_bundle", None)

        if self.condition in ("latent_da", "latent_plus_text_da") and bundle is not None:
            request.kwargs["latent_bundle"] = bundle.tensor if isinstance(bundle, LatentBundle) else bundle

        response = handler(request)

        # Clear staged bundle after consumption so subsequent non-delegation calls don't reuse it.
        if isinstance(request.state, DelegationState):
            request.state.pending_latent_bundle = None
        elif isinstance(request.state, dict) and "pending_latent_bundle" in request.state:
            request.state["pending_latent_bundle"] = None

        return response

    @staticmethod
    def write_handoffs_jsonl(path: Path, records: Sequence[HandoffRecord | Mapping[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for rec in records:
                payload = rec.to_dict() if isinstance(rec, HandoffRecord) else dict(rec)
                handle.write(json.dumps(payload, sort_keys=True) + "\n")
