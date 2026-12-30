"""Deep Agents middleware that carries and logs the worker -> orchestrator handoff.

Both arms run the same stock `SubAgent` graph with the same two middleware. Only
`latent` differs:

- text: the worker's final message becomes the `ToolMessage`, as Deep Agents does by default.
- latent: the worker's final message is replaced by a stub, and a post-outer-link bundle
  travels on the `handoffs` state key. At each orchestrator model call the bundle is
  spliced into the prompt right after its stub, so it stays in context on later turns
  just as the text would.

`handoffs` must not be marked `OmitFromOutput` or `PrivateStateAttr`: either would strip
it from the state the worker returns (`PLAN.md` §11).
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, NotRequired

import torch
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import AgentState, PrivateStateAttr
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.types import Command

from .handoff_log import LATENT_STUB_TEXT, HandoffLog
from .hf_chat_model import LATENT_SLOT, render_prompt_text
from .instrumentation import RunMetrics
from .latent_backend import LatentBundle, LatentRecursiveBackend


@dataclass(eq=False)
class Handoff:
    """What a finished worker returns on graph state."""

    handoff_id: str
    text: str
    prompt_tokens: int
    completion_tokens: int
    wall_clock_seconds: float
    bundle: LatentBundle | None = None


def _merge_handoffs(left: dict[str, Handoff] | None, right: dict[str, Handoff] | None) -> dict[str, Handoff]:
    return {**(left or {}), **(right or {})}


class HandoffState(AgentState):
    handoffs: NotRequired[Annotated[dict[str, Handoff], _merge_handoffs]]
    worker_started_at: NotRequired[Annotated[float, PrivateStateAttr]]


class WorkerHandoffMiddleware(AgentMiddleware):
    """Packages the worker's result when it finishes."""

    state_schema = HandoffState

    def __init__(
        self,
        backend: LatentRecursiveBackend,
        *,
        latent: bool,
        latent_steps: int,
        system_prompt: str,
        metrics: RunMetrics | None = None,
    ) -> None:
        super().__init__()
        self._backend = backend
        self._latent = latent
        self._latent_steps = latent_steps
        self._system_prompt = system_prompt
        self._metrics = metrics

    def before_agent(self, state: Any, runtime: Any) -> dict[str, Any]:
        return {"worker_started_at": time.perf_counter()}

    def after_agent(self, state: Any, runtime: Any) -> dict[str, Any]:
        messages = state["messages"]
        replies = [m for m in messages if isinstance(m, AIMessage)]
        usage = [m.usage_metadata for m in replies if m.usage_metadata]
        update: dict[str, Any] = {}
        bundle = None
        if self._latent:
            transcript = render_prompt_text(
                self._backend.endpoints["worker"].tokenizer, [SystemMessage(self._system_prompt), *messages]
            )
            bundle = self._backend.produce_handoff(
                "worker",
                "orchestrator",
                transcript,
                latent_steps=self._latent_steps,
                metrics=self._metrics,
                rendered=True,
            )
            # Deep Agents returns the last non-empty AI message as the ToolMessage.
            update["messages"] = [AIMessage(LATENT_STUB_TEXT)]
        handoff = Handoff(
            handoff_id=uuid.uuid4().hex,
            text=next((m.text for m in reversed(replies) if m.text.strip()), ""),
            prompt_tokens=sum(u["input_tokens"] for u in usage),
            completion_tokens=sum(u["output_tokens"] for u in usage),
            wall_clock_seconds=time.perf_counter() - state["worker_started_at"],
            bundle=bundle,
        )
        return {**update, "handoffs": {handoff.handoff_id: handoff}}


class OrchestratorHandoffMiddleware(AgentMiddleware):
    """Logs each `task` result and, in the latent arm, injects its bundle."""

    state_schema = HandoffState

    def __init__(self, log: HandoffLog, *, latent: bool, output_dir: Path) -> None:
        super().__init__()
        self._log = log
        self._latent = latent
        self._output_dir = output_dir

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        if request.tool_call["name"] != "task":
            return handler(request)
        rounds = sum(
            isinstance(m, AIMessage) and any(c["name"] == "task" for c in m.tool_calls)
            for m in request.state["messages"]
        )
        boundary = {
            "round_index": rounds - 1,
            "task_description": str(request.tool_call["args"].get("description", "")),
        }
        try:
            result = handler(request)
        except Exception as exc:
            self._log.add(
                handoff_id=uuid.uuid4().hex, error={"type": type(exc).__name__, "message": str(exc)[:500]}, **boundary
            )
            raise
        if not isinstance(result, Command):
            return result  # An unknown subagent name: no worker ran.

        known = request.state.get("handoffs") or {}
        new = {k: v for k, v in result.update.get("handoffs", {}).items() if k not in known}
        if len(new) != 1:
            raise RuntimeError(f"expected one new handoff from a task call, got {len(new)}")
        ((handoff_id, handoff),) = new.items()
        self._log.add(
            handoff_id=handoff_id,
            text_handoff=handoff.text,
            prompt_tokens=handoff.prompt_tokens,
            completion_tokens=handoff.completion_tokens,
            wall_clock_seconds=handoff.wall_clock_seconds,
            **boundary,
            **(self._latent_fields(handoff_id, handoff.bundle) if self._latent else {}),
        )
        (message,) = result.update["messages"]
        tagged = message.model_copy(
            update={"additional_kwargs": {**message.additional_kwargs, "handoff_id": handoff_id}}
        )
        return Command(update={**result.update, "handoffs": new, "messages": [tagged]})

    def _latent_fields(self, handoff_id: str, bundle: LatentBundle) -> dict[str, Any]:
        relative = Path("latents") / f"{handoff_id}.pt"
        (self._output_dir / "latents").mkdir(parents=True, exist_ok=True)
        torch.save(bundle.tensor.cpu(), self._output_dir / relative)
        direct = bundle.cos_in_out_mode == "direct"
        return {
            "outer_link_key": bundle.edge_key,
            "latent_shape": list(bundle.tensor.shape),
            "latent_norm": bundle.latent_norm,
            "latent_artifact_path": str(relative),
            "cos_in_out": bundle.cos_in_out if direct else None,
            "cos_in_out_null_reason": None if direct else "source and target hidden widths differ",
            "effective_latent_steps": int(bundle.tensor.size(0)),
            "receiver_consumed_latent": False,
            "gpu_seconds": bundle.gpu_seconds,
        }

    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        messages: list[Any] = []
        delivered: list[Handoff] = []
        for message in request.messages:
            handoff_id = message.additional_kwargs.get("handoff_id") if isinstance(message, ToolMessage) else None
            if handoff_id is not None:
                record = self._log.get(handoff_id)
                if record.text_handoff_seen_by_receiver is None:
                    record.text_handoff_seen_by_receiver = message.text
                if self._latent:
                    if message.text != LATENT_STUB_TEXT:
                        raise RuntimeError("the latent arm's ToolMessage must hold only the stub")
                    delivered.append(request.state["handoffs"][handoff_id])
                    message = message.model_copy(update={"content": f"{message.text}\n{LATENT_SLOT}"})
            messages.append(message)
        if not delivered:
            return handler(request)

        bundles = [h.bundle.tensor for h in delivered]
        response = handler(
            request.override(
                messages=messages, model_settings={**request.model_settings, "latent_bundles": bundles}
            )
        )
        injected = response.result[-1].response_metadata.get("latent_rows_injected", 0)
        if injected != sum(b.size(0) for b in bundles):
            raise RuntimeError(f"receiver injected {injected} latent rows, expected {sum(b.size(0) for b in bundles)}")
        for handoff in delivered:
            self._log.get(handoff.handoff_id).receiver_consumed_latent = True
        return response
