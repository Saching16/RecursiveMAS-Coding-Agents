"""The shared Exp 0 graph: a Deep Agents orchestrator with one `worker` subagent (Binding A)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from deepagents.profiles import GeneralPurposeSubagentProfile, HarnessProfile, register_harness_profile
from langchain.agents.middleware import AgentMiddleware, ModelCallLimitMiddleware
from langchain_core.messages import ToolMessage

from .handoff_log import HandoffLog
from .hf_chat_model import LOCAL_PROVIDER, LocalHFChatModel
from .instrumentation import RunMetrics
from .latent_backend import LatentRecursiveBackend
from .latent_middleware import OrchestratorHandoffMiddleware, WorkerHandoffMiddleware

# Without this, Deep Agents adds a second, unlogged subagent backed by the orchestrator's model.
register_harness_profile(
    LOCAL_PROVIDER, HarnessProfile(general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False))
)


def _has_delegated(state: Any) -> bool:
    """True once a `task` call has returned, i.e. the first handoff is in the conversation."""
    return any(isinstance(m, ToolMessage) and m.name == "task" for m in state.get("messages", ()))


class ToolAllowlistMiddleware(AgentMiddleware):
    """Shows the model only the allowed tools, and rejects calls to any other.

    With `before_first_handoff`, only those tools are allowed until a `task` call has returned.
    """

    def __init__(self, allowed: Sequence[str], *, before_first_handoff: Sequence[str] | None = None) -> None:
        super().__init__()
        self._allowed = frozenset(allowed)
        self._before = self._allowed if before_first_handoff is None else frozenset(before_first_handoff)

    def _allowed_now(self, state: Any) -> frozenset[str]:
        return self._allowed if _has_delegated(state) else self._before

    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        allowed = self._allowed_now(request.state)
        return handler(request.override(tools=[t for t in request.tools if t.name in allowed]))

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        call = request.tool_call
        allowed = self._allowed_now(request.state)
        if call["name"] in allowed:
            return handler(request)
        return ToolMessage(
            f"{call['name']} is not available. Available tools: {', '.join(sorted(allowed))}.",
            tool_call_id=call["id"],
            name=call["name"],
            status="error",
        )


def build_graph(
    config: dict[str, Any],
    *,
    backend: LatentRecursiveBackend,
    models: dict[str, LocalHFChatModel],
    workspace: Path,
    tools: Sequence[Callable[..., Any]],
    log: HandoffLog,
    output_dir: Path,
    metrics: RunMetrics | None = None,
) -> Any:
    """Build either arm. `config["delegation_backend"]` is the only thing that differs between them."""
    latent = config["delegation_backend"] == "latent"
    limit = config["max_model_calls"]
    return create_deep_agent(
        model=models["orchestrator"],
        tools=list(tools),
        system_prompt=config["prompts"]["orchestrator"],
        backend=FilesystemBackend(root_dir=workspace, virtual_mode=True),
        middleware=[
            ModelCallLimitMiddleware(run_limit=limit),
            ToolAllowlistMiddleware(
                config["orchestrator_tools"],
                before_first_handoff=config.get("orchestrator_tools_before_handoff"),
            ),
            OrchestratorHandoffMiddleware(log, latent=latent, output_dir=output_dir),
        ],
        subagents=[
            {
                "name": "worker",
                "description": config["worker_description"],
                "system_prompt": config["prompts"]["worker"],
                "model": models["worker"],
                "middleware": [
                    ModelCallLimitMiddleware(run_limit=limit),
                    WorkerHandoffMiddleware(
                        backend,
                        latent=latent,
                        latent_steps=log.arm_config["latent_steps"],
                        system_prompt=config["prompts"]["worker"],
                        metrics=metrics,
                    ),
                ],
            }
        ],
    )
