#!/usr/bin/env python3
"""Run one arm of Exp 0 on the golden task (`experiments/exp0-harness-spike.md`).

Both arms use the same Deep Agents graph: an orchestrator that delegates to one `worker`
subagent through `task`. `text_da` returns the worker's text. `latent_da` returns a stub
plus a latent bundle. Needs `integrations/deepagents_latent/requirements.txt`.

Isolation & safety:
- Copies `tasks/golden/repo/` into a fresh temporary workspace per run so the
  committed fixture is never modified.
- Runs the golden test suite in a restricted subprocess: secrets stripped via
  strict environment allowlist, wall-clock timeout enforced, and macOS
  `sandbox-exec` temp-workspace-write / deny-network profile applied when
  available (with clean fallback on other OSes or restricted nested sandboxes).
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict
from importlib import metadata
from pathlib import Path
from typing import Any

_INTEGRATIONS_DIR = str(Path(__file__).resolve().parents[1])
if _INTEGRATIONS_DIR not in sys.path:
    sys.path.insert(0, _INTEGRATIONS_DIR)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MAS_FORCE_DISABLE_TORCHVISION", "1")

import torch

from deepagents_latent.handoff_log import HandoffLog, validate_handoff_records
from deepagents_latent.hf_chat_model import LocalHFChatModel
from deepagents_latent.instrumentation import RunMetrics
from deepagents_latent.latent_backend import LatentRecursiveBackend

GOLDEN_DIR = Path(__file__).resolve().parent / "tasks" / "golden"
GOLDEN_REPO_DIR = GOLDEN_DIR / "repo"
GOLDEN_ORACLE_PATH = GOLDEN_DIR / "oracle.json"
GOLDEN_PROMPT_PATH = GOLDEN_DIR / "prompt.md"

CONDITIONS = ("text_da", "latent_da")
ROLES = ("orchestrator", "worker")
WORKER_DESCRIPTION = "Coding agent that reads and edits the repository files and runs the tests."
ROLE_PROMPTS = {
    "orchestrator": (
        "You coordinate a coding task. The repository root is `/`. Delegate the investigation and the "
        "edits to the `worker` subagent with the `task` tool. When it returns, use its result to decide "
        "whether to delegate again, then run the tests and state the final outcome."
    ),
    "worker": (
        "You are a coding agent. The repository root is `/`. Read the relevant files and tests, make the "
        "smallest edits that complete the task, and run the tests. End with a message that states what "
        "you changed and what you found, including names, signatures and units."
    ),
}

_SAFE_ENV_KEYS = ("PATH", "LANG", "LC_ALL", "LC_CTYPE")
# Bytecode, and the files Deep Agents writes when it offloads long context.
_HARNESS_DIRS = frozenset({"__pycache__", "large_tool_results", "conversation_history"})


def build_graph_config(condition: str, *, max_model_calls: int = 16) -> dict[str, Any]:
    """Everything that defines an arm's graph. Only `delegation_backend` depends on the condition."""
    if condition not in CONDITIONS:
        raise ValueError(f"Unsupported condition: {condition!r}")
    return {
        "roles": list(ROLES),
        "prompts": dict(ROLE_PROMPTS),
        "worker_description": WORKER_DESCRIPTION,
        "custom_tools": ["run_tests"],
        # The orchestrator cannot read or edit files, so `task` is its only route to the repository.
        "orchestrator_tools": ["task", "run_tests"],
        # Until the worker has returned once, `task` is the orchestrator's only tool. Otherwise the
        # 2B orchestrator calls `run_tests` on every turn and never delegates (Exp 0 run 2).
        "orchestrator_tools_before_handoff": ["task"],
        "max_model_calls": max_model_calls,
        "test_command": "python3 -m unittest discover -s tests -t .",
        "delegation_backend": "text" if condition == "text_da" else "latent",
    }


def hash_fixture(root: Path) -> str:
    """SHA-256 over the relative path and content of every file."""
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        for part in (str(path.relative_to(root)).encode(), path.read_bytes()):
            digest.update(len(part).to_bytes(8, "big") + part)
    return digest.hexdigest()


def _environment() -> dict[str, Any]:
    versions = {}
    for name in ("torch", "transformers", "langchain", "langgraph", "deepagents"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=GOLDEN_DIR, capture_output=True, text=True, check=False
    ).stdout.strip()
    return {"python": platform.python_version(), "platform": platform.platform(), "commit": commit, **versions}


def _load_golden_task_prompt() -> str:
    raw = GOLDEN_PROMPT_PATH.read_text(encoding="utf-8")
    marker = "## Notes for the harness"
    if marker in raw:
        raw = raw.split(marker, 1)[0]
    parts = raw.split("---", 1)
    body = parts[1] if len(parts) == 2 else raw
    return body.strip().removesuffix("---").strip()


def _make_run_tests_tool(workspace: Path, timeout_seconds: int) -> Callable[[], str]:
    def run_tests() -> str:
        """Run the repository test suite and return its result and output."""
        result = run_sandboxed_tests(workspace, timeout_seconds=timeout_seconds)
        # The path names the arm and the duration varies. Either would make the arms' prompts differ.
        output = result["output"].replace(str(workspace.resolve()), "")
        output = re.sub(r"(Ran \d+ tests?) in [\d.]+s", r"\1", output)
        return f"passed: {result['passed']}\n{output[-4000:]}"

    return run_tests


def _sanitized_subprocess_env(temp_root: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    for key in _SAFE_ENV_KEYS:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    env.setdefault("PATH", "/usr/bin:/bin")
    env["HOME"] = str(temp_root)
    env["TMPDIR"] = str(temp_root)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    return env


def _build_macos_seatbelt_profile(allowed_write_dirs: Sequence[Path]) -> str:
    write_rules = " ".join(
        f'(subpath "{str(p.resolve()).replace(chr(34), chr(92) + chr(34))}")'
        for p in allowed_write_dirs
    )
    return (
        "(version 1)\n"
        "(allow default)\n"
        "(deny network*)\n"
        "(deny file-write*)\n"
        f'(allow file-write* {write_rules} (literal "/dev/null"))\n'
    )


def _parse_unittest_summary(output: str) -> tuple[int, int, int]:
    total = fails = errs = 0
    for line in output.splitlines():
        if line.startswith("Ran "):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                total = int(parts[1])
        elif line.startswith("FAILED"):
            inner = line[line.find("(") + 1 : line.rfind(")")]
            for item in inner.split(","):
                k, _, v = item.strip().partition("=")
                if k == "failures" and v.isdigit():
                    fails = int(v)
                elif k == "errors" and v.isdigit():
                    errs = int(v)
    return total, fails, errs


def run_sandboxed_tests(
    workspace: Path,
    *,
    timeout_seconds: int = 30,
    use_macos_sandbox: bool = True,
) -> dict[str, Any]:
    """Run golden repo unittest suite in a restricted, secret-stripped subprocess."""
    ws_real = workspace.resolve()
    temp_root = ws_real.parent
    env = _sanitized_subprocess_env(temp_root)
    base_cmd = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."]

    sandbox_mode = "sanitized_subprocess"
    cmd = list(base_cmd)
    sandbox_exec = Path("/usr/bin/sandbox-exec")
    if use_macos_sandbox and sys.platform == "darwin" and sandbox_exec.is_file():
        profile = _build_macos_seatbelt_profile([temp_root, ws_real])
        cmd = [str(sandbox_exec), "-p", profile, *base_cmd]
        sandbox_mode = "macos_sandbox_exec"

    t0 = time.perf_counter()
    timed_out = False
    try:
        proc = subprocess.run(
            cmd,
            cwd=ws_real,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        # Clean fallback if nested sandbox disallows sandbox-exec itself.
        if (
            sandbox_mode == "macos_sandbox_exec"
            and proc.returncode != 0
            and "sandbox-exec:" in proc.stderr
        ):
            sandbox_mode = "sanitized_subprocess_fallback"
            proc = subprocess.run(
                base_cmd,
                cwd=ws_real,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
        combined = proc.stderr + ("\n" + proc.stdout if proc.stdout else "")
        returncode = proc.returncode
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        returncode = -1
        out_s = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err_s = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        combined = f"TIMEOUT after {timeout_seconds}s\n{err_s}\n{out_s}"

    wall_seconds = time.perf_counter() - t0
    total, fails, errs = _parse_unittest_summary(combined)
    return {
        "passed": (returncode == 0 and not timed_out and total > 0 and fails == 0 and errs == 0),
        "returncode": returncode,
        "timed_out": timed_out,
        "total_tests": total,
        "failures": fails,
        "errors": errs,
        "wall_clock_seconds": round(wall_seconds, 4),
        "sandbox_mode": sandbox_mode,
        "output": combined,
    }


def _compute_workspace_diff(baseline_dir: Path, workspace_dir: Path) -> tuple[str, list[str]]:
    """Compute unified diff between pristine golden repo and isolated workspace."""
    def _collect(root: Path) -> dict[str, Path]:
        return {
            str(p.relative_to(root)): p
            for p in sorted(root.rglob("*"))
            if p.is_file() and not _HARNESS_DIRS.intersection(p.relative_to(root).parts)
        }

    base_files = _collect(baseline_dir)
    work_files = _collect(workspace_dir)
    all_keys = sorted(set(base_files) | set(work_files))
    chunks: list[str] = []
    changed: list[str] = []
    for rel in all_keys:
        old_lines = (
            base_files[rel].read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            if rel in base_files
            else []
        )
        new_lines = (
            work_files[rel].read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            if rel in work_files
            else []
        )
        if old_lines != new_lines:
            changed.append(rel)
            chunks.extend(
                difflib.unified_diff(
                    old_lines,
                    new_lines,
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                )
            )
    return "".join(chunks), changed


def _build_models(
    backend: LatentRecursiveBackend, *, smoke: bool, max_new_tokens: int, metrics: RunMetrics
) -> dict[str, LocalHFChatModel]:
    if smoke:
        from deepagents_latent.smoke_models import ScriptedChatModel, WordTokenizer, golden_scripts

        scripts = golden_scripts()
        for role in ROLES:
            backend.endpoints[role].tokenizer = WordTokenizer()
    models: dict[str, LocalHFChatModel] = {}
    for role in ROLES:
        endpoint = backend.endpoints[role]
        fields = {
            "model": endpoint.model,
            "tokenizer": endpoint.tokenizer,
            "max_new_tokens": max_new_tokens,
            "device": str(endpoint.device),
            "metrics": metrics,
            "role": role,
            # Deep Agents compacts long conversations relative to this limit.
            "profile": {"max_input_tokens": endpoint.model.config.max_position_embeddings},
        }
        models[role] = ScriptedChatModel(**fields, script=scripts[role]) if smoke else LocalHFChatModel(**fields)
    return models


def run_exp0(
    condition: str,
    *,
    smoke: bool,
    output_dir: Path,
    seed: int = 42,
    device: str = "cpu",
    latent_steps: int | None = None,
    max_new_tokens: int | None = None,
    max_model_calls: int = 16,
    dtype: str = "auto",
    outer_dtype: str = "auto",
    test_timeout: int = 30,
) -> dict[str, Any]:
    """Run one arm on an isolated copy of the golden repository and write its artifacts."""
    try:
        from deepagents_latent.graph import build_graph
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"{exc}. Install the harness first: pip install -r integrations/deepagents_latent/requirements.txt"
        ) from exc
    from langchain_core.messages import HumanMessage, ToolMessage

    config = build_graph_config(condition, max_model_calls=max_model_calls)
    latent = condition == "latent_da"
    task_id = str(json.loads(GOLDEN_ORACLE_PATH.read_text(encoding="utf-8"))["task_id"])
    run_id = f"exp0-{condition}-s{seed}-{uuid.uuid4().hex[:8]}"
    steps = latent_steps if latent_steps is not None else (4 if smoke else 32)
    token_limit = max_new_tokens if max_new_tokens is not None else (4 if smoke else 1024)
    device = "cpu" if smoke else device
    output_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    torch.manual_seed(seed)
    if smoke:
        backend = LatentRecursiveBackend.from_synthetic_smoke(seed=seed, latent_steps=steps)
    else:
        backend = LatentRecursiveBackend.from_binding_a_checkpoints(
            device=device, dtype=dtype, outer_dtype=outer_dtype, latent_steps=steps, seed=seed
        )
    metrics = RunMetrics(arm="Latent-DA" if latent else "Text-DA", task_id=task_id)

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"exp0_{condition}_"))
    try:
        workspace = tmp_dir / "repo"
        shutil.copytree(GOLDEN_REPO_DIR, workspace, ignore=shutil.ignore_patterns("__pycache__"))
        log = HandoffLog(
            run_id=run_id,
            task_id=task_id,
            condition=condition,
            arm_config={
                "latent_steps": steps if latent else None,
                "text_budget_tokens": None,
                "toolmessage_mode": "stub" if latent else "full",
                "seed": seed,
            },
            binding="mixture_pair",
            source_role="worker",
            target_role="orchestrator",
            source_model=backend.endpoints["worker"].repo_id,
            target_model=backend.endpoints["orchestrator"].repo_id,
            fixture_hash=hash_fixture(workspace),
        )
        graph = build_graph(
            config,
            backend=backend,
            models=_build_models(backend, smoke=smoke, max_new_tokens=token_limit, metrics=metrics),
            workspace=workspace,
            tools=[_make_run_tests_tool(workspace, test_timeout)],
            log=log,
            output_dir=output_dir,
            metrics=metrics,
        )

        crash: dict[str, str] | None = None
        final_answer, returned_handoffs = "", None
        try:
            # One task at a time: both arms share one GPU.
            state = graph.invoke({"messages": [HumanMessage(_load_golden_task_prompt())]}, {"max_concurrency": 1})
            final_answer = state["messages"][-1].text
            returned_handoffs = sum(
                isinstance(m, ToolMessage) and "handoff_id" in m.additional_kwargs for m in state["messages"]
            )
        except Exception as exc:  # noqa: BLE001 - the protocol records the crash class and keeps the logs
            crash = {"type": type(exc).__name__, "message": str(exc)[:2000]}

        test_result = run_sandboxed_tests(workspace, timeout_seconds=test_timeout)
        diff_text, changed_files = _compute_workspace_diff(GOLDEN_REPO_DIR, workspace)
        metrics.wall_seconds = time.perf_counter() - started
        metrics.correct = bool(test_result["passed"])
        metrics.final_answer = final_answer[:300]
        metrics.delegated = bool(log.records)

        schema_errors = validate_handoff_records(
            [asdict(r) for r in log.records],
            condition=condition,
            expected_count=returned_handoffs,
            artifact_root=output_dir,
        )
        log.write_jsonl(output_dir / "handoffs.jsonl")
        (output_dir / "graph_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        (output_dir / "workspace.diff").write_text(diff_text, encoding="utf-8")
        (output_dir / "test_output.txt").write_text(test_result["output"], encoding="utf-8")
        summary = {
            "run_id": run_id,
            "task_id": task_id,
            "condition": condition,
            "smoke": smoke,
            "seed": seed,
            "device": device,
            "latent_steps": steps if latent else None,
            "max_new_tokens": token_limit,
            "crash": crash,
            "schema_valid": not schema_errors,
            "schema_errors": schema_errors,
            "handoff_count": len(log.records),
            "final_answer": final_answer,
            "test_result": {k: v for k, v in test_result.items() if k != "output"},
            "diff_changed_files": changed_files,
            "metrics": metrics.to_dict(),
            "environment": _environment(),
        }
        (output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Exp 0 harness: one arm on the golden task")
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--smoke", action="store_true", help="Scripted tiny CPU models, no downloads.")
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cpu")
    parser.add_argument("--latent_steps", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=None, help="Per model call.")
    parser.add_argument("--max_model_calls", type=int, default=16, help="Per agent run.")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--outer_dtype", default="auto")
    parser.add_argument("--test_timeout", type=int, default=30)
    parser.add_argument("--dump_graph_config", action="store_true", help="Print the arm's config and exit.")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dump_graph_config:
        print(json.dumps(build_graph_config(args.condition, max_model_calls=args.max_model_calls), indent=2))
        return 0
    summary = run_exp0(
        args.condition,
        smoke=args.smoke,
        output_dir=args.output_dir or Path(tempfile.gettempdir()) / f"exp0_{args.condition}_s{args.seed}",
        seed=args.seed,
        device=args.device,
        latent_steps=args.latent_steps,
        max_new_tokens=args.max_new_tokens,
        max_model_calls=args.max_model_calls,
        dtype=args.dtype,
        outer_dtype=args.outer_dtype,
        test_timeout=args.test_timeout,
    )
    if not args.quiet:
        print(json.dumps(summary, indent=2))
    return 0 if summary["schema_valid"] and summary["crash"] is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
