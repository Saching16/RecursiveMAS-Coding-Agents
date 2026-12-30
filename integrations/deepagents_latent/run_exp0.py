#!/usr/bin/env python3
"""Exp 0 shared 3-role harness runner (`plan -> implement -> review`).

Executes `text_da` (natural-language delegation) and `latent_da` (RecursiveMAS
post-outer-link latent bundle + minimal `ToolMessage` stub) over the exact same
3-role graph, toolset, task prompt, and isolated golden fixture workspace.

Isolation & safety:
- Copies `tasks/golden/repo/` into a fresh temporary workspace per run so the
  committed fixture is never modified.
- Runs the golden test suite in a restricted subprocess: secrets stripped via
  strict environment allowlist, wall-clock timeout enforced, and macOS
  `sandbox-exec` read / temp-workspace-write / deny-network profile applied when
  available (with clean fallback on other OSes or restricted nested sandboxes).
- Validates 100% handoff log schema completeness against
  `experiments/exp0-harness-spike.md` before finishing.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_INTEGRATIONS_DIR = str(Path(__file__).resolve().parents[1])
if _INTEGRATIONS_DIR not in sys.path:
    sys.path.insert(0, _INTEGRATIONS_DIR)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MAS_FORCE_DISABLE_TORCHVISION", "1")

import torch

from deepagents_latent.hf_chat_model import LATENT_SLOT, LocalHFChatModel, SimpleMessage, generate_bound
from deepagents_latent.instrumentation import RunMetrics
from deepagents_latent.latent_backend import LatentRecursiveBackend
from deepagents_latent.latent_middleware import (
    DelegationState,
    LatentDelegationMiddleware,
    ModelCallRequest,
    validate_handoff_records,
)

GOLDEN_DIR = Path(__file__).resolve().parent / "tasks" / "golden"
GOLDEN_REPO_DIR = GOLDEN_DIR / "repo"
GOLDEN_ORACLE_PATH = GOLDEN_DIR / "oracle.json"
GOLDEN_PROMPT_PATH = GOLDEN_DIR / "prompt.md"

ROLES = ("plan", "implement", "review")
TRANSITIONS = (("plan", "implement"), ("implement", "review"))
TOOL_NAMES = ("list_files", "read_file", "write_file", "run_tests")

ROLE_PROMPTS = {
    "plan": (
        "You are the `plan` role. Inspect the repository files and task statement, "
        "identify which files and symbols must change, and hand off your findings "
        "to the `implement` role."
    ),
    "implement": (
        "You are the `implement` role. Consume the delegated context from `plan`, "
        "apply minimal edits to satisfy the task and test suite, and hand off to "
        "the `review` role."
    ),
    "review": (
        "You are the `review` role. Consume the delegated context from `implement`, "
        "verify test behavior and symbol contracts, and produce a concise final verdict."
    ),
}

_SAFE_ENV_KEYS = ("PATH", "LANG", "LC_ALL", "LC_CTYPE")


def build_shared_graph_config(
    condition: str,
    *,
    task_id: str = "golden-throughput-v1",
) -> dict[str, Any]:
    """Construct the canonical Exp 0 graph config; ONLY `delegation_backend` differs across arms."""
    if condition not in ("text_da", "latent_da"):
        raise ValueError(f"Unsupported condition: {condition!r}")
    return {
        "task_id": task_id,
        "roles": list(ROLES),
        "transitions": [list(edge) for edge in TRANSITIONS],
        "tools": list(TOOL_NAMES),
        "prompts": dict(ROLE_PROMPTS),
        "test_command": "python3 -m unittest discover -s tests -t .",
        "delegation_backend": (
            "deepagents_text_handoff"
            if condition == "text_da"
            else "recursivemas_latent_sidecar"
        ),
    }


def _load_golden_task_prompt() -> str:
    raw = GOLDEN_PROMPT_PATH.read_text(encoding="utf-8")
    marker = "## Notes for the harness"
    if marker in raw:
        raw = raw.split(marker, 1)[0]
    parts = raw.split("---", 1)
    return parts[1].strip() if len(parts) == 2 else raw.strip()


def _make_workspace_tools(workspace: Path) -> list[Any]:
    ws_root = workspace.resolve()

    def _safe_path(rel_path: str) -> Path:
        candidate = (ws_root / rel_path).resolve()
        if candidate != ws_root and ws_root not in candidate.parents:
            raise ValueError(f"Path escapes isolated workspace: {rel_path!r}")
        return candidate

    def list_files(subdir: str = ".") -> str:
        """List files inside the isolated task workspace.

        Args:
            subdir: Relative directory to list.
        """
        target = _safe_path(subdir)
        rels = sorted(
            str(p.relative_to(ws_root))
            for p in target.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        )
        return "\n".join(rels)

    def read_file(path: str) -> str:
        """Read a text file inside the isolated task workspace.

        Args:
            path: Relative path to read.
        """
        return _safe_path(path).read_text(encoding="utf-8")

    def write_file(path: str, content: str) -> str:
        """Write a text file inside the isolated task workspace.

        Args:
            path: Relative path to write.
            content: Full file contents.
        """
        target = _safe_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"wrote {path} ({len(content)} bytes)"

    def run_tests() -> str:
        """Run the golden repository test suite in the sandboxed subprocess."""
        res = run_sandboxed_tests(ws_root, timeout_seconds=15)
        return json.dumps(
            {
                "passed": res["passed"],
                "total_tests": res["total_tests"],
                "failures": res["failures"],
                "errors": res["errors"],
            }
        )

    return [list_files, read_file, write_file, run_tests]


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
            if p.is_file() and "__pycache__" not in p.parts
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


def _execute_tool_calls(tool_calls: Sequence[dict[str, Any]], tool_map: dict[str, Any]) -> list[str]:
    outputs: list[str] = []
    for call in tool_calls:
        name = call.get("name")
        args = call.get("args", {})
        fn = tool_map.get(str(name))
        if fn is None or not isinstance(args, dict):
            continue
        try:
            outputs.append(f"{name}: {fn(**args)}")
        except Exception as exc:  # noqa: BLE001
            outputs.append(f"{name} error: {exc}")
    return outputs


def run_exp0(
    condition: str,
    *,
    smoke: bool,
    output_dir: Path,
    seed: int = 42,
    device: str = "cpu",
    latent_steps: int | None = None,
    max_new_tokens: int | None = None,
    dtype: str = "auto",
    outer_dtype: str = "auto",
    style: str = "mixture",
    test_timeout: int = 30,
) -> dict[str, Any]:
    """Execute one Exp 0 run (`plan -> implement -> review`) on an isolated golden workspace."""
    if condition not in ("text_da", "latent_da"):
        raise ValueError(f"Unsupported condition: {condition!r}")
    if style != "mixture" and not smoke:
        raise ValueError(f"Real Exp 0 Binding A expects --style mixture, got {style!r}")

    oracle = json.loads(GOLDEN_ORACLE_PATH.read_text(encoding="utf-8"))
    task_id = str(oracle["task_id"])
    task_prompt = _load_golden_task_prompt()
    graph_config = build_shared_graph_config(condition, task_id=task_id)

    run_id = f"exp0-{condition}-s{seed}-{uuid.uuid4().hex[:8]}"
    steps = latent_steps if latent_steps is not None else (4 if smoke else 32)
    tok_budget = max_new_tokens if max_new_tokens is not None else (12 if smoke else 128)
    dev_str = "cpu" if smoke else device

    t_run_start = time.perf_counter()
    torch.manual_seed(seed)

    if smoke:
        backend = LatentRecursiveBackend.from_synthetic_smoke(
            seed=seed,
            latent_steps=steps,
            device="cpu",
        )
    else:
        backend = LatentRecursiveBackend.from_binding_a_checkpoints(
            device=dev_str,
            dtype=dtype,
            outer_dtype=outer_dtype,
            latent_steps=steps,
            seed=seed,
            load_reverse=True,
        )

    arm_name = "Text-DA" if condition == "text_da" else "Latent-DA"
    metrics = RunMetrics(arm=arm_name, task_id=task_id, delegated=True)
    middleware = LatentDelegationMiddleware(condition=condition)
    state = DelegationState(run_id=run_id, task_id=task_id, condition=condition)

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"exp0_{condition}_"))
    workspace = tmp_dir / "repo"
    shutil.copytree(GOLDEN_REPO_DIR, workspace)

    try:
        ws_tools = _make_workspace_tools(workspace)
        tool_map = {fn.__name__: fn for fn in ws_tools}
        file_listing = tool_map["list_files"](".")

        role_models: dict[str, Any] = {}
        for role in ROLES:
            ep = backend.endpoints[role]
            chat_model = LocalHFChatModel(
                model=ep.model,
                tokenizer=ep.tokenizer,
                max_new_tokens=tok_budget,
                do_sample=False,
                device=str(ep.device),
                metrics=metrics,
                slot_marker=LATENT_SLOT,
            )
            role_models[role] = chat_model.bind_tools(ws_tools)

        role_outputs: dict[str, str] = {}
        injection_deltas: dict[str, float] = {}

        # --- Stage 1: plan ---------------------------------------------------
        plan_messages = [
            SimpleMessage(type="system", content=ROLE_PROMPTS["plan"]),
            SimpleMessage(
                type="human",
                content=f"Task:\n{task_prompt}\n\nRepository files:\n{file_listing}",
            ),
        ]
        plan_res = generate_bound(role_models["plan"], plan_messages)
        plan_msg = plan_res.generations[0].message
        plan_text = plan_msg.content.strip() or plan_res.llm_output.get("raw_text", "").strip()
        if not plan_text:
            plan_text = f"Plan inspected files ({file_listing.replace(chr(10), ', ')}) for {task_id}."
        role_outputs["plan"] = plan_text

        plan_bundle = None
        if condition == "latent_da":
            plan_bundle = backend.produce_handoff(
                "plan",
                "implement",
                f"{ROLE_PROMPTS['plan']}\nTask:\n{task_prompt}\nFiles:\n{file_listing}\nPlan:\n{plan_text}",
                latent_steps=steps,
                round_index=state.round_index,
                metrics=metrics,
            )
        rec_0 = middleware.emit_handoff(
            state,
            source_role="plan",
            target_role="implement",
            text_output=plan_text,
            prompt_tokens=int(plan_res.llm_output["prompt_tokens"]),
            completion_tokens=int(plan_res.llm_output["completion_tokens"]),
            wall_clock_seconds=float(plan_res.llm_output["wall_clock_seconds"]),
            latent_bundle=plan_bundle,
        )

        # --- Stage 2: implement ----------------------------------------------
        handoff_0_text = state.text_handoffs[-1]
        impl_prompt = (
            f"Task:\n{task_prompt}\n\n"
            f"Delegated context from plan:\n{handoff_0_text}\n"
            f"{LATENT_SLOT if condition == 'latent_da' else ''}\n"
            f"Repository files:\n{file_listing}"
        )
        impl_messages = [
            SimpleMessage(type="system", content=ROLE_PROMPTS["implement"]),
            SimpleMessage(type="human", content=impl_prompt),
        ]
        if condition == "latent_da" and state.pending_latent_bundle is not None:
            delta_0 = backend.measure_injection_delta(
                "implement", impl_prompt, state.pending_latent_bundle, slot_marker=LATENT_SLOT
            )
            injection_deltas["plan->implement"] = round(delta_0, 6)
            rec_0.receiver_injection_delta = round(delta_0, 6)

        impl_req = ModelCallRequest(messages=impl_messages, state=state)
        impl_res = middleware.wrap_model_call(
            impl_req,
            lambda req: generate_bound(role_models["implement"], req.messages, **req.kwargs),
        )
        impl_msg = impl_res.generations[0].message
        tool_traces = _execute_tool_calls(getattr(impl_msg, "tool_calls", []), tool_map)
        impl_text = impl_msg.content.strip() or impl_res.llm_output.get("raw_text", "").strip()
        if tool_traces:
            impl_text = f"{impl_text}\nTool outputs:\n" + "\n".join(tool_traces)
        if not impl_text.strip():
            impl_text = f"Implement completed turn on {task_id} (tools invoked: {len(tool_traces)})."
        role_outputs["implement"] = impl_text

        impl_bundle = None
        if condition == "latent_da":
            impl_bundle = backend.produce_handoff(
                "implement",
                "review",
                f"{ROLE_PROMPTS['implement']}\nTask:\n{task_prompt}\nOutput:\n{impl_text}",
                latent_steps=steps,
                round_index=state.round_index,
                metrics=metrics,
            )
        rec_1 = middleware.emit_handoff(
            state,
            source_role="implement",
            target_role="review",
            text_output=impl_text,
            prompt_tokens=int(impl_res.llm_output["prompt_tokens"]),
            completion_tokens=int(impl_res.llm_output["completion_tokens"]),
            wall_clock_seconds=float(impl_res.llm_output["wall_clock_seconds"]),
            latent_bundle=impl_bundle,
        )

        # --- Stage 3: review -------------------------------------------------
        handoff_1_text = state.text_handoffs[-1]
        review_prompt = (
            f"Task:\n{task_prompt}\n\n"
            f"Delegated context from implement:\n{handoff_1_text}\n"
            f"{LATENT_SLOT if condition == 'latent_da' else ''}\n"
            f"Review verdict:"
        )
        review_messages = [
            SimpleMessage(type="system", content=ROLE_PROMPTS["review"]),
            SimpleMessage(type="human", content=review_prompt),
        ]
        if condition == "latent_da" and state.pending_latent_bundle is not None:
            delta_1 = backend.measure_injection_delta(
                "review", review_prompt, state.pending_latent_bundle, slot_marker=LATENT_SLOT
            )
            injection_deltas["implement->review"] = round(delta_1, 6)
            rec_1.receiver_injection_delta = round(delta_1, 6)

        review_req = ModelCallRequest(messages=review_messages, state=state)
        review_res = middleware.wrap_model_call(
            review_req,
            lambda req: generate_bound(role_models["review"], req.messages, **req.kwargs),
        )
        review_msg = review_res.generations[0].message
        review_text = review_msg.content.strip() or review_res.llm_output.get("raw_text", "").strip()
        role_outputs["review"] = review_text

        # --- Sandboxed evaluation & diff capture -----------------------------
        test_result = run_sandboxed_tests(workspace, timeout_seconds=test_timeout)
        diff_text, changed_files = _compute_workspace_diff(GOLDEN_REPO_DIR, workspace)

        metrics.wall_seconds = time.perf_counter() - t_run_start
        metrics.correct = bool(test_result["passed"])
        metrics.final_answer = review_text[:300]

        records_dicts = [r.to_dict() for r in state.handoff_records]
        schema_errors = validate_handoff_records(
            records_dicts,
            expected_condition=condition,
            expected_transitions=TRANSITIONS,
        )

        # --- Persist artifacts -----------------------------------------------
        output_dir.mkdir(parents=True, exist_ok=True)
        handoffs_path = output_dir / "handoffs.jsonl"
        config_path = output_dir / "graph_config.json"
        diff_path = output_dir / "workspace.diff"
        test_out_path = output_dir / "test_output.txt"
        summary_path = output_dir / "run_summary.json"

        middleware.write_handoffs_jsonl(handoffs_path, state.handoff_records)
        config_path.write_text(json.dumps(graph_config, indent=2) + "\n", encoding="utf-8")
        diff_path.write_text(diff_text, encoding="utf-8")
        test_out_path.write_text(test_result["output"], encoding="utf-8")

        summary = {
            "run_id": run_id,
            "task_id": task_id,
            "condition": condition,
            "smoke": smoke,
            "seed": int(seed),
            "device": dev_str,
            "latent_steps": steps,
            "schema_valid": len(schema_errors) == 0,
            "schema_errors": schema_errors,
            "handoff_count": len(records_dicts),
            "injection_deltas": injection_deltas,
            "test_result": {k: v for k, v in test_result.items() if k != "output"},
            "diff_changed_files": changed_files,
            "metrics": metrics.to_dict(),
            "artifacts": {
                "handoffs_jsonl": str(handoffs_path),
                "graph_config_json": str(config_path),
                "workspace_diff": str(diff_path),
                "test_output_txt": str(test_out_path),
                "run_summary_json": str(summary_path),
            },
        }
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Exp 0 shared 3-role harness runner")
    parser.add_argument(
        "--condition",
        choices=("text_da", "latent_da"),
        required=True,
        help="Delegation channel condition to run.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use tiny synthetic HF models on CPU (<5s, no downloads).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Directory for handoffs.jsonl, run_summary.json, diff, and test output.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cpu")
    parser.add_argument("--latent_steps", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=None)
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--outer_dtype", default="auto")
    parser.add_argument("--style", default="mixture")
    parser.add_argument("--test_timeout", type=int, default=30)
    parser.add_argument(
        "--dump_graph_config",
        action="store_true",
        help="Print shared graph config JSON for --condition and exit.",
    )
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.dump_graph_config:
        cfg = build_shared_graph_config(args.condition)
        if not args.quiet:
            print(json.dumps(cfg, indent=2))
        return 0

    out_dir = args.output_dir or Path(tempfile.gettempdir()) / f"exp0_{args.condition}_s{args.seed}"
    summary = run_exp0(
        condition=args.condition,
        smoke=args.smoke,
        output_dir=out_dir,
        seed=args.seed,
        device=args.device,
        latent_steps=args.latent_steps,
        max_new_tokens=args.max_new_tokens,
        dtype=args.dtype,
        outer_dtype=args.outer_dtype,
        style=args.style,
        test_timeout=args.test_timeout,
    )
    if not args.quiet:
        print(json.dumps(summary, indent=2))
    return 0 if summary["schema_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
