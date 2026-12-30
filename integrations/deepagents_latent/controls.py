#!/usr/bin/env python3
"""Exp 0 Step 5b: does the receiver's output depend on which latent bundle it is given?

For each prompt, the orchestrator answers three times with everything else fixed: with its
own bundle, with the bundle computed for the next (unrelated) prompt, and with zero latent
rows. If the outputs match, the channel is inert and Exp 1 cannot be a channel study.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_INTEGRATIONS_DIR = str(Path(__file__).resolve().parents[1])
if _INTEGRATIONS_DIR not in sys.path:
    sys.path.insert(0, _INTEGRATIONS_DIR)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MAS_FORCE_DISABLE_TORCHVISION", "1")

import torch

from deepagents_latent.handoff_log import LATENT_STUB_TEXT
from deepagents_latent.hf_chat_model import LATENT_SLOT, LocalHFChatModel, SimpleMessage
from deepagents_latent.latent_backend import LatentRecursiveBackend

# (what the orchestrator asked for, what the worker found)
CASES = (
    ("Find the unit used by the throughput function.", "throughput_mib_s returns mebibytes per second."),
    ("Find why the login test fails.", "The session cookie is set without the Secure flag."),
    ("Find which module parses dates.", "Dates are parsed in calendar_utils.py by parse_iso."),
    ("Find the default retry count.", "The HTTP client retries five times with backoff."),
    ("Find the cause of the memory growth.", "The image cache never evicts old thumbnails."),
    ("Find the sort order of search results.", "Results are sorted by price, highest first."),
)


def null_bundle(bundle: torch.Tensor) -> torch.Tensor:
    """The `latent_steps=0` control: same width, no rows."""
    return bundle[:0]


def shuffled_bundles(bundles: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    """Give each prompt the bundle computed for the next one."""
    if len(bundles) < 2:
        raise ValueError("a shuffled control needs at least two prompts")
    return [*bundles[1:], bundles[0]]


def _first_difference(a: Sequence[int], b: Sequence[int]) -> int | None:
    for index, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return index
    return None if len(a) == len(b) else min(len(a), len(b))


def run_controls(
    backend: LatentRecursiveBackend,
    *,
    latent_steps: int,
    max_new_tokens: int,
    cases: Sequence[tuple[str, str]] = CASES,
) -> dict[str, Any]:
    receiver = backend.endpoints["orchestrator"]
    # The same injection path as the Exp 0 run, decoding greedily.
    chat = LocalHFChatModel(
        model=receiver.model, tokenizer=receiver.tokenizer, max_new_tokens=max_new_tokens, device=str(receiver.device)
    )
    own = [
        backend.produce_handoff(
            "worker", "orchestrator", f"Task: {task}\nResult: {finding}", latent_steps=latent_steps
        ).tensor
        for task, finding in cases
    ]
    results: list[dict[str, Any]] = []
    for (task, _), bundle, shuffled in zip(cases, own, shuffled_bundles(own)):
        prompt = [
            SimpleMessage(
                type="human",
                content=f"Task: {task}\nWorker: {LATENT_STUB_TEXT}\n{LATENT_SLOT}\nState what the worker found.",
            )
        ]
        outputs = {
            name: chat.generate_with_latent(prompt, latent_bundles=[tensor]).llm_output
            for name, tensor in (("own", bundle), ("shuffled", shuffled), ("null", null_bundle(bundle)))
        }
        tokens = {name: out["token_ids"] for name, out in outputs.items()}
        results.append(
            {
                "task": task,
                "outputs": {name: out["raw_text"] for name, out in outputs.items()},
                "first_difference_from_shuffled": _first_difference(tokens["own"], tokens["shuffled"]),
                "first_difference_from_null": _first_difference(tokens["own"], tokens["null"]),
            }
        )

    def rate(key: str) -> float:
        return sum(r[key] is not None for r in results) / len(results)

    shuffled_rate, null_rate = rate("first_difference_from_shuffled"), rate("first_difference_from_null")
    return {
        "latent_steps": latent_steps,
        "max_new_tokens": max_new_tokens,
        "source_model": backend.endpoints["worker"].repo_id,
        "target_model": receiver.repo_id,
        "divergence_rate_own_vs_shuffled": shuffled_rate,
        "divergence_rate_own_vs_null": null_rate,
        "gate_passed": shuffled_rate > 0.5 and null_rate > 0.5,
        "cases": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Exp 0 Step 5b receiver-consumption controls")
    parser.add_argument("--smoke", action="store_true", help="Tiny random CPU models. Checks the code path only.")
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cpu")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--outer_dtype", default="auto")
    parser.add_argument("--latent_steps", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_json", type=Path, required=True)
    args = parser.parse_args(argv)

    steps = args.latent_steps if args.latent_steps is not None else (4 if args.smoke else 32)
    if args.smoke:
        backend = LatentRecursiveBackend.from_synthetic_smoke(seed=args.seed, latent_steps=steps)
    else:
        backend = LatentRecursiveBackend.from_binding_a_checkpoints(
            device=args.device, dtype=args.dtype, outer_dtype=args.outer_dtype, latent_steps=steps, seed=args.seed
        )
    report = run_controls(
        backend, latent_steps=steps, max_new_tokens=args.max_new_tokens or (8 if args.smoke else 64)
    )
    report |= {"seed": args.seed, "smoke": args.smoke}
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    # Random weights say nothing about the channel, so only a real run can fail the gate.
    return 0 if args.smoke or report["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
