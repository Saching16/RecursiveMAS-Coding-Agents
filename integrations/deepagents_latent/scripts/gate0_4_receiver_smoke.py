#!/usr/bin/env python3
"""Gate 0.4 receiver smoke CLI (PLAN.md §5.0.4).

Exercises the complete sender -> inner Adapter -> outer CrossModelAdapter ->
receiver `inputs_embeds` latent handoff pipeline and proves the receiver
measurably consumes the injected latent bundle (non-zero logit delta vs.
uninjected control, no silent text fallback).

Two execution modes:
- `--smoke`: runs on CPU (`float32`) with tiny synthetic HF models
  (`Qwen2ForCausalLM` 32-dim sender -> `CrossModelAdapter(32, 48)` ->
  `LlamaForCausalLM` 48-dim receiver) in <2s without network downloads.
- Checkpoint mode (`--device cuda|mps|cpu --style mixture --latent_steps 32`):
  loads Binding A (`Mixture-Code-Qwen2.5-Coder-3B` -> `outer_2s` ->
  `Mixture-Summarizer-Qwen3.5-2B`) via targeted `snapshot_repo` calls on GPU.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_INTEGRATIONS_DIR = str(Path(__file__).resolve().parents[2])
if _INTEGRATIONS_DIR not in sys.path:
    sys.path.insert(0, _INTEGRATIONS_DIR)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MAS_FORCE_DISABLE_TORCHVISION", "1")

import torch

from deepagents_latent.hf_chat_model import LATENT_SLOT
from deepagents_latent.latent_backend import (
    BINDING_A_CODE_REPO,
    BINDING_A_OUTER_REPO,
    BINDING_A_SUMMARIZER_REPO,
    LatentRecursiveBackend,
    RoleEndpoint,
    ensure_inference_on_path,
    resolve_torch_dtype,
)

DEFAULT_SENDER_PROMPT = (
    "Write a Python function `throughput_mib_s(samples, seconds)` that computes "
    "average throughput in mebibytes per second and returns 0.0 when seconds <= 0."
)
DEFAULT_RECEIVER_PROMPT = (
    f"Review the delegated worker state below and summarize the unit basis.\n"
    f"{LATENT_SLOT}\n"
    f"Summary:"
)


def _interpret_verdict(all_finite: bool, delta: float, cos_in_out: float, mode: str) -> str:
    if not all_finite:
        return "FAIL: non-finite tensor detected in latent channel or receiver logits."
    if delta <= 0.0:
        return "FAIL: receiver_injection_delta == 0 (receiver ignored injected latent bundle)."
    if mode == "checkpoint" and cos_in_out > 0.98:
        return f"WARN: cos_in_out={cos_in_out:.4f} (>0.98 identity-collapse risk)."
    return (
        f"PASS ({mode}): finite latent handoff verified "
        f"(cos_in_out={cos_in_out:.4f}, receiver_injection_delta={delta:.4f})."
    )


def run_smoke_probe(
    *,
    seed: int = 42,
    latent_steps: int = 4,
    sender_hidden: int = 32,
    receiver_hidden: int = 48,
    max_new_tokens: int = 8,
    sender_prompt: str = DEFAULT_SENDER_PROMPT,
    receiver_prompt: str = DEFAULT_RECEIVER_PROMPT,
) -> dict[str, Any]:
    """Run deterministic CPU `--smoke` probe with tiny synthetic cross-dim HF models."""
    t0 = time.perf_counter()
    backend = LatentRecursiveBackend.from_synthetic_smoke(
        seed=seed,
        latent_steps=latent_steps,
        sender_hidden=sender_hidden,
        receiver_hidden=receiver_hidden,
        device="cpu",
    )
    bundle = backend.produce_handoff(
        "sender",
        "receiver",
        sender_prompt,
        latent_steps=latent_steps,
    )
    delta = backend.measure_injection_delta(
        "receiver",
        receiver_prompt,
        bundle,
        slot_marker=LATENT_SLOT,
    )
    gen = backend.inject_and_generate(
        "receiver",
        receiver_prompt,
        bundle,
        max_new_tokens=max_new_tokens,
        slot_marker=LATENT_SLOT,
    )

    all_finite = bool(
        bundle.all_finite
        and math.isfinite(bundle.latent_norm)
        and math.isfinite(bundle.cos_in_out)
        and math.isfinite(delta)
    )
    wall_seconds = time.perf_counter() - t0
    verdict = _interpret_verdict(all_finite, delta, bundle.cos_in_out, mode="smoke")

    return {
        "mode": "smoke",
        "style": "synthetic_binding_a",
        "edge_key": bundle.edge_key,
        "sender_hidden_size": sender_hidden,
        "receiver_hidden_size": receiver_hidden,
        "latent_steps": latent_steps,
        "latent_shape": list(bundle.latent_shape),
        "latent_norm": round(float(bundle.latent_norm), 6),
        "cos_in_out": round(float(bundle.cos_in_out), 6),
        "cos_in_out_mode": bundle.cos_in_out_mode,
        "receiver_injection_delta": round(float(delta), 6),
        "receiver_generated_tokens": int(gen["generated_tokens"]),
        "receiver_preview": str(gen["text"])[:160],
        "dtype": bundle.dtype,
        "device": bundle.device,
        "seed": int(seed),
        "all_finite": all_finite,
        "wall_clock_seconds": round(wall_seconds, 4),
        "verdict": verdict,
    }


def _load_sequential_pair_backend(
    *,
    style: str,
    device: str,
    dtype: str,
    outer_dtype: str,
    latent_steps: int,
    seed: int,
    trust_remote_code: bool = True,
) -> LatentRecursiveBackend:
    """Load planner -> outer_12 -> critic for a sequential style via `inference/`."""
    ensure_inference_on_path()
    from hf_resolver import resolve_inner_adapter, resolve_outer_paths, snapshot_repo
    from inference_utils import inference_mas as mas
    from load_from_repo import STYLE_SPECS

    if style not in STYLE_SPECS:
        raise ValueError(f"Unsupported style: {style!r}; expected one of {sorted(STYLE_SPECS)}")
    spec = STYLE_SPECS[style]
    repos = spec["repos"]
    torch.manual_seed(seed)
    dev = torch.device(device)
    m_dtype = resolve_torch_dtype(dtype, dev)
    o_dtype = resolve_torch_dtype(outer_dtype, dev)

    planner_dir = snapshot_repo(str(repos["planner"]))
    critic_dir = snapshot_repo(str(repos["critic"]))
    outer_dir = snapshot_repo(str(repos["outer"]))
    outer_paths = resolve_outer_paths(outer_dir, task="code")

    p_model, p_tok = mas.load_agent_model_and_tokenizer(
        str(planner_dir), dev, m_dtype, trust_remote_code, "planner"
    )
    p_hidden = int(p_model.get_input_embeddings().weight.size(-1))
    p_inner = mas.load_inner_adapter_module(
        str(resolve_inner_adapter(planner_dir, "code")),
        p_hidden,
        dev,
        m_dtype,
        "ln_res_adapter",
    )

    c_model, c_tok = mas.load_agent_model_and_tokenizer(
        str(critic_dir), dev, m_dtype, trust_remote_code, "critic"
    )
    c_hidden = int(c_model.get_input_embeddings().weight.size(-1))
    c_inner = mas.load_inner_adapter_module(
        str(resolve_inner_adapter(critic_dir, "code")),
        c_hidden,
        dev,
        m_dtype,
        "ln_res_adapter",
    )

    o12_path = str(outer_paths["outer_12"])
    o12_out = mas.infer_outer_adapter_out_dim_from_file(o12_path)
    o12 = mas.load_outer_adapter_module(
        o12_path, p_hidden, o12_out, "outer_ln_res_adapter", dev, o_dtype
    )

    p_ep = RoleEndpoint("sender", p_model, p_tok, p_inner, p_hidden, dev, m_dtype, str(repos["planner"]))
    c_ep = RoleEndpoint("receiver", c_model, c_tok, c_inner, c_hidden, dev, m_dtype, str(repos["critic"]))
    return LatentRecursiveBackend(
        endpoints={"sender": p_ep, "receiver": c_ep},
        outer_adapters={("sender", "receiver"): ("outer_12", o12)},
        default_latent_steps=latent_steps,
        seed=seed,
    )


def run_checkpoint_probe(
    *,
    device: str = "cuda",
    style: str = "mixture",
    latent_steps: int = 32,
    seed: int = 42,
    dtype: str = "auto",
    outer_dtype: str = "auto",
    max_new_tokens: int = 32,
    code_repo: str = BINDING_A_CODE_REPO,
    summarizer_repo: str = BINDING_A_SUMMARIZER_REPO,
    outer_repo: str = BINDING_A_OUTER_REPO,
    check_reverse: bool = False,
    sender_prompt: str = DEFAULT_SENDER_PROMPT,
    receiver_prompt: str = DEFAULT_RECEIVER_PROMPT,
) -> dict[str, Any]:
    """Run Gate 0.4 probe against real RecursiveMAS checkpoints on CUDA/MPS/CPU."""
    t0 = time.perf_counter()
    if style == "mixture":
        backend = LatentRecursiveBackend.from_binding_a_checkpoints(
            device=device,
            dtype=dtype,
            outer_dtype=outer_dtype,
            latent_steps=latent_steps,
            seed=seed,
            code_repo=code_repo,
            summarizer_repo=summarizer_repo,
            outer_repo=outer_repo,
            load_reverse=check_reverse,
        )
    else:
        backend = _load_sequential_pair_backend(
            style=style,
            device=device,
            dtype=dtype,
            outer_dtype=outer_dtype,
            latent_steps=latent_steps,
            seed=seed,
        )

    bundle = backend.produce_handoff("sender", "receiver", sender_prompt, latent_steps=latent_steps)
    delta = backend.measure_injection_delta("receiver", receiver_prompt, bundle, slot_marker=LATENT_SLOT)
    gen = backend.inject_and_generate(
        "receiver",
        receiver_prompt,
        bundle,
        max_new_tokens=max_new_tokens,
        slot_marker=LATENT_SLOT,
    )

    reverse_report: dict[str, Any] | None = None
    if check_reverse and ("receiver", "sender") in backend.outer_adapters:
        rev_bundle = backend.produce_handoff(
            "receiver", "sender", receiver_prompt, latent_steps=latent_steps
        )
        rev_delta = backend.measure_injection_delta(
            "sender", f"Apply feedback:\n{LATENT_SLOT}\nCode:", rev_bundle, slot_marker=LATENT_SLOT
        )
        reverse_report = {
            "edge_key": rev_bundle.edge_key,
            "latent_shape": list(rev_bundle.latent_shape),
            "latent_norm": round(float(rev_bundle.latent_norm), 6),
            "cos_in_out": round(float(rev_bundle.cos_in_out), 6),
            "receiver_injection_delta": round(float(rev_delta), 6),
            "all_finite": bool(rev_bundle.all_finite and math.isfinite(rev_delta)),
        }

    all_finite = bool(
        bundle.all_finite
        and math.isfinite(bundle.latent_norm)
        and math.isfinite(bundle.cos_in_out)
        and math.isfinite(delta)
        and (reverse_report is None or reverse_report["all_finite"])
    )
    wall_seconds = time.perf_counter() - t0
    verdict = _interpret_verdict(all_finite, delta, bundle.cos_in_out, mode="checkpoint")

    payload: dict[str, Any] = {
        "mode": "checkpoint",
        "style": style,
        "edge_key": bundle.edge_key,
        "sender_repo": backend.endpoints["sender"].repo_id,
        "receiver_repo": backend.endpoints["receiver"].repo_id,
        "sender_hidden_size": backend.endpoints["sender"].hidden_size,
        "receiver_hidden_size": backend.endpoints["receiver"].hidden_size,
        "latent_steps": latent_steps,
        "latent_shape": list(bundle.latent_shape),
        "latent_norm": round(float(bundle.latent_norm), 6),
        "cos_in_out": round(float(bundle.cos_in_out), 6),
        "cos_in_out_mode": bundle.cos_in_out_mode,
        "receiver_injection_delta": round(float(delta), 6),
        "receiver_generated_tokens": int(gen["generated_tokens"]),
        "receiver_preview": str(gen["text"])[:200],
        "dtype": bundle.dtype,
        "device": bundle.device,
        "seed": int(seed),
        "all_finite": all_finite,
        "gpu_seconds": bundle.gpu_seconds,
        "wall_clock_seconds": round(wall_seconds, 4),
        "verdict": verdict,
    }
    if reverse_report is not None:
        payload["reverse_check"] = reverse_report
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gate 0.4 latent-channel receiver smoke CLI")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run fast deterministic CPU smoke test with tiny synthetic HF models (no downloads).",
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "mps", "cpu"),
        default=None,
        help="Execution device (defaults to cpu with --smoke, else cuda).",
    )
    parser.add_argument(
        "--style",
        default="mixture",
        help="RecursiveMAS topology style for real checkpoint mode (default: mixture / Binding A).",
    )
    parser.add_argument(
        "--latent_steps",
        type=int,
        default=None,
        help="Autoregressive latent rollout steps (default: 4 in --smoke, 32 in checkpoint mode).",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=None,
        help="Receiver generation budget (default: 8 in --smoke, 32 in checkpoint mode).",
    )
    parser.add_argument("--dtype", default="auto", help="Model dtype (float32, bfloat16, float16, auto).")
    parser.add_argument("--outer_dtype", default="auto", help="Outer adapter dtype.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--sender_hidden", type=int, default=32, help="Synthetic sender hidden_size (--smoke).")
    parser.add_argument(
        "--receiver_hidden", type=int, default=48, help="Synthetic receiver hidden_size (--smoke)."
    )
    parser.add_argument("--code_repo", default=BINDING_A_CODE_REPO)
    parser.add_argument("--summarizer_repo", default=BINDING_A_SUMMARIZER_REPO)
    parser.add_argument("--outer_repo", default=BINDING_A_OUTER_REPO)
    parser.add_argument(
        "--check_reverse",
        action="store_true",
        help="Also verify reverse outer_s2 direction in Binding A checkpoint mode.",
    )
    parser.add_argument(
        "--output_json",
        type=Path,
        default=None,
        help="Write structured JSON artifact to this path.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress stdout JSON print (still writes --output_json).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.smoke:
        result = run_smoke_probe(
            seed=args.seed,
            latent_steps=args.latent_steps if args.latent_steps is not None else 4,
            sender_hidden=args.sender_hidden,
            receiver_hidden=args.receiver_hidden,
            max_new_tokens=args.max_new_tokens if args.max_new_tokens is not None else 8,
        )
    else:
        device = args.device or "cuda"
        result = run_checkpoint_probe(
            device=device,
            style=args.style,
            latent_steps=args.latent_steps if args.latent_steps is not None else 32,
            seed=args.seed,
            dtype=args.dtype,
            outer_dtype=args.outer_dtype,
            max_new_tokens=args.max_new_tokens if args.max_new_tokens is not None else 32,
            code_repo=args.code_repo,
            summarizer_repo=args.summarizer_repo,
            outer_repo=args.outer_repo,
            check_reverse=args.check_reverse,
        )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    if not args.quiet:
        print(json.dumps(result, indent=2))

    if not result["all_finite"] or float(result["receiver_injection_delta"]) <= 0.0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
