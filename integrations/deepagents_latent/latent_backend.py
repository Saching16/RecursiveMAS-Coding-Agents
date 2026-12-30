"""Persistent RecursiveMAS latent sidecar for Deep Agents delegation boundaries.

Wraps `inference/modeling.py` (`Adapter`, `CrossModelAdapter`) and the lower-level
primitives in `inference/inference_utils/inference_mas.py` (`autoregressive_latent_rollout`,
`run_inner_adapter`, `run_outer_adapter`) without calling batch-reloading helpers
like `run_hie_expert_latent_stage` (`PLAN.md` §4) or downloading full 27 GB style
bundles via `resolve_mas_paths` (`PLAN.md` §2).

Inserts `<repo>/inference` onto `sys.path` via `ensure_inference_on_path()` so
bare sibling imports inside `inference/` (`from prompts import ...`, `from hf_resolver
import ...`) resolve cleanly regardless of the caller's working directory.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .hf_chat_model import LATENT_SLOT, SyntheticChatTokenizer, generate_from_embeds
from .instrumentation import CallRecord, RunMetrics

BINDING_A_CODE_REPO = "RecursiveMAS/Mixture-Code-Qwen2.5-Coder-3B"
BINDING_A_SUMMARIZER_REPO = "RecursiveMAS/Mixture-Summarizer-Qwen3.5-2B"
BINDING_A_OUTER_REPO = "RecursiveMAS/Mixture-Outerlinks"


def ensure_inference_on_path() -> Path:
    """Ensure `<repo>/inference` is on `sys.path` for bare sibling imports."""
    repo_root = Path(__file__).resolve().parents[2]
    inference_dir = (repo_root / "inference").resolve()
    inf_str = str(inference_dir)
    if inf_str not in sys.path:
        sys.path.insert(0, inf_str)
    return inference_dir


def resolve_torch_dtype(dtype: str | torch.dtype, device: torch.device) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    key = str(dtype or "auto").strip().lower()
    if key in ("float32", "fp32"):
        return torch.float32
    if key in ("bfloat16", "bf16"):
        return torch.bfloat16 if device.type != "cpu" else torch.float32
    if key in ("float16", "fp16"):
        return torch.float16 if device.type != "cpu" else torch.float32
    if key == "auto":
        if device.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if device.type == "mps":
            return torch.float16
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype}")


def compute_cos_in_out(
    pre_outer: torch.Tensor,
    post_outer: torch.Tensor,
    outer_adapter: Any | None = None,
) -> tuple[float, str]:
    """Compute mean per-token cosine similarity across an outer link.

    When `D_in == D_out` (e.g., Binding A `2048 -> 2048`), computes the direct
    cosine `cos(pre_outer, post_outer)` matching `notebooks/latent_channel_smoke.ipynb`.
    When `D_in != D_out` (e.g., cross-width synthetic `32 -> 48`), projects
    `pre_outer` through `outer_adapter.residual_proj` into target space so the
    metric stays well-defined and finite.
    """
    x = pre_outer.unsqueeze(0) if pre_outer.dim() == 2 else pre_outer
    y = post_outer.unsqueeze(0) if post_outer.dim() == 2 else post_outer

    if x.size(-1) == y.size(-1):
        cos = F.cosine_similarity(x.float(), y.float(), dim=-1)
        mode = "direct"
    elif outer_adapter is not None and hasattr(outer_adapter, "residual_proj"):
        proj_layer = outer_adapter.residual_proj
        with torch.no_grad():
            proj_x = proj_layer(x.to(device=proj_layer.weight.device, dtype=proj_layer.weight.dtype))
        cos = F.cosine_similarity(proj_x.float().to(y.device), y.float(), dim=-1)
        mode = "residual_proj"
    else:
        min_d = min(x.size(-1), y.size(-1))
        cos = F.cosine_similarity(x[..., :min_d].float(), y[..., :min_d].float(), dim=-1)
        mode = "truncated"

    val = float(cos.reshape(-1).mean().item())
    if not math.isfinite(val):
        raise ValueError(f"Non-finite cos_in_out computed ({val})")
    return val, mode


@dataclass
class RoleEndpoint:
    """One persistent agent model + tokenizer + inner adapter."""

    role: str
    model: Any
    tokenizer: Any
    inner_adapter: Any
    hidden_size: int
    device: torch.device
    dtype: torch.dtype
    repo_id: str = "synthetic"


@dataclass
class LatentBundle:
    """Post-outer-link latent handoff tensor plus channel-health metadata."""

    tensor: torch.Tensor
    source_role: str
    target_role: str
    edge_key: str
    latent_shape: list[int]
    latent_norm: float
    cos_in_out: float
    cos_in_out_mode: str
    dtype: str
    device: str
    all_finite: bool
    prompt_tokens: int
    latent_steps: int
    wall_clock_seconds: float
    gpu_seconds: float | None = None
    round_index: int = 0

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "source_role": self.source_role,
            "target_role": self.target_role,
            "edge_key": self.edge_key,
            "round_index": self.round_index,
            "latent_shape": list(self.latent_shape),
            "latent_norm": self.latent_norm,
            "cos_in_out": self.cos_in_out,
            "cos_in_out_mode": self.cos_in_out_mode,
            "dtype": self.dtype,
            "device": self.device,
            "all_finite": self.all_finite,
            "prompt_tokens": self.prompt_tokens,
            "latent_steps": self.latent_steps,
            "wall_clock_seconds": self.wall_clock_seconds,
            "gpu_seconds": self.gpu_seconds,
        }


class LatentRecursiveBackend:
    """Persistent RecursiveMAS latent rollout, outer-link mapping, and receiver injection."""

    def __init__(
        self,
        endpoints: dict[str, RoleEndpoint],
        outer_adapters: dict[tuple[str, str], tuple[str, Any]],
        *,
        default_latent_steps: int = 4,
        seed: int = 42,
    ) -> None:
        self.endpoints = endpoints
        self.outer_adapters = outer_adapters
        self.default_latent_steps = int(default_latent_steps)
        self.seed = int(seed)

    @classmethod
    def from_synthetic_smoke(
        cls,
        *,
        seed: int = 42,
        latent_steps: int = 4,
        sender_hidden: int = 32,
        receiver_hidden: int = 48,
        vocab_size: int = 256,
        device: str = "cpu",
    ) -> "LatentRecursiveBackend":
        """Build tiny deterministic CPU HF models + RecursiveMAS adapters for `--smoke`.

        Uses `Qwen2ForCausalLM` (`hidden_size=sender_hidden`) as worker/code expert
        and `LlamaForCausalLM` (`hidden_size=receiver_hidden`) as orchestrator/receiver,
        with both forward (`outer_2s`: sender->receiver) and reverse (`outer_s2`:
        receiver->sender) `CrossModelAdapter`s so both Gate 0.4 and the 3-role
        Exp 0 graph (`plan -> implement -> review`) run in milliseconds.
        """
        ensure_inference_on_path()
        from modeling import Adapter, CrossModelAdapter
        from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

        torch.manual_seed(seed)
        dev = torch.device(device)
        dtype = torch.float32

        tokenizer = SyntheticChatTokenizer(vocab_size=vocab_size)

        sender_cfg = Qwen2Config(
            vocab_size=vocab_size,
            hidden_size=sender_hidden,
            intermediate_size=sender_hidden * 2,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=4096,
            pad_token_id=tokenizer.pad_token_id,
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        sender_model = Qwen2ForCausalLM(sender_cfg).to(device=dev, dtype=dtype).eval()
        sender_inner = Adapter(sender_hidden, "ln_res_adapter").to(device=dev, dtype=dtype).eval()

        receiver_cfg = LlamaConfig(
            vocab_size=vocab_size,
            hidden_size=receiver_hidden,
            intermediate_size=receiver_hidden * 2,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=4096,
            pad_token_id=tokenizer.pad_token_id,
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        receiver_model = LlamaForCausalLM(receiver_cfg).to(device=dev, dtype=dtype).eval()
        receiver_inner = Adapter(receiver_hidden, "ln_res_adapter").to(device=dev, dtype=dtype).eval()

        outer_2s = CrossModelAdapter(sender_hidden, receiver_hidden, "outer_ln_res_adapter").to(
            device=dev, dtype=dtype
        ).eval()
        outer_s2 = CrossModelAdapter(receiver_hidden, sender_hidden, "outer_ln_res_adapter").to(
            device=dev, dtype=dtype
        ).eval()

        worker_ep = RoleEndpoint(
            role="implement",
            model=sender_model,
            tokenizer=tokenizer,
            inner_adapter=sender_inner,
            hidden_size=sender_hidden,
            device=dev,
            dtype=dtype,
            repo_id="synthetic/qwen2-worker",
        )
        orch_ep = RoleEndpoint(
            role="orchestrator",
            model=receiver_model,
            tokenizer=tokenizer,
            inner_adapter=receiver_inner,
            hidden_size=receiver_hidden,
            device=dev,
            dtype=dtype,
            repo_id="synthetic/llama-orchestrator",
        )

        endpoints = {
            "sender": worker_ep,
            "receiver": orch_ep,
            "code": worker_ep,
            "summarizer": orch_ep,
            "plan": orch_ep,
            "implement": worker_ep,
            "review": orch_ep,
        }
        outer_adapters = {
            ("sender", "receiver"): ("outer_2s", outer_2s),
            ("receiver", "sender"): ("outer_s2", outer_s2),
            ("code", "summarizer"): ("outer_2s", outer_2s),
            ("summarizer", "code"): ("outer_s2", outer_s2),
            ("implement", "review"): ("outer_2s", outer_2s),
            ("plan", "implement"): ("outer_s2", outer_s2),
        }
        return cls(
            endpoints=endpoints,
            outer_adapters=outer_adapters,
            default_latent_steps=latent_steps,
            seed=seed,
        )

    @classmethod
    def from_binding_a_checkpoints(
        cls,
        *,
        device: str = "cuda",
        dtype: str | torch.dtype = "bfloat16",
        outer_dtype: str | torch.dtype = "bfloat16",
        latent_steps: int = 32,
        seed: int = 42,
        code_repo: str = BINDING_A_CODE_REPO,
        summarizer_repo: str = BINDING_A_SUMMARIZER_REPO,
        outer_repo: str = BINDING_A_OUTER_REPO,
        load_reverse: bool = True,
        trust_remote_code: bool = True,
    ) -> "LatentRecursiveBackend":
        """Load Binding A (`Mixture-Code-3B` <-> `Mixture-Summarizer-2B`) via targeted `snapshot_repo`.

        Never calls `resolve_mas_paths('mixture')` (which would download ~27 GB
        including Science/Math experts; see `PLAN.md` §2).
        """
        ensure_inference_on_path()
        from hf_resolver import resolve_inner_adapter, resolve_outer_paths, snapshot_repo
        from inference_utils import inference_mas as mas

        torch.manual_seed(seed)
        dev = torch.device(device)
        m_dtype = resolve_torch_dtype(dtype, dev)
        o_dtype = resolve_torch_dtype(outer_dtype, dev)

        code_dir = snapshot_repo(code_repo)
        sum_dir = snapshot_repo(summarizer_repo)
        outer_dir = snapshot_repo(outer_repo)
        outer_paths = resolve_outer_paths(outer_dir, task=None)

        code_model, code_tok = mas.load_agent_model_and_tokenizer(
            model_name_or_path=str(code_dir),
            device=dev,
            dtype=m_dtype,
            trust_remote_code=trust_remote_code,
            agent_name="code",
        )
        code_hidden = int(code_model.get_input_embeddings().weight.size(-1))
        code_inner = mas.load_inner_adapter_module(
            adapter_path=str(resolve_inner_adapter(code_dir, None)),
            hidden_size=code_hidden,
            device=dev,
            dtype=m_dtype,
            fallback_adapter_type="ln_res_adapter",
        )

        sum_model, sum_tok = mas.load_agent_model_and_tokenizer(
            model_name_or_path=str(sum_dir),
            device=dev,
            dtype=m_dtype,
            trust_remote_code=trust_remote_code,
            agent_name="summarizer",
        )
        sum_hidden = int(sum_model.get_input_embeddings().weight.size(-1))
        sum_inner = mas.load_inner_adapter_module(
            adapter_path=str(resolve_inner_adapter(sum_dir, None)),
            hidden_size=sum_hidden,
            device=dev,
            dtype=m_dtype,
            fallback_adapter_type="ln_res_adapter",
        )

        outer_2s_path = str(outer_paths["outer_2s"])
        out_2s_dim = mas.infer_outer_adapter_out_dim_from_file(outer_2s_path)
        if out_2s_dim != sum_hidden:
            raise RuntimeError(f"outer_2s out_dim={out_2s_dim} != summarizer hidden={sum_hidden}")
        outer_2s = mas.load_outer_adapter_module(
            adapter_path=outer_2s_path,
            in_dim=code_hidden,
            out_dim=out_2s_dim,
            adapter_type="outer_ln_res_adapter",
            device=dev,
            dtype=o_dtype,
        )

        code_ep = RoleEndpoint(
            role="code",
            model=code_model,
            tokenizer=code_tok,
            inner_adapter=code_inner,
            hidden_size=code_hidden,
            device=dev,
            dtype=m_dtype,
            repo_id=code_repo,
        )
        sum_ep = RoleEndpoint(
            role="summarizer",
            model=sum_model,
            tokenizer=sum_tok,
            inner_adapter=sum_inner,
            hidden_size=sum_hidden,
            device=dev,
            dtype=m_dtype,
            repo_id=summarizer_repo,
        )

        endpoints = {
            "sender": code_ep,
            "receiver": sum_ep,
            "code": code_ep,
            "summarizer": sum_ep,
            "plan": sum_ep,
            "implement": code_ep,
            "review": sum_ep,
        }
        outer_adapters: dict[tuple[str, str], tuple[str, Any]] = {
            ("sender", "receiver"): ("outer_2s", outer_2s),
            ("code", "summarizer"): ("outer_2s", outer_2s),
            ("implement", "review"): ("outer_2s", outer_2s),
        }

        if load_reverse and "outer_s2" in outer_paths:
            outer_s2_path = str(outer_paths["outer_s2"])
            out_s2_dim = mas.infer_outer_adapter_out_dim_from_file(outer_s2_path)
            if out_s2_dim != code_hidden:
                raise RuntimeError(f"outer_s2 out_dim={out_s2_dim} != code hidden={code_hidden}")
            outer_s2 = mas.load_outer_adapter_module(
                adapter_path=outer_s2_path,
                in_dim=sum_hidden,
                out_dim=out_s2_dim,
                adapter_type="outer_ln_res_adapter",
                device=dev,
                dtype=o_dtype,
            )
            outer_adapters[("receiver", "sender")] = ("outer_s2", outer_s2)
            outer_adapters[("summarizer", "code")] = ("outer_s2", outer_s2)
            outer_adapters[("plan", "implement")] = ("outer_s2", outer_s2)

        return cls(
            endpoints=endpoints,
            outer_adapters=outer_adapters,
            default_latent_steps=latent_steps,
            seed=seed,
        )

    def _encode_prompt(self, ep: RoleEndpoint, prompt: str) -> list[int]:
        apply_fn = getattr(ep.tokenizer, "apply_chat_template", None)
        if callable(apply_fn) and getattr(ep.tokenizer, "chat_template", None):
            try:
                rendered = apply_fn(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except TypeError:
                rendered = prompt
        else:
            rendered = prompt
        encoded = ep.tokenizer(rendered, add_special_tokens=False)
        ids = encoded["input_ids"]
        if torch.is_tensor(ids):
            ids = ids.squeeze(0).tolist()
        elif ids and isinstance(ids[0], list):
            ids = ids[0]
        out = [int(x) for x in ids]
        if not out:
            out = [getattr(ep.tokenizer, "bos_token_id", 1) or 1]
        return out

    @torch.no_grad()
    def produce_handoff(
        self,
        source_role: str,
        target_role: str,
        prompt: str,
        *,
        latent_steps: int | None = None,
        round_index: int = 0,
        metrics: RunMetrics | None = None,
    ) -> LatentBundle:
        """Run sender autoregressive latent rollout + inner + outer adapters."""
        ensure_inference_on_path()
        from inference_utils import inference_mas as mas

        if source_role not in self.endpoints:
            raise KeyError(f"Unknown source_role: {source_role}")
        if (source_role, target_role) not in self.outer_adapters:
            raise KeyError(f"No outer adapter registered for edge {source_role!r} -> {target_role!r}")

        sender = self.endpoints[source_role]
        edge_key, outer_adapter = self.outer_adapters[(source_role, target_role)]
        steps = int(latent_steps if latent_steps is not None else self.default_latent_steps)
        if steps <= 0:
            raise ValueError(f"latent_steps must be > 0, got {steps}")

        t0 = time.perf_counter()
        use_cuda_timer = sender.device.type == "cuda" and torch.cuda.is_available()
        start_evt = torch.cuda.Event(enable_timing=True) if use_cuda_timer else None
        end_evt = torch.cuda.Event(enable_timing=True) if use_cuda_timer else None
        if start_evt is not None:
            start_evt.record()

        prompt_ids = self._encode_prompt(sender, prompt)
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=sender.device)
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)
        embed_layer = sender.model.get_input_embeddings()
        embed_dtype = embed_layer.weight.dtype
        input_embeds = embed_layer(input_ids)

        hidden_rollout = mas.autoregressive_latent_rollout(
            model=sender.model,
            rollout_inner_adapter=sender.inner_adapter,
            input_embeds=input_embeds,
            attention_mask=attention_mask,
            latent_steps=steps,
        )
        self_latent = mas.run_inner_adapter(
            sender.inner_adapter, hidden_rollout, output_dtype=embed_dtype
        )
        outer_param = next(outer_adapter.parameters(), None)
        outer_dtype = outer_param.dtype if outer_param is not None else embed_dtype
        mapped = mas.run_outer_adapter(
            outer_adapter, self_latent, output_dtype=outer_dtype
        )

        if end_evt is not None:
            end_evt.record()
            torch.cuda.synchronize(sender.device)
            gpu_seconds: float | None = float(start_evt.elapsed_time(end_evt)) / 1000.0  # type: ignore[union-attr]
        else:
            gpu_seconds = None
        wall_seconds = time.perf_counter() - t0

        all_finite = bool(
            torch.isfinite(hidden_rollout).all()
            and torch.isfinite(self_latent).all()
            and torch.isfinite(mapped).all()
        )
        if not all_finite:
            raise FloatingPointError(
                f"Non-finite latent tensor produced on edge {source_role} -> {target_role} ({edge_key})"
            )

        cos_val, cos_mode = compute_cos_in_out(self_latent, mapped, outer_adapter=outer_adapter)
        latent_norm = float(mapped.float().norm(dim=-1).mean().item())
        per_sample = mapped[0].detach()

        if metrics is not None:
            metrics.add(
                CallRecord(
                    kind="capture",
                    prompt_tokens=len(prompt_ids),
                    generated_tokens=0,
                    latent_steps=steps,
                    forward_passes=1 + steps,
                    wall_seconds=wall_seconds,
                )
            )

        return LatentBundle(
            tensor=per_sample,
            source_role=source_role,
            target_role=target_role,
            edge_key=edge_key,
            latent_shape=list(per_sample.shape),
            latent_norm=latent_norm,
            cos_in_out=cos_val,
            cos_in_out_mode=cos_mode,
            dtype=str(per_sample.dtype).replace("torch.", ""),
            device=str(per_sample.device),
            all_finite=all_finite,
            prompt_tokens=len(prompt_ids),
            latent_steps=steps,
            wall_clock_seconds=wall_seconds,
            gpu_seconds=gpu_seconds,
            round_index=round_index,
        )

    def build_receiver_inputs_embeds(
        self,
        target_role: str,
        prompt: str,
        bundle: LatentBundle | torch.Tensor | None = None,
        *,
        slot_marker: str = LATENT_SLOT,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build receiver `[1, T, D]` `inputs_embeds` with optional slot injection."""
        receiver = self.endpoints[target_role]
        embed_layer = receiver.model.get_input_embeddings()
        embed_dtype = embed_layer.weight.dtype
        hidden_size = receiver.hidden_size

        if slot_marker and slot_marker in prompt:
            prefix_text, suffix_text = prompt.split(slot_marker, 1)
        else:
            prefix_text, suffix_text = prompt, ""

        prefix_ids = self._encode_prompt(receiver, prefix_text) if prefix_text else []
        suffix_ids = (
            receiver.tokenizer(suffix_text, add_special_tokens=False)["input_ids"]
            if suffix_text
            else []
        )
        if torch.is_tensor(suffix_ids):
            suffix_ids = suffix_ids.squeeze(0).tolist()
        elif suffix_ids and isinstance(suffix_ids[0], list):
            suffix_ids = suffix_ids[0]
        suffix_ids = [int(x) for x in suffix_ids]

        parts: list[torch.Tensor] = []
        if prefix_ids:
            p_ids = torch.tensor([prefix_ids], dtype=torch.long, device=receiver.device)
            parts.append(embed_layer(p_ids).to(embed_dtype))

        if bundle is not None:
            lat = bundle.tensor if isinstance(bundle, LatentBundle) else bundle
            if lat.dim() == 2:
                lat = lat.unsqueeze(0)
            if lat.size(-1) != hidden_size:
                raise ValueError(
                    f"Receiver {target_role!r} hidden_size={hidden_size} != latent dim={lat.size(-1)}"
                )
            lat = lat.to(device=receiver.device, dtype=embed_dtype)
            if not torch.isfinite(lat).all():
                raise FloatingPointError("Latent bundle contains NaN or Inf before receiver injection")
            parts.append(lat)

        if suffix_ids:
            s_ids = torch.tensor([suffix_ids], dtype=torch.long, device=receiver.device)
            parts.append(embed_layer(s_ids).to(embed_dtype))

        if not parts:
            fallback_id = getattr(receiver.tokenizer, "bos_token_id", 1) or 1
            parts.append(
                embed_layer(torch.tensor([[fallback_id]], dtype=torch.long, device=receiver.device)).to(
                    embed_dtype
                )
            )

        inputs_embeds = torch.cat(parts, dim=1)
        attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=receiver.device)
        return inputs_embeds, attention_mask

    @torch.no_grad()
    def measure_injection_delta(
        self,
        target_role: str,
        prompt: str,
        bundle: LatentBundle | torch.Tensor,
        *,
        slot_marker: str = LATENT_SLOT,
    ) -> float:
        """L2 norm of receiver final-token logit shift: injected vs uninjected control."""
        receiver = self.endpoints[target_role]
        inj_embeds, inj_mask = self.build_receiver_inputs_embeds(
            target_role, prompt, bundle, slot_marker=slot_marker
        )
        ctrl_embeds, ctrl_mask = self.build_receiver_inputs_embeds(
            target_role, prompt, None, slot_marker=slot_marker
        )

        inj_out = receiver.model(inputs_embeds=inj_embeds, attention_mask=inj_mask, use_cache=False)
        ctrl_out = receiver.model(inputs_embeds=ctrl_embeds, attention_mask=ctrl_mask, use_cache=False)
        inj_logits = inj_out.logits[:, -1, :].float()
        ctrl_logits = ctrl_out.logits[:, -1, :].float()
        if not (torch.isfinite(inj_logits).all() and torch.isfinite(ctrl_logits).all()):
            raise FloatingPointError("Receiver logits contain NaN or Inf")
        delta = float((inj_logits - ctrl_logits).norm(dim=-1).mean().item())
        return delta

    @torch.no_grad()
    def inject_and_generate(
        self,
        target_role: str,
        prompt: str,
        bundle: LatentBundle,
        *,
        max_new_tokens: int = 16,
        slot_marker: str = LATENT_SLOT,
        metrics: RunMetrics | None = None,
        measure_delta: bool = False,
    ) -> dict[str, Any]:
        """Inject `bundle` into receiver `inputs_embeds` and generate continuation tokens."""
        receiver = self.endpoints[target_role]
        t0 = time.perf_counter()
        inj_embeds, inj_mask = self.build_receiver_inputs_embeds(
            target_role, prompt, bundle, slot_marker=slot_marker
        )
        pad_id = getattr(receiver.tokenizer, "pad_token_id", None)
        eos_id = getattr(receiver.tokenizer, "eos_token_id", None)
        if pad_id is None:
            pad_id = eos_id if eos_id is not None else 0

        sequences = generate_from_embeds(
            receiver.model,
            inj_embeds,
            attention_mask=inj_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )
        prompt_seq_len = int(inj_embeds.size(1))
        if sequences.size(1) > max_new_tokens and sequences.size(1) >= prompt_seq_len:
            new_tokens = sequences[0, prompt_seq_len:]
        else:
            new_tokens = sequences[0]
        text = receiver.tokenizer.decode(new_tokens, skip_special_tokens=True)
        wall_seconds = time.perf_counter() - t0

        delta = (
            self.measure_injection_delta(target_role, prompt, bundle, slot_marker=slot_marker)
            if measure_delta
            else None
        )

        if metrics is not None:
            metrics.add(
                CallRecord(
                    kind="prime",
                    prompt_tokens=prompt_seq_len - bundle.latent_steps,
                    generated_tokens=int(new_tokens.numel()),
                    latent_steps=bundle.latent_steps,
                    forward_passes=1 + int(new_tokens.numel()),
                    wall_seconds=wall_seconds,
                )
            )

        return {
            "text": text,
            "generated_tokens": int(new_tokens.numel()),
            "wall_clock_seconds": wall_seconds,
            "receiver_injection_delta": delta,
        }
