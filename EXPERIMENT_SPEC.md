# Experiment Spec: Gate 0.4 Receiver Smoke & Gate 1 (Exp 0) Deep Agents Latent-Delegation Harness

- **Experiment ID**: `exp0-harness-spike`
- **Baseline Commit**: `34b3742` (`cursor/port-deepagents-latent-d335`)
- **Date / Owner**: `2026-12-26` / Overnight Track 1

## 1. Hypothesis & Target Metric
- **Hypothesis**:
  1. **Gate 0.4 (Receiver Smoke)**: Post-outer-link latent embeddings (`CrossModelAdapter` / `outer_2s`) injected into a receiving causal LM via `inputs_embeds` measurably perturb receiver next-token logits/hidden states relative to an uninjected control (`receiver_injection_delta > 0`), with finite activations and non-collapsed outer-link geometry (`cos_in_out` finite and `< 0.95` on real checkpoints).
  2. **Gate 1 / Exp 0 (Harness Spike)**: A single shared 3-role graph (`plan -> implement -> review`) can run both `text_da` (natural-language delegation) and `latent_da` (RecursiveMAS post-outer-link latent bundle + minimal `ToolMessage` stub) on the isolated golden multi-file fixture (`golden-throughput-v1`) with identical roles, tools, prompts, and sandboxed test evaluation, producing 100% schema-complete handoff logs (`experiments/exp0-harness-spike.md`).
- **Primary Metric**:
  - Gate 0.4: `all_finite == True` and `receiver_injection_delta > 0.0` (proof of live `inputs_embeds` consumption, no silent text fallback).
  - Exp 0: End-to-end completion without harness crash on both `text_da` and `latent_da`, 100% handoff schema completeness (`0` missing/invalid fields), and captured isolated test pass/fail results + workspace diff.
- **Secondary Metrics**: `cos_in_out`, `latent_norm`, `latent_shape`, `prompt_tokens`, `completion_tokens`, `forward_passes`, `wall_clock_seconds`, `gpu_seconds` (when CUDA is active).
- **Success Criterion**:
  - Local `--smoke` (tiny synthetic CPU models, `float32`, `seed=42`): Gate 0.4 JSON artifact valid with `all_finite=True`, finite `cos_in_out`, and `receiver_injection_delta > 0`; Exp 0 completes `plan -> implement -> review` for both `text_da` and `latent_da` with isolated golden fixture copies, sandboxed test execution, and 0 schema violations; `.claude/hooks/validate_smoke.sh` passes in `<10s` with exit `0` and `0` bytes stdout.
  - Real GPU execution (RunPod RTX 4090, Binding A: `Mixture-Code-Qwen2.5-Coder-3B` <-> `Mixture-Summarizer-Qwen3.5-2B` via `outer_2s` / `outer_s2`, `latent_steps=32`, `bfloat16`): Gate 0.4 produces non-degenerate receiver generation with finite `cos_in_out < 0.95` and `receiver_injection_delta > 0`; Exp 0 completes both arms cleanly with schema-valid logs.

## 2. Delta Scope (Bridge / Adapter / Reward / Harness)
- **Delta**: Implement the reproducible Gate 0.4 receiver smoke CLI and the Gate 1 / Exp 0 Deep Agents latent-delegation harness modules (`hf_chat_model.py`, `latent_backend.py`, `latent_middleware.py`, `run_exp0.py`) plus optional harness requirements and `unittest` coverage, without touching locked upstream files or root `requirements.txt`.
- **Files & Function Signatures to Touch**:
  - `integrations/deepagents_latent/requirements.txt`: optional Deep Agents harness dependencies (`langchain-core`, `langgraph`, `deepagents`).
  - `integrations/deepagents_latent/scripts/gate0_4_receiver_smoke.py`:
    - `run_smoke_probe(seed: int = 42, latent_steps: int = 4, sender_hidden: int = 32, receiver_hidden: int = 48) -> dict[str, Any]`
    - `run_checkpoint_probe(device: str, style: str, latent_steps: int, seed: int, dtype: str, outer_dtype: str, ...) -> dict[str, Any]`
    - `main(argv: Sequence[str] | None = None) -> int`
  - `integrations/deepagents_latent/hf_chat_model.py`:
    - `cache_seq_len(past: Any) -> int`
    - `crop_cache(past: Any, num_tokens_to_remove: int) -> Any`
    - `generate_with_cache(model: Any, input_ids: torch.Tensor, *, attention_mask: torch.Tensor | None = None, past_key_values: Any = None, max_new_tokens: int = 32, **generate_kwargs: Any) -> torch.Tensor`
    - `class LocalHFChatModel(...)`: `bind_tools(self, tools, *, tool_choice=None, **kwargs)`, `generate_with_latent(self, messages, *, latent_bundle=None, slot_marker=..., tools=None, ...)`
  - `integrations/deepagents_latent/latent_backend.py`:
    - `ensure_inference_on_path() -> Path`
    - `compute_cos_in_out(pre_outer: torch.Tensor, post_outer: torch.Tensor, outer_adapter: Any | None = None) -> tuple[float, str]`
    - `class LatentBundle(...)`
    - `class LatentRecursiveBackend(...)`: `from_synthetic_smoke(...)`, `from_binding_a_checkpoints(...)`, `produce_handoff(...)`, `measure_injection_delta(...)`, `inject_and_generate(...)`
  - `integrations/deepagents_latent/latent_middleware.py`:
    - `class DelegationState(...)` (uses `OmitFromOutput` when `langgraph` is installed, never `PrivateStateAttr`)
    - `class HandoffRecord(...)`
    - `validate_handoff_records(records: Sequence[Mapping[str, Any]], *, expected_condition: str | None = None, expected_transitions: Sequence[tuple[str, str]] | None = None) -> list[str]`
    - `class LatentDelegationMiddleware(...)`: `emit_handoff(...)`, `wrap_model_call(...)`
  - `integrations/deepagents_latent/run_exp0.py`:
    - `build_shared_graph_config(condition: str, *, roles=..., tools=..., task_id=...) -> dict[str, Any]`
    - `run_sandboxed_tests(workspace: Path, *, timeout_seconds: int = 30, use_macos_sandbox: bool = True) -> dict[str, Any]`
    - `run_exp0(condition: str, *, smoke: bool, output_dir: Path, seed: int = 42, device: str = "cpu", ...) -> dict[str, Any]`
    - `main(argv: Sequence[str] | None = None) -> int`
  - `integrations/deepagents_latent/tests/test_hf_chat_model.py`, `test_gate0_4_receiver_smoke.py`, `test_run_exp0.py`: `unittest` suites covering all `PLAN.md` §11 traps, Gate 0.4 end-to-end, and Exp 0 end-to-end (`text_da` and `latent_da`).
- **Locked / Out-of-Scope**: `inference/`, `train/`, `PROPOSAL.md`, `experiments/exp*.md`, root `requirements.txt`, released adapter manifests.

## 3. Expected Tensor, Shape & Dtype Contracts

| Stage / Boundary | Tensor | Shape | Dtype | Device | Invariant |
| --- | --- | --- | --- | --- | --- |
| Sender prompt embed | `input_embeds` | `[B, T_prompt, D_src]` | `float32` (smoke/CPU) / `bfloat16` (GPU) | explicit | `attention_mask.shape == [B, T_prompt]`, `all_finite` |
| Sender rollout (`autoregressive_latent_rollout`) | `hidden_rollout` | `[B, T_lat, D_src]` | `model_dtype` | explicit | `T_lat == latent_steps > 0`, `torch.isfinite` |
| Inner `Adapter` (`ln_res_adapter`) | `self_latent` | `[B, T_lat, D_src]` | `embed_dtype` | explicit | `torch.isfinite`, residual preserved |
| Outer `CrossModelAdapter` (`outer_ln_res_adapter`) | `mapped` | `[B, T_lat, D_dst]` | `outer_dtype` -> receiver `embed_dtype` | explicit | `torch.isfinite`; `cos_in_out` direct if `D_src == D_dst` else via `residual_proj` |
| Receiver slot injection | `inputs_embeds` | `[B, T_pre + T_lat + T_suf, D_dst]` | receiver `embed_dtype` | explicit | `torch.isfinite`; `receiver_injection_delta > 0` vs uninjected `[B, T_pre + T_suf, D_dst]` |
| KV cache (`DynamicCache` / tuple fallback) | `past_key_values` | `[B, H_kv, T_kv, D_head]` per layer | `model_dtype` | explicit | `cache_seq_len(past)` via `get_seq_length()`; `crop_cache(past, n)` yields exact `max(0, L - n)`; no explicit `cache_position` passed to `generate()` |

## 4. Reproducibility & Logging
- **Seed**: `42` (`TOKENIZERS_PARALLELISM=false`, `MAS_FORCE_DISABLE_TORCHVISION=1`)
- **Log Output**:
  - Gate 0.4: JSON artifact written to `--output_json` (e.g., `results/gate0_4_smoke.json` or `/tmp/gate0_4_smoke.json`).
  - Exp 0: Per-run directory under `--output_dir` containing `run_summary.json`, `handoffs.jsonl`, `graph_config.json`, `workspace.diff`, and `test_output.txt`.

## 5. `<10s` Smoke Test Command
```bash
.claude/hooks/validate_smoke.sh
TOKENIZERS_PARALLELISM=false MAS_FORCE_DISABLE_TORCHVISION=1 .venv/bin/python integrations/deepagents_latent/scripts/gate0_4_receiver_smoke.py --smoke --output_json /tmp/gate0_4_smoke.json
TOKENIZERS_PARALLELISM=false MAS_FORCE_DISABLE_TORCHVISION=1 .venv/bin/python integrations/deepagents_latent/run_exp0.py --condition text_da --smoke --output_dir /tmp/exp0_text_smoke --seed 42 --device cpu
TOKENIZERS_PARALLELISM=false MAS_FORCE_DISABLE_TORCHVISION=1 .venv/bin/python integrations/deepagents_latent/run_exp0.py --condition latent_da --smoke --output_dir /tmp/exp0_latent_smoke --seed 42 --device cpu
```
- **Pass Criteria**: Exit code `0`, `validate_smoke.sh` completes in `<10s` with `0` bytes stdout on pass, all `PLAN.md` §11 trap tests pass, Gate 0.4 reports `all_finite=true` and `receiver_injection_delta > 0`, and Exp 0 passes 100% handoff schema validation for both `text_da` and `latent_da`.
