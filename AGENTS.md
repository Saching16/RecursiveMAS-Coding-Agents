# RecursiveMAS-Coding-Agents — Shared Agent Rules

Single source of truth for Cursor and Claude Code. Keep changes minimal and token-efficient.

## Repo Map
- `inference/`: RecursiveMAS inference runner (`run.py`), `Adapter`/`CrossModelAdapter` (`modeling.py`), system loader, and benchmark evaluators (`inference_utils/`).
- `train/`: Inner-outer RecursiveLink training (`train_inner.py`, `train_outer.py`), training adapters (`model.py`), data loaders (`data.py`), and per-style outer loops (`outer/`).
- `integrations/`: Deep Agents latent-delegation package (`deepagents_latent/`): Exp 0 harness (`run_exp0.py`, `controls.py`), Gate 0 setup, metrics, and golden task fixture; plan and gate status in `PLAN.md`.
- `experiments/`: Locked experiment protocols (`exp0`–`exp4`) for Deep Agents latent vs. text delegation ablations.
- `notebooks/`: Colab latent-channel smoke test (`latent_channel_smoke.ipynb`).
- `docs/`: Experiment specification template (`EXPERIMENT_SPEC_TEMPLATE.md`).
- `assets/`: Paper and README figures.

## CLI Commands
- **Install**: `python3.12 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt -r integrations/deepagents_latent/requirements-test.txt` (or `uv pip install` with the same `-r` files)
- **Lint / syntax**: `.venv/bin/python -m compileall -q inference train` (run `ruff check inference train` if installed)
- **Typecheck**: `mypy --ignore-missing-imports inference train` (optional; not in `requirements.txt`)
- **Unit / shape tests**: `.claude/hooks/validate_smoke.sh` (compiles `inference/` + `train/` and runs `<3s` CPU shape/dtype/grad checks on `Adapter` & `CrossModelAdapter`, plus the `integrations/` unit tests and golden-fixture checks)
- **1-sample inference smoke**:
  `TOKENIZERS_PARALLELISM=false .venv/bin/python inference/run.py --style sequential_light --dataset medqa --device mps --num_samples 1 --batch_size 1 --num_recursive_rounds 1`
- **1-step inner train smoke**:
  `.venv/bin/python train/train_inner.py --model_name_or_path <model> --dataset_name <dataset> --batch_size 1 --max_steps 1 --seed 42 --save_dir /tmp/rmas_smoke`
- **1-step outer train smoke**:
  `.venv/bin/python train/train_outer.py --style sequential_light --dataset_name <dataset> --batch_size 1 --max_steps 1 --seed 42 --outer_lr 5e-4 --save_dir /tmp/rmas_smoke`

## Tensor, Shape & Reproducibility Conventions
- **Device**: Always pass `--device` explicitly (`cuda`, `mps`, or `cpu`). Never assume CUDA exists; on Apple Silicon default fallback in `inference/` is `cpu` unless `--device mps` is set.
- **Dtype**: Specify `--dtype` and `--outer_dtype` explicitly (`float32` on CPU; `bfloat16`/`float16` on GPU/MPS). Cast latent handoffs explicitly before `inputs_embeds` concatenation.
- **Shapes**: Document and assert `[B, T, D]` contracts across `Adapter` (`[B, T, D] -> [B, T, D]`) and `CrossModelAdapter` (`[B, T, D_in] -> [B, T, D_out]`). Verify `torch.isfinite(out).all()` in smoke checks.
- **Seeding**: Always pass `--seed 42` (or explicit int) and set `TOKENIZERS_PARALLELISM=false`, `MAS_FORCE_DISABLE_TORCHVISION=1`.
- **Logging**: Write run logs and handoff metrics (`cos(in, out)`, latent norm/shape, tokens, wall-clock) to `/tmp/` or `results/` JSONL files; never flood stdout.

## Hard Guardrails
- **No runaway runs**: Never launch full training (`--max_steps` defaults to `20000`) or full benchmark evaluations (`--num_samples` defaults to `-1`). Every training/eval command must include `--smoke`, `--dry-run`, `--max-steps`/`--max_steps`, or `--num_samples 1..5`.
- **No log dumps in chat**: Never paste large logs, full tracebacks, or raw generations into chat; inspect via log triage or `tail -n 35`.
- **Locked configs**: Never edit `PROPOSAL.md`, `experiments/exp*.md`, `requirements.txt`, or released adapter manifests without explicit user approval.
- **Sandboxing**: Treat generated code execution (`lcb_utils.py`, deliberation Python tool) as untrusted; keep secrets out of child processes.
