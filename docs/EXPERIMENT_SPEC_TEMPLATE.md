# Experiment Spec: <Short Title>

- **Experiment ID**: `expX-<slug>`
- **Baseline Commit**: `<git rev-parse --short HEAD>`
- **Date / Owner**: `<YYYY-MM-DD>` / `<name>`

## 1. Hypothesis & Target Metric
- **Hypothesis**: <Falsifiable claim; single controlled variable.>
- **Primary Metric**: <e.g., pass@1 / accuracy / resolve rate on target benchmark>
- **Secondary Metrics**: `cos(in, out)` mean/variance, output tokens, wall-clock seconds, observability score.
- **Success Criterion**: <Quantitative threshold to pass go/no-go gate.>

## 2. Delta Scope (Bridge / Adapter / Reward / Harness)
- **Delta**: <Exact change to `Adapter`, `CrossModelAdapter`, outer recursion, reward/loss, or delegation channel.>
- **Files & Function Signatures to Touch**:
  - `<path/to/file.py>`: `def fn_name(...) -> ...`
- **Locked / Out-of-Scope**: `PROPOSAL.md`, `experiments/exp*.md`, `requirements.txt`, released checkpoints.

## 3. Expected Tensor, Shape & Dtype Contracts
| Stage / Boundary | Tensor | Shape | Dtype | Device | Invariant |
| --- | --- | --- | --- | --- | --- |
| Inner `Adapter` | `h_in -> h_out` | `[B, T, D]` | `float32` / `bfloat16` | explicit | `torch.isfinite`, residual preserved |
| Outer `CrossModelAdapter` | `z_src -> z_dst` | `[B, T, D_in] -> [B, T, D_out]` | `outer_dtype` | explicit | `cos(in, out) << 1`, grad flows |
| Final decode / loss | `logits` / `loss` | `[B, T, V]` / `[]` | `float32` | explicit | finite scalar loss |

## 4. Reproducibility & Logging
- **Seed**: `42` (`TOKENIZERS_PARALLELISM=false`, `MAS_FORCE_DISABLE_TORCHVISION=1`)
- **Log Output**: `/tmp/<exp_id>.log` and `results/<exp_id>_handoffs.jsonl` (never dump raw logs to chat).

## 5. `<10s` Smoke Test Command
```bash
.claude/hooks/validate_smoke.sh
# Plus targeted 1-step/1-sample command with --smoke, --dry-run, --max_steps 1, or --num_samples 1:
```
- **Pass Criteria**: Exit code `0`, all shape/dtype/grad assertions pass, no `NaN`/`Inf`.
