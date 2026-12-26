#!/usr/bin/env bash
set -uo pipefail

# Claude Code Stop hook: runs fast lint/compile/shape checks silently.
# On pass: exit 0 with 0 bytes of stdout.
# On fail: emit JSON {"decision":"block","reason":"<last 35 lines>"} on stdout.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel 2>/dev/null || (cd "$SCRIPT_DIR/../.." && pwd))"
cd "$REPO_ROOT" || exit 0

PYTHON="$REPO_ROOT/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="$(command -v python3 || command -v python)"
fi

LOG_FILE="$(mktemp /tmp/rmas_validate_smoke.XXXXXX)"
trap 'rm -f "$LOG_FILE"' EXIT

emit_block() {
  local tail_out reason
  tail_out="$(tail -n 35 "$LOG_FILE" 2>/dev/null || true)"
  if command -v jq >/dev/null 2>&1; then
    jq -cn --arg r "$tail_out" '{"decision":"block","reason":$r}'
  else
    "$PYTHON" -c 'import json,sys; print(json.dumps({"decision":"block","reason":sys.stdin.read()}))' <<< "$tail_out"
  fi
  exit 0
}

run_step() {
  local label="$1"
  shift
  if ! "$@" >>"$LOG_FILE" 2>&1; then
    printf '\n[validate_smoke] FAILED: %s\n' "$label" >>"$LOG_FILE"
    emit_block
  fi
}

# 1. Fast bytecode/syntax check on all inference, training & integration modules.
run_step "compileall" "$PYTHON" -m compileall -q inference train integrations/deepagents_latent

# 2. Optional fast lint/typecheck if installed in this environment.
if command -v ruff >/dev/null 2>&1; then
  run_step "ruff" ruff check inference train
fi
if command -v mypy >/dev/null 2>&1 && { [[ -f mypy.ini ]] || [[ -f pyproject.toml ]]; }; then
  run_step "mypy" mypy --ignore-missing-imports inference train
fi

# 3. Fast (<3s) PyTorch tensor/shape/dtype/gradient smoke test (CPU, no downloads).
run_step "shape_smoke" "$PYTHON" - <<'PY'
import sys
import torch

torch.manual_seed(42)

sys.path.insert(0, "inference")
from modeling import Adapter as InfAdapter, CrossModelAdapter as InfCross
from inference_utils.lcb_utils import sanitize_code_for_execution

x = torch.randn(2, 4, 32, dtype=torch.float32)
inf_in = InfAdapter(32, "ln_res_adapter")
inf_out = InfCross(32, 48, "outer_ln_res_adapter")
h_inf = inf_in(x)
y_inf = inf_out(h_inf)
assert h_inf.shape == (2, 4, 32) and h_inf.dtype == torch.float32
assert y_inf.shape == (2, 4, 48) and y_inf.dtype == torch.float32
assert torch.isfinite(y_inf).all()

cleaned = sanitize_code_for_execution("```python\ndef add(a, b):\n    return a + b\n```")
assert cleaned.startswith("def add(")

sys.path.insert(0, "train")
from model import Adapter as TrAdapter, CrossModelAdapter as TrCross

tr_in = TrAdapter(32, "ln_res_adapter")
tr_out = TrCross(32, 48, "outer_ln_res_adapter")
for p in tr_in.parameters():
    p.requires_grad_(False)
y_tr = tr_out(tr_in(x))
assert y_tr.shape == (2, 4, 48) and torch.isfinite(y_tr).all()
y_tr.sum().backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in tr_out.parameters())
PY

# 4. Deep Agents integration unit tests and golden-fixture verifier.
if [[ -d integrations/deepagents_latent/tests ]]; then
  run_step "deepagents_unit_tests" "$PYTHON" -m unittest discover -s integrations/deepagents_latent/tests -p 'test_*.py'
fi
if [[ -f integrations/deepagents_latent/tasks/golden/verify_fixture.py ]]; then
  run_step "golden_fixture" "$PYTHON" integrations/deepagents_latent/tasks/golden/verify_fixture.py
fi

# 5. Optional unit tests if a tests/ directory exists and pytest is installed.
if [[ -d tests ]] && command -v pytest >/dev/null 2>&1; then
  run_step "pytest" pytest -q tests
fi

exit 0
