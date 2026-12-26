#!/usr/bin/env bash
set -euo pipefail

# Claude Code PreToolUse hook for Bash: blocks unguarded training/eval runs.
payload="$(cat || true)"
if [[ -z "$payload" ]]; then
  exit 0
fi

cmd=""
if command -v jq >/dev/null 2>&1; then
  cmd="$(printf '%s' "$payload" | jq -r '.tool_input.command // empty' 2>/dev/null || true)"
else
  cmd="$(printf '%s' "$payload" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("tool_input",{}).get("command",""))' 2>/dev/null || true)"
fi

if [[ -z "$cmd" ]]; then
  exit 0
fi

# Allow help queries, syntax checks, and pure file-inspection commands.
if [[ "$cmd" =~ (^|[[:space:]])(--help|-h)([[:space:]]|$) ]] || \
   [[ "$cmd" =~ (compileall|py_compile) ]]; then
  exit 0
fi

is_train_or_eval=0
is_inference_eval=0

if [[ "$cmd" =~ (train_inner\.py|train_outer\.py|train/outer/[a-zA-Z0-9_]+\.py|accelerate[[:space:]]+launch|torchrun|deepspeed) ]]; then
  is_train_or_eval=1
fi

if [[ "$cmd" =~ (inference/run\.py|inference_mas(_[a-zA-Z0-9]+)?\.py) ]]; then
  is_train_or_eval=1
  is_inference_eval=1
fi

if [[ "$is_train_or_eval" -eq 0 ]]; then
  exit 0
fi

# Require an explicit bounded smoke flag: --smoke, --dry-run, or --max-steps / --max_steps.
if [[ "$cmd" =~ (^|[[:space:]])(--smoke|--dry-run)([[:space:]]|$) ]] || \
   [[ "$cmd" =~ (^|[[:space:]])(--max-steps|--max_steps)([[:space:]]+|=)[0-9]+([[:space:]]|$) ]]; then
  exit 0
fi

# For inference/run.py smoke runs (which use --num_samples rather than --max_steps),
# allow strictly bounded tiny sample counts (1..5).
if [[ "$is_inference_eval" -eq 1 ]] && \
   [[ "$cmd" =~ (^|[[:space:]])(--num_samples|--num-samples)([[:space:]]+|=)[1-5]([[:space:]]|$) ]]; then
  exit 0
fi

printf '%s\n' \
  "BLOCKED by pre_experiment_guard.sh: training/eval command is missing a bounded safety flag (--smoke, --dry-run, --max-steps/--max_steps, or --num_samples 1..5 for inference)." \
  "Command: $cmd" >&2
exit 2
