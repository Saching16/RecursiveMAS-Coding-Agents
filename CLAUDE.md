@AGENTS.md

## Claude Code Workflow Rules
- **Context hygiene**: Run `/clear` between independent hypotheses, ablations, or debugging sessions so stale diffs and traces do not bloat context.
- **Sub-agent delegation**:
  - Use `exp-planner` (`.claude/agents/exp-planner.md`) for read-only codebase exploration and drafting `EXPERIMENT_SPEC.md` before editing PyTorch modules.
  - Use `log-triager` (`.claude/agents/log-triager.md`) to parse training/eval logs and tracebacks instead of reading raw log files in the main thread.
- **Hooks**: `.claude/settings.json` enforces `pre_experiment_guard.sh` (blocks unguarded train/eval `Bash` calls) and `validate_smoke.sh` (silent on pass, last 35 lines JSON block on failure). Fix failures rather than bypassing hooks.
