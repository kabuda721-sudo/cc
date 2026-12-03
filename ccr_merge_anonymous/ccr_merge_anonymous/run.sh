#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

case "${1:-help}" in
  internvl|qwen)
    family="$1"
    shift
    exec bash "$repo_dir/$family/run.sh" "$@"
    ;;
  avg10)
    shift
    exec "${CCR_PYTHON:-python3}" "$repo_dir/score_avg10.py" "$@"
    ;;
  help|-h|--help)
    cat <<'USAGE'
Usage:
  bash run.sh internvl --help
  bash run.sh qwen --help
  bash run.sh avg10 TASK=SCORE [TASK=SCORE ...]

The family entry points expose the Experiment 1 route settings and native
benchmark runners. The reported route settings were selected on the evaluation
splits. Evaluation uses compatible external native evaluators, checkpoints, and
dataset installations. Grounding coverage follows each family's native evaluator.
For Avg10, supply all ten task scores as percentages.
USAGE
    ;;
  *)
    printf 'Unknown command: %s\n' "$1" >&2
    exit 2
    ;;
esac
