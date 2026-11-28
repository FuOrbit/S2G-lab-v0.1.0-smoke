#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .env
py=.venv/bin/python
mkdir -p dist
for dataset in hotpotqa triviaqa 2wikimultihopqa; do
  if [[ "$dataset" != hotpotqa ]]; then
    "$py" scripts/prepare_full.py --dataset "$dataset"
  fi
  tasks=$("$py" -c 'import sys; sys.path.insert(0,"scripts"); from common import FULL_TASKS; print("\n".join(k for k,v in FULL_TASKS.items() if v[0]==sys.argv[1]))' "$dataset")
  for task in $tasks; do
    run="full-$task"
    "$py" scripts/run.py --task "$task" --run-id "$run"
    "$py" scripts/pack.py --run "runs/$run"
  done
done
"$py" scripts/summarize_full.py
