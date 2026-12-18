#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export S2G_RUN_ID="${S2G_RUN_ID:-confidence-4090}"
export E5_EMB_BATCH_SIZE=16 E5_MAX_LENGTH=512
unset E5_TITLE_PREFIX E5_PASSAGE_PREFIX E5_CACHE_FORMAT_TAG
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
case "${1:-}" in
  smoke|full|resume)
    [[ "$S2G_RUN_ID" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}$ ]] || exit 2
    mkdir -p "runs/$S2G_RUN_ID/logs"
    python -u scripts/confidence_suite.py "$@" 2>&1 | tee -a "runs/$S2G_RUN_ID/logs/$1.log"
    ;;
  *) python -u scripts/confidence_suite.py "$@" ;;
esac
