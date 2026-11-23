#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .env
: "${S2G_DATA:?set S2G_DATA in .env}"
command -v git >/dev/null
java -version
nvidia-smi
mkdir -p "$S2G_DATA"
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"
python -m pip install -r requirements-gpu.txt
python -m pip check
python -c 'import torch; print(torch.ones(1, device="cuda"), torch.cuda.get_device_name())'
python -c 'from pyserini.search.lucene import LuceneSearcher; import pysbd, peft, beir, faiss'
commit=$(cat upstream.lock)
src="$S2G_DATA/upstream"
if [ ! -d "$src/.git" ]; then
  mkdir -p "$src"
  git -C "$src" init
  git -C "$src" remote add origin https://github.com/nianaaa/S2G-RAG.git
fi
if ! git -C "$src" cat-file -e "$commit^{commit}" 2>/dev/null; then
  git -C "$src" fetch --depth 1 origin "$commit"
fi
git -C "$src" checkout --detach "$commit"
echo "环境就绪。后续命令请使用 .venv/bin/python。"
