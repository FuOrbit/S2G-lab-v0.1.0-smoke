"""Prepare only the HotpotQA dev questions and fullwiki corpus needed for smoke."""
import fcntl
import json
import os
import pickle
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from common import CFG, PIN, check_source, data_root, digest, save, task_parser


def build_index(jsonl_dir, index_dir, threads=8):
    subprocess.run([sys.executable, "-m", "pyserini.index.lucene",
                    "--collection", "JsonCollection", "--generator", "DefaultLuceneDocumentGenerator",
                    "--input", str(jsonl_dir), "--index", str(index_dir), "--threads", str(threads),
                    "--storePositions", "--storeDocvectors", "--storeRaw"], check=True)


def prepare(portable=None):
    sys.dont_write_bytecode = True
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from pyserini.search.lucene import LuceneSearcher

    source = check_source()
    root = data_root()
    start = time.monotonic()
    print(f"Disk free: {shutil.disk_usage(root).free / 2**30:.1f} GiB", flush=True)
    weights = source / "LoraCheckpoint/adapter_model.safetensors"
    adapter_hash = digest(weights)
    if adapter_hash != CFG["adapter_sha256"]:
        raise ValueError("Incomplete upstream adapter; check Git checkout / LFS")
    model_paths = {}
    for key, (repo, revision) in CFG["models"].items():
        model_paths[key] = snapshot_download(repo, revision=revision,
                                            allow_patterns=["*.json", "*.safetensors", "tokenizer.*"])
    model_paths["SUFF_LORA_PATH"] = str(weights.parent)

    question_csv = root / "hotpotqa_dev.csv"
    revision = CFG["data_revision"]
    if portable:
        portable = portable.resolve()
        local_dev = portable / "validation-00000-of-00001.parquet"
        if digest(local_dev) != "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6":
            raise ValueError("Development set checksum mismatch")
        dataset = load_dataset("parquet", data_files=str(local_dev), split="train")
    else:
        dataset = load_dataset("hotpotqa/hotpot_qa", "distractor", revision=revision, split="validation")
    writer = runpy.run_path(str(source / "data/prepare_hotpotqa.py"))["save_split_to_csv"]
    temp = question_csv.with_suffix(".tmp")
    writer(dataset, temp)
    temp.replace(question_csv)

    # Only publish a completed resource directory. Each failed attempt is isolated.
    ready = root / "resources.json"
    if portable:
        work = portable
        info = json.loads((work / "bm25.json").read_text())
        if info["upstream"] != PIN:
            raise ValueError("Portable corpus belongs to a different upstream revision")
        for name, checksum in info["index_files"].items():
            if Path(name).name != name or digest(work / "bm25_search/index" / name) != checksum:
                raise ValueError(f"Index file verification failed: {name}")
    elif ready.exists():
        info = json.loads(ready.read_text())
        if info["upstream"] != PIN:
            raise ValueError("Use a fresh S2G_DATA for a different upstream revision")
        work = Path(info["work"])
    else:
        work = Path(tempfile.mkdtemp(prefix="hotpotqa-", dir=root))
        sys.path.insert(0, str(source / "bm25_search"))
        import fullwiki_resources as resources
        resources.build_index = build_index
        resources.prepare_fullwiki_resources(work_dir=work / "bm25_search", resource_tag="hotpotqa_ircot_fullwiki",
                                             corpus_filename="corpus.pkl",
                                             settings_filename="retriever_settings.pkl")
    corpus = work / "bm25_search/corpus/corpus.pkl"
    settings = work / "bm25_search/corpus/retriever_settings.pkl"
    with settings.open("rb") as handle:
        index = pickle.load(handle)["index_dir"]
    searcher = LuceneSearcher(str(work / index))
    if not searcher.search("Albert Einstein", k=1):
        raise ValueError("BM25 index returned no matches for the control query")
    corpus_hash = digest(corpus)
    if (portable or ready.exists()) and corpus_hash != info["corpus_sha256"]:
        raise ValueError("Cached corpus differs from the recorded checksum")
    if not corpus.stat().st_size:
        raise ValueError("Empty corpus")
    save(ready, {"work": str(work), "upstream": PIN, "corpus_sha256": corpus_hash,
                 "documents": searcher.num_docs, "settings_sha256": digest(settings),
                 "data_revision": revision, "dev_rows": len(dataset), "csv_sha256": digest(question_csv),
                 "adapter_sha256": adapter_hash, "model_paths": model_paths,
                 "prepare_seconds": round(time.monotonic() - start, 2)})
    print("Resources ready:", ready)


if __name__ == "__main__":
    parser = task_parser(__doc__)
    parser.add_argument("--portable", type=Path, help="Use the prepared Windows corpus/index/dev directory")
    args = parser.parse_args()
    os.environ.setdefault("HF_HOME", str(data_root() / "huggingface"))
    with (data_root() / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare(args.portable)
