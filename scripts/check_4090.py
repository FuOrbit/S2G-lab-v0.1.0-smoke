"""Read-only preflight for the original lab runtime. No model download."""
import argparse
import csv
import json
import os
import pickle
import re
import runpy
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

from common import CFG, MATRIX, PIN, ROOT, check_source, data_root, digest, git, task_config

CONFIG = ROOT / "configs/confidence_4090.yaml"
DATASETS = ("hotpotqa", "triviaqa", "2wikimultihopqa")
csv.field_size_limit(100_000_000)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fixed_ids(dataset):
    ids = read(ROOT / f"manifests/eval_1000/{dataset}.json")["ids"]
    if len(ids) != 1000 or len(set(ids)) != 1000:
        raise ValueError(dataset + ": invalid frozen slice")
    return ids


def groups(smoke=False):
    settings = read(CONFIG)
    for dataset in DATASETS[:1] if smoke else DATASETS:
        for retriever in ("bm25",) if smoke else ("bm25", "e5"):
            name = f"{dataset}_{retriever}_s2g"
            for arm, threshold in settings["strategies"].items():
                cfg = task_config(name)
                cfg.update({k: v for k, v in settings.items() if k in cfg})
                if smoke:
                    cfg["count"] = settings["smoke"]
                yield f"{dataset}_{retriever}_{arm}", dict(cfg, strategy=arm, threshold=threshold)


def model_hashes(path):
    if not (path / "config.json").is_file():
        raise FileNotFoundError(path / "config.json")
    files = sorted(path.glob("*.safetensors")) or sorted(path.glob("pytorch_model*.bin"))
    if not files:
        raise FileNotFoundError(f"Missing weights in {path}")
    for index in path.glob("*.index.json"):
        for part in set(read(index)["weight_map"].values()):
            if not (path / part).is_file():
                raise FileNotFoundError(path / part)
    return {p.name: digest(p) for p in files + list(path.glob("*.json"))}


def preflight(smoke=False):
    import torch
    from pyserini.search.lucene import LuceneSearcher
    from gpu_runtime import adapt
    from huggingface_hub import snapshot_download

    if git(ROOT, "status", "--porcelain"):
        raise ValueError("Use a clean Git worktree")
    source = check_source()
    root = data_root()
    if torch.cuda.device_count() != 2 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expose exactly two BF16-capable GPUs")
    devices = [torch.cuda.get_device_name(i) for i in range(2)]
    if not all("4090" in d for d in devices):
        raise RuntimeError(devices)
    for i in range(2):
        free, total = torch.cuda.mem_get_info(i)
        print(i, devices[i], "free/total GiB", round(free/2**30, 2), round(total/2**30, 2))
        if free < (9 if i == 0 else 19) * 2**30:
            raise RuntimeError("Insufficient free VRAM for Judge / Answer")
    packages = {line.split("==")[0]: version(line.split("==")[0])
                for line in (ROOT / "requirements-gpu.txt").read_text().splitlines() if "==" in line}
    info = dict(devices=devices, visible=os.getenv("CUDA_VISIBLE_DEVICES"), cuda=torch.version.cuda,
                driver=subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                                "--format=csv,noheader"], text=True).splitlines(),
                python=sys.version, packages=packages, models={}, datasets={})
    for kind in ("bm25", "e5"):
        src = source / f"inference/inference_{kind}.py"
        compile(adapt(src.read_text(encoding="utf-8")), str(src), "exec")
    adapter = source / "LoraCheckpoint/adapter_model.safetensors"
    if digest(adapter) != CFG["adapter_sha256"]:
        raise ValueError("Unexpected LoRA weights")
    base = read(root / "resources.json")
    for key in CFG["models"]:
        hashes = model_hashes(Path(base["model_paths"][key]))
        expected = base.get("model_provenance", {}).get(key, {}).get("sha256", {})
        if any(k in expected and expected[k] != v for k, v in hashes.items()):
            raise ValueError(f"Model hash mismatch: {key}")
        info["models"][key] = hashes
    if not smoke:
        import numpy as np
        revision = MATRIX["e5_revision"]
        e5 = Path(snapshot_download("intfloat/e5-base-v2", revision=revision, local_files_only=True))
        info["models"]["e5"] = model_hashes(e5)
    for dataset in DATASETS[:1] if smoke else DATASETS:
        print("Checking", dataset, flush=True)
        r = base if dataset == "hotpotqa" else read(root / f"{dataset}-resources.json")
        if r["model_paths"] != base["model_paths"] or r["upstream"] != PIN:
            raise ValueError("Inconsistent model paths or upstream revision")
        if Path(r["model_paths"]["SUFF_LORA_PATH"]).resolve() != adapter.parent.resolve():
            raise ValueError("Unexpected LoRA path")
        work = Path(r["work"])
        settings = work / r.get("settings_file", "bm25_search/corpus/retriever_settings.pkl")
        corpus = settings.with_name(settings.name.replace("retriever_settings", "corpus"))
        questions = root / f"{dataset}_dev.csv"
        for path, key in [(settings, "settings"), (corpus, "corpus"), (questions, "csv")]:
            if digest(path) != r[key + "_sha256"]:
                raise ValueError(f"Checksum mismatch: {path}")
        with questions.open(encoding="utf-8", newline="") as h:
            ids = [row["ID"] for row in csv.DictReader(h)]
        if len(ids) != MATRIX["dev_counts"][dataset] or ids[:1000] != fixed_ids(dataset):
            raise ValueError(f"{dataset}: dev count, IDs or order mismatch")
        with settings.open("rb") as h:
            search = LuceneSearcher(str(work / pickle.load(h)["index_dir"]))
        if search.num_docs != r["documents"] or not search.search("United States", k=1):
            raise ValueError(f"{dataset}: Lucene index incomplete")
        if hasattr(search, "close"):
            search.close()
        if not smoke:
            cache = root / "e5-cache" / revision / r["corpus_sha256"]
            # Standalone checks must leave the pinned checkout clean, even without -B.
            get_retrieval_cache_tag = runpy.run_path(str(source / "utils/corpus_selection.py"))[
                "get_retrieval_cache_tag"]
            tag = re.sub(r"[^a-zA-Z0-9_\-]+", "_", str(e5))
            target = cache / f"e5_{tag}_{get_retrieval_cache_tag(dataset)}_kirag_title_context_v1_title__context_"
            emb = target / "doc_embeddings.npy"
            if emb.exists():
                vectors = np.load(emb, mmap_mode="r")
                if (vectors.shape != (r["documents"], 768) or not (target / "doc_ids.pkl").is_file()
                        or read(target / "metadata.json")["max_length"] != 512):
                    raise ValueError(f"Incomplete or incompatible E5 cache: {target}")
            print("E5", target, "vectors", emb.exists(), "index", (target / "index.faiss").exists(),
                  "(missing files built by upstream at first use)")
        info["datasets"][dataset] = {k: r[k] for k in ("corpus_sha256", "csv_sha256",
                                                       "settings_sha256", "documents", "data_revision")}
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.config.resolve() != CONFIG.resolve():
        parser.error("Use the versioned confidence_4090.yaml")
    print(json.dumps(preflight(args.smoke), indent=2))
