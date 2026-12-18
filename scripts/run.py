"""Run or resume a smoke or full development-set experiment on the GPU host."""
import argparse
import csv
import fcntl
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from itertools import islice
from pathlib import Path

from common import CFG, FULL_TASKS, MATRIX, PIN, ROOT, check_source, data_root, digest, git, save, task_config
from evaluate import evaluate, final_rows


def run_task(run, cfg):
    source = check_source()
    if git(ROOT, "status", "--porcelain"):
        raise SystemExit("Commit project changes before running a tagged experiment")
    dataset = cfg["dataset"]
    resource_file = "resources.json" if dataset == "hotpotqa" else f"{dataset}-resources.json"
    resource = json.loads((data_root() / resource_file).read_text())
    work = Path(resource["work"])
    questions = data_root() / f"{dataset}_dev.csv"
    settings = work / resource.get("settings_file", "bm25_search/corpus/retriever_settings.pkl")
    if (resource["upstream"] != PIN or digest(questions) != resource["csv_sha256"]
            or digest(source / "LoraCheckpoint/adapter_model.safetensors") != resource["adapter_sha256"]
            or digest(settings) != resource["settings_sha256"]):
        raise ValueError("Prepared resources differ from the recorded hashes")
    with questions.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        ids = [row["ID"] for row in islice(reader, cfg["start"], cfg["start"] + cfg["count"])]
        if "strategy" not in cfg and cfg["task"] in FULL_TASKS and next(reader, None) is not None:
            raise ValueError("Development split exceeds configured size")
    if len(ids) != cfg["count"] or len(set(ids)) != len(ids):
        raise ValueError("The requested slice is incomplete or contains duplicate IDs")

    if "strategy" in cfg:
        from check_4090 import fixed_ids
        if ids != fixed_ids(dataset)[:cfg["count"]]:
            raise ValueError("IDs or order differ from frozen dev slice")
    manifest = {"run_id": run.name, "project_commit": git(ROOT, "rev-parse", "HEAD"),
                "upstream": PIN, "config": cfg, "expected_ids": ids,
                "resources": {k: v for k, v in resource.items() if k not in ("work", "model_paths", "prepare_seconds")}}
    env = {**os.environ, **resource["model_paths"], "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1",
           "S2G_TASK": cfg["task"]}
    env.pop("S2G_4090_THRESHOLD", None)
    if "strategy" in cfg:
        env["S2G_4090_THRESHOLD"] = json.dumps(cfg["threshold"])
    if cfg["retriever"] == "e5":
        from huggingface_hub import snapshot_download
        revision = MATRIX["e5_revision"]
        env["E5_MODEL_NAME"] = snapshot_download("intfloat/e5-base-v2", revision=revision, local_files_only="strategy" in cfg,
                                                  allow_patterns=["*.json", "*.txt", "model.safetensors", "pytorch_model.bin"])
        env["E5_CACHE_DIR"] = str(data_root() / "e5-cache" / revision / resource["corpus_sha256"])
        manifest["e5_revision"] = revision
    path = run / "manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Run ID already belongs to different code, data or parameters")
    save(path, manifest)
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                   "--format=csv"], text=True)
    if "strategy" not in cfg and not (run / "environment.txt").exists():
        packages = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
        (run / "environment.txt").write_text(platform.platform() + "\n" + sys.version + "\n" + gpu + packages,
                                             encoding="utf-8")
    print(gpu, resource["model_paths"], cfg, flush=True)
    for offset in range(0, len(ids), cfg["shard_size"]):
        subset = ids[offset:offset + cfg["shard_size"]]
        shard = run / f"shard-{offset:05}.csv"
        if shard.exists():
            final_rows([shard], subset, cfg["max_turns"])
            continue
        start = cfg["start"] + offset
        env["S2G_SEED"] = str(cfg["seed"] + offset)
        with tempfile.TemporaryDirectory(dir=run) as directory:
            pending = Path(directory) / "trace.csv"
            cmd = [sys.executable, str(ROOT / "scripts/bm25_worker.py"), "--experiment_name", run.name,
                   "--dataset_name", cfg["dataset"], "--input_path", str(questions), "--output_path", str(pending),
                   "--log_path", str(run / "upstream.log"), "--start_index", str(start),
                   "--end_index", str(start + len(subset)), "--batch_size", str(cfg["batch_size"]),
                   "--max_turns", str(cfg["max_turns"]), "--top_docs", str(cfg["top_docs"]), "--remove_repeat_docs"]
            print(f"Running rows [{start}, {start + len(subset)}); see worker.log", flush=True)
            before = time.monotonic()
            with (run / "worker.log").open("a", encoding="utf-8") as log:
                log.write(f"\nshard={offset} seed={env['S2G_SEED']} command={cmd!r}\n")
                log.flush()
                subprocess.run(cmd, check=True, cwd=work, stdout=log, stderr=subprocess.STDOUT, env=env)
            final_rows([pending], subset, cfg["max_turns"])
            save(run / f"time-{offset:05}.json", {"start": start, "count": len(subset),
                 "seconds_including_model_load": round(time.monotonic() - before, 2),
                 "prepare_seconds_last_call": resource["prepare_seconds"]})
            pending.replace(shard)
    print(evaluate(run))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=[CFG["task"], *FULL_TASKS])
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}", args.run_id):
        parser.error("Use a short alphanumeric run ID with optional dots, dashes and underscores")
    directory = ROOT / "runs" / args.run_id
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run_task(directory, task_config(args.task))
