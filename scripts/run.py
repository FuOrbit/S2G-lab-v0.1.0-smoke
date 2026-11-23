"""Run or resume the GPU smoke test from the repository on persistent storage."""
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

from common import CFG, PIN, ROOT, check_source, data_root, digest, git, save, task_parser
from evaluate import evaluate, final_rows


def run_task(run):
    source = check_source()
    if git(ROOT, "status", "--porcelain"):
        raise SystemExit("Commit project changes before running a tagged experiment")
    resource = json.loads((data_root() / "resources.json").read_text())
    work = Path(resource["work"])
    questions = data_root() / "hotpotqa_dev.csv"
    settings = work / "bm25_search/corpus/retriever_settings.pkl"
    if (resource["upstream"] != PIN or digest(questions) != resource["csv_sha256"]
            or digest(source / "LoraCheckpoint/adapter_model.safetensors") != resource["adapter_sha256"]
            or digest(settings) != resource["settings_sha256"]):
        raise ValueError("Prepared resources differ from the recorded hashes")
    with questions.open(encoding="utf-8", newline="") as handle:
        ids = [row["ID"] for row in islice(csv.DictReader(handle), CFG["start"], CFG["start"] + CFG["count"])]
    if len(ids) != CFG["count"] or len(set(ids)) != len(ids):
        raise ValueError("The requested slice is incomplete or contains duplicate IDs")

    manifest = {"run_id": run.name, "project_commit": git(ROOT, "rev-parse", "HEAD"),
                "upstream": PIN, "config": CFG, "expected_ids": ids,
                "resources": {k: v for k, v in resource.items() if k not in ("work", "model_paths", "prepare_seconds")}}
    path = run / "manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Run ID already belongs to different code, data or parameters")
    save(path, manifest)
    env = {**os.environ, **resource["model_paths"], "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"}
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                   "--format=csv"], text=True)
    if not (run / "environment.txt").exists():
        packages = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
        (run / "environment.txt").write_text(platform.platform() + "\n" + sys.version + "\n" + gpu + packages,
                                             encoding="utf-8")
    print(gpu, resource["model_paths"], CFG, flush=True)
    for offset in range(0, len(ids), CFG["shard_size"]):
        subset = ids[offset:offset + CFG["shard_size"]]
        shard = run / f"shard-{offset:05}.csv"
        if shard.exists():
            final_rows([shard], subset, CFG["max_turns"])
            continue
        start = CFG["start"] + offset
        env["S2G_SEED"] = str(CFG["seed"] + offset)
        with tempfile.TemporaryDirectory(dir=run) as directory:
            pending = Path(directory) / "trace.csv"
            cmd = [sys.executable, str(ROOT / "scripts/bm25_worker.py"), "--experiment_name", run.name,
                   "--dataset_name", CFG["dataset"], "--input_path", str(questions), "--output_path", str(pending),
                   "--log_path", str(run / "upstream.log"), "--start_index", str(start),
                   "--end_index", str(start + len(subset)), "--batch_size", str(CFG["batch_size"]),
                   "--max_turns", str(CFG["max_turns"]), "--top_docs", str(CFG["top_docs"]), "--remove_repeat_docs"]
            print(f"Running rows [{start}, {start + len(subset)}); see worker.log", flush=True)
            before = time.monotonic()
            with (run / "worker.log").open("a", encoding="utf-8") as log:
                log.write(f"\nshard={offset} seed={env['S2G_SEED']} command={cmd!r}\n")
                log.flush()
                subprocess.run(cmd, check=True, cwd=work, stdout=log, stderr=subprocess.STDOUT, env=env)
            final_rows([pending], subset, CFG["max_turns"])
            save(run / f"time-{offset:05}.json", {"start": start, "count": len(subset),
                 "seconds_including_model_load": round(time.monotonic() - before, 2),
                 "prepare_seconds_last_call": resource["prepare_seconds"]})
            pending.replace(shard)
    print(evaluate(run))


if __name__ == "__main__":
    parser = task_parser(__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}", args.run_id):
        parser.error("Use a short alphanumeric run ID with optional dots, dashes and underscores")
    directory = ROOT / "runs" / args.run_id
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run_task(directory)
