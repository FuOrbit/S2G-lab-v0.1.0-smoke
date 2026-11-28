import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs/smoke.json").read_text(encoding="utf-8"))
PIN = (ROOT / "upstream.lock").read_text().strip()
MATRIX = json.loads((ROOT / "configs/experiments.json").read_text(encoding="utf-8"))
FULL_TASKS = {"_".join(row): row for row in MATRIX["tasks"]}


def task_config(name):
    if name == CFG["task"]:
        return CFG
    dataset, retriever, method = FULL_TASKS[name]
    return {**CFG, "task": name, "dataset": dataset, "retriever": retriever, "method": method,
            "data_revision": {"hotpotqa": CFG["data_revision"], "triviaqa": MATRIX["trivia_revision"],
                              "2wikimultihopqa": "data_ids_april7.zip"}[dataset],
            "count": MATRIX["dev_counts"][dataset], "batch_size": 4, "shard_size": 512,
            "max_turns": 1 if method == "standard_rag" else CFG["max_turns"]}


def data_root():
    value = os.getenv("S2G_DATA")
    if not value or not Path(value).is_absolute():
        raise SystemExit("Source .env with an absolute S2G_DATA first")
    return Path(value)


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def check_source():
    source = data_root() / "upstream"
    if git(source, "rev-parse", "HEAD") != PIN or git(source, "status", "--porcelain"):
        raise SystemExit("Upstream checkout differs from upstream.lock or has local changes")
    return source


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def task_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--task", choices=[CFG["task"]], required=True)
    return parser
