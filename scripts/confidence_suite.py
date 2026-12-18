"""Run, resume and package the dual-4090 experiment."""
import argparse
import json
import csv
import os
import re
import tarfile
from datetime import date
from pathlib import Path

from check_4090 import CONFIG, DATASETS, fixed_ids, groups, preflight, read
from common import PIN, ROOT, data_root, digest, git, save
from evaluate import normalize
from summarize_confidence import summarize


def freeze(path, obj):
    if path.exists() and read(path) != obj:
        raise ValueError(f"Run identity changed: {path}. Choose a fresh S2G_RUN_ID.")
    save(path, obj)


def execute(root, smoke):
    from run import run_task
    folder = root / ("smoke" if smoke else "predictions")
    folder.mkdir(exist_ok=True)
    env = preflight(smoke)
    meta = dict(commit=git(ROOT, "rev-parse", "HEAD"), upstream=PIN, config=read(CONFIG),
                ids={d: fixed_ids(d) for d in DATASETS})
    freeze(root / "run_manifest.json", meta)
    if not smoke:
        summarize(root, True)
        old = read(root / "smoke/environment.json")
        for k in ("devices", "packages", "cuda", "python"):
            if env[k] != old[k]:
                raise ValueError("Smoke/full mismatch: " + k)
        if any(env["models"][k] != v for k, v in old["models"].items()):
            raise ValueError("Model changed since smoke")
    freeze((folder if smoke else root) / "environment.json", env)
    for d in DATASETS[:1] if smoke else DATASETS:
        supports = {}
        if d != "triviaqa":
            with (data_root() / f"{d}_dev.csv").open(encoding="utf-8", newline="") as h:
                for row in csv.DictReader(h):
                    facts = json.loads(row["SupportingTexts"])
                    supports[row["ID"]] = [normalize(f) for f in facts if f and normalize(f)]
                    if len(supports) == (32 if smoke else 1000):
                        break
        freeze(folder / (d+"-support.json"), supports)
    for name, cfg in groups(smoke):
        run = folder / name
        run.mkdir(exist_ok=True)
        run_task(run, cfg)
    summarize(root, smoke)


def pack(root):
    target = ROOT / "dist" / f"S2G-Confidence-4090-正式实验结果-{date.today():%Y%m%d}.tar.gz"
    target.parent.mkdir(exist_ok=True)
    if target.exists():
        raise FileExistsError(f"Move the previous delivery before packing: {target}")
    files = sorted(p for p in root.rglob("*") if p.is_file() and not p.is_symlink()
                   and p.suffix in (".csv", ".json", ".log") and p.name != "trace.csv")
    sums = root / "SHA256SUMS"
    sums.write_text("".join(f"{digest(p)}  {p.relative_to(root).as_posix()}\n" for p in files),
                    encoding="utf-8", newline="\n")
    tmp = target.with_suffix(".partial")
    with tarfile.open(tmp, "w:gz") as archive:
        for p in files + [sums]:
            archive.add(p, arcname=p.relative_to(root).as_posix(), recursive=False)
    tmp.replace(target)
    print(target, digest(target))


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices="smoke full resume status summarize pack".split())
    action = parser.parse_args().action
    run_id = os.environ.get("S2G_RUN_ID", "confidence-4090")
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}", run_id):
        parser.error("Invalid S2G_RUN_ID")
    root = ROOT / "runs" / run_id
    if action == "status":
        for smoke in (True, False):
            for name, cfg in groups(smoke):
                folder = root / ("smoke" if smoke else "predictions") / name
                n = sum(min(cfg["shard_size"], cfg["count"]-i)
                        for i in range(0, cfg["count"], cfg["shard_size"])
                        if (folder / f"shard-{i:05}.csv").is_file())
                print(folder.parent.name, name, n, "/", cfg["count"])
        return
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if action in ("smoke", "full", "resume"):
            execute(root, action == "smoke" or
                    (action == "resume" and not (root / "predictions").exists()))
        else:
            if read(root / "run_manifest.json")["commit"] != git(ROOT, "rev-parse", "HEAD"):
                raise ValueError("Return to the original commit for packaging")
            summarize(root, True)
            summarize(root)
            if action == "pack":
                pack(root)


if __name__ == "__main__":
    main()
