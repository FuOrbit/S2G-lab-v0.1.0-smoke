"""Package a complete result and its checksums for offline evaluation."""
import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from common import ROOT, digest
from evaluate import evaluate


def pack(run, destination):
    evaluate(run)
    files = [run / name for name in ("manifest.json", "environment.txt", "metrics.json", "answers.csv",
                                     "worker.log", "upstream.log")]
    files.extend(sorted(run.glob("shard-*.csv")))
    files.extend(sorted(run.glob("time-*.json")))
    checks = {path.name: digest(path) for path in files}
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / (run.name + ".zip")
    pending = output.with_suffix(".zip.tmp")
    with ZipFile(pending, "w", compression=ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, run.name + "/" + path.name)
        archive.writestr(run.name + "/checksums.json", json.dumps(checks, indent=2))
    pending.replace(output)
    print(output, digest(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    pack(args.run.resolve(), args.out)
