"""Check the delivered files and compare the locally recomputed scores."""
import argparse
import json
from pathlib import Path

from common import digest
from evaluate import evaluate


def verify(run):
    checks = json.loads((run / "checksums.json").read_text())
    for name, expected in checks.items():
        if Path(name).name != name or digest(run / name) != expected:
            raise ValueError(f"File verification failed: {name}")
    reference = json.loads((run / "metrics.json").read_text())
    local = evaluate(run, write=False)
    if local != reference:
        raise ValueError(f"Local scores differ: {local} vs {reference}")
    return local


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    print(json.dumps(verify(parser.parse_args().run), indent=2))
