"""Validate terminal trajectories and recompute EM and token F1 on CPU."""
import argparse
import ast
import csv
import json
import re
import string
from collections import Counter
from pathlib import Path

if __package__:
    from .common import save
else:
    from common import save

csv.field_size_limit(100_000_000)


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def scores(answer, gold):
    pred = normalize(answer)
    tokens = pred.split()
    em, f1 = 0, 0.0
    for ref in gold:
        ref = normalize(str(ref))
        ref_tokens = ref.split()
        overlap = sum((Counter(tokens) & Counter(ref_tokens)).values())
        denominator = len(tokens) + len(ref_tokens)
        em = max(em, int(pred == ref and bool(answer)))
        f1 = max(f1, 2 * overlap / denominator if denominator else 1.0)
    return em, f1


def final_rows(paths, expected, max_turns):
    if not expected or len(expected) != len(set(expected)):
        raise ValueError("Expected ID list is empty or contains duplicates")
    ids = set(expected)
    turns, finals = {}, {}
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                qid, turn = row["ID"], int(row["Turn"])
                if qid not in ids or qid in finals or turn != turns.get(qid, 0) + 1:
                    raise ValueError(f"Unexpected ID, duplicate or unordered turn: {qid} / {turn}")
                turns[qid] = turn
                gate = row["Gate Output"].lower()
                if gate not in ("true", "false") or turn > max_turns + 1:
                    raise ValueError(f"Invalid gate or turn: {qid}")
                if gate == "true" or turn == max_turns + 1:
                    gold = ast.literal_eval(row["Gold Answer"])
                    if not isinstance(gold, list) or not gold:
                        raise ValueError(f"Invalid reference answers: {qid}")
                    em, f1 = scores(row["Reasoner Answer"], gold)
                    if row["Correct Answer"].lower() != str(bool(em)).lower():
                        raise ValueError(f"EM disagrees with upstream flag: {qid}")
                    answer = {k: row[k] for k in ("Turn", "Reasoner Answer", "Gold Answer")}
                    finals[qid] = (answer, em, f1)
    if ids != finals.keys():
        raise ValueError(f"Missing terminal rows: {sorted(ids - finals.keys())[:10]}")
    return finals


def evaluate(run, *, write=True):
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    expected = manifest["expected_ids"]
    finals = final_rows(sorted(run.glob("shard-*.csv")), expected, manifest["config"]["max_turns"])
    metrics = {}
    for name, ids in [("full", expected), ("first_1000", expected[:1000])]:
        metrics[name] = {"count": len(ids), "EM": 100 * sum(finals[i][1] for i in ids) / len(ids),
                         "F1": 100 * sum(finals[i][2] for i in ids) / len(ids)}
    if not write:
        return metrics
    with (run / "answers.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ID", "Turn", "Reasoner Answer", "Gold Answer", "EM", "F1"])
        for i in expected:
            row, em, f1 = finals[i]
            writer.writerow([i, row["Turn"], row["Reasoner Answer"], row["Gold Answer"], em, f1])
    save(run / "metrics.json", metrics)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    print(json.dumps(evaluate(parser.parse_args().run), indent=2))
