"""CPU-only audit and analysis. Can run on the extracted delivery."""
import argparse
import ast
import csv
import random
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

from check_4090 import fixed_ids, groups, read
from common import ROOT, save
from evaluate import evaluate, normalize
sys.path.insert(0, str(ROOT))
from extensions.confidence.metrics import paired
from extensions.confidence.policy import decide


def table(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8-sig", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit(run, cfg, supports):
    manifest = read(run / "manifest.json")
    ids = fixed_ids(cfg["dataset"])[:cfg["count"]]
    if manifest["config"] != cfg or manifest["expected_ids"] != ids:
        raise ValueError(f"Wrong manifest in {run}")
    metrics = evaluate(run)["full"]
    traces = {qid: [] for qid in ids}
    for path in sorted(run.glob("shard-*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as h:
            for row in csv.DictReader(h):
                rows = traces[row["ID"]]
                turn = len(rows)
                raw = row["Raw Gate Output"] == "True"
                score = {"Score Status": row["Score Status"]}
                if (cfg["threshold"] is None) != (score["Score Status"] == "disabled"):
                    raise ValueError("Scoring mode mismatch")
                if score["Score Status"] == "ok":
                    for k in ("LogProb True", "LogProb False"):
                        score[k] = float(row[k])
                before = rows[-1]["Evidence Context So Far"] if rows else ""
                stop, expected = decide(raw, score, turn, cfg["max_turns"], before,
                                        ast.literal_eval(row["SuffMissingFacts"]), 1, cfg["threshold"])
                if expected["Stop Reason"] == "continue":
                    gaps = ast.literal_eval(row["SuffMissingFacts"])
                    gap = gaps[0] if gaps and isinstance(gaps[0], dict) else {}
                    expected["Gap Fallback"] = not (str(gap.get("description") or "").strip()
                        or (str(gap.get("target") or "").strip() and str(gap.get("slot") or "").strip()))
                for k in ("Stop Reason", "Retrieval Count", "Judge Evidence Before", "Policy Stop",
                          "Gap Fallback", "Threshold", "P Sufficient", "Decision Confidence"):
                    if row[k] != str(expected.get(k) if expected.get(k) is not None else ""):
                        raise ValueError(f"{run.name} {row['ID']} turn {turn} invalid {k}")
                if row["Gate Output"] != str(stop):
                    raise ValueError("Gate and trajectory disagree")
                rows.append(row)
    with (run / "answers.csv").open(encoding="utf-8", newline="") as h:
        for a in csv.DictReader(h):
            traces[a["ID"]][-1].update(em=int(a["EM"]), f1=float(a["F1"]))
    ts = list(traces.values())
    ends = [t[-1] for t in ts]
    all_rows = [r for t in ts for r in t]
    eligible = [r for r in all_rows if r["Stop Reason"] in ("active", "continue")]
    valid = [r for r in all_rows if r["Score Status"] == "ok"]
    if cfg["threshold"] is not None and not any(r["Score Status"] == "ok" for r in eligible):
        raise ValueError("No usable confidence decisions")
    coverage = []
    for r in ends:
        evidence = normalize(r["Judge Evidence Before"])
        facts = supports.get(r["ID"], [])
        if facts:
            coverage.append(mean(f in evidence for f in facts))
    metrics.update(group=run.name, retrievals=mean(len(t)-1 for t in ts),
                   judge_calls=len(all_rows)/len(ts),
                   latency_s=sum(float(r["Batch Seconds"]) for r in all_rows)/len(ts),
                   score_s=sum(float(r["Score Seconds"]) for r in all_rows)/len(ts),
                   early_stop=mean(r["Stop Reason"] == "active" for r in ends),
                   budget=mean(r["Stop Reason"] == "budget" for r in ends),
                   override=mean(r["Gate Output"] != r["Raw Gate Output"] for r in eligible),
                   gap_fallback=mean(r["Gap Fallback"] == "True" for r in eligible),
                   score_fallback=1-len(valid)/len(all_rows) if cfg["threshold"] is not None else None,
                   extreme_fraction=mean(abs(float(r["P Sufficient"])-.5) >= .49 for r in valid) if valid else None,
                   support_text_coverage=mean(coverage) if coverage else None, support_n=len(coverage))
    return ts, metrics


def summarize(root, smoke=False):
    folder = root / ("smoke" if smoke else "predictions")
    paper = read(ROOT / "references/paper_baseline.json")
    repro = read(ROOT / "references/reproduction_baseline.json")
    stats, comparisons, cases, bins = [], [], [], []
    session = read(root / "run_manifest.json")
    for name, cfg in groups(smoke):
        panel, arm = name.rsplit("_", 1)
        run = folder / name
        if read(run / "manifest.json")["project_commit"] != session["commit"]:
            raise ValueError("Mixed commits in delivery")
        supports = read(folder / (cfg["dataset"] + "-support.json"))
        ts, m = audit(run, cfg, supports)
        stats.append(m)
        print(m, flush=True)
        if arm == "E0":
            base = [[{k:t[-1][k] for k in ("ID", "Gold Answer", "em", "f1", "Reasoner Answer")}]
                    * len(t) for t in ts]
        if smoke:
            continue
        compact = [{k:v for k,v in r.items() if k not in
                    ("Reasoner Task Content", "Evidence Context So Far", "Raw Retrieved Docs",
                     "Judge Evidence Before", "em", "f1")} for t in ts for r in t]
        table(root / "confidence" / (name+".csv"), compact)
        delta = paired(base, ts)
        comp = dict(group=name, corrected=delta["gained"], regressed=delta["lost"])
        for k in ("EM", "F1", "retrievals"):
            comp[k] = m[k]
            comp["paper_"+k] = paper[panel].get(k)
            comp["reproduction_"+k] = repro[panel][k]
            comp["delta_"+k] = delta[k]["delta"]
            comp[k+"_low"], comp[k+"_high"] = delta[k]["ci95"]
        comparisons.append(comp)
        hist = Counter()
        for old, t in zip(base, ts):
            for r in t[1:4]:
                if r["Score Status"] == "ok":
                    hist[min(9, int(float(r["Decision Confidence"])*10))] += 1
            for r in t[1:4]:
                if r["Gate Output"] != r["Raw Gate Output"] and cfg["dataset"] != "triviaqa":
                    cases.append(dict(group=name, ID=r["ID"], turn=r["Turn"],
                                      question=r["Reasoner Task Content"].split("\nContext:")[0],
                                      evidence=r["Judge Evidence Before"], raw=r["Raw Gate Output"],
                                      action=r["Stop Reason"], p=r["P Sufficient"],
                                      original=old[-1]["Reasoner Answer"], answer=t[-1]["Reasoner Answer"],
                                      gold=r["Gold Answer"], label="", notes=""))
                    break
        bins.append(dict(group=name, **{f"bin{i}": hist[i] for i in range(10)}))
    table(folder / "metrics.csv" if smoke else root / "metrics.csv", stats)
    if smoke:
        return
    table(root / "comparison.csv", comparisons)
    table(root / "histograms.csv", bins)
    random.Random(42).shuffle(cases)
    if cases:
        table(root / "review.csv", cases[:200])
    save(root / "review_counts.json", dict(available=len(cases), sampled=min(len(cases), 200)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)
