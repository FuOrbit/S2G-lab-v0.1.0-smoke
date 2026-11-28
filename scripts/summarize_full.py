"""Write the 12-condition report from complete, matching local runs."""
import csv
import json

from common import FULL_TASKS, MATRIX, ROOT, digest
from evaluate import evaluate

# ACL paper tables 1 and 2, dataset order follows the header in the paper.
PAPER = {
    "s2g_bm25": [(72.0, 77.9), (43.3, 56.5), (41.7, 48.6)],
    "s2g_e5": [(71.1, 78.0), (42.0, 53.5), (39.0, 45.3)],
    "standard_rag_e5": [(58.8, 68.3), (25.1, 35.3), (10.6, 21.0)],
}
ABLATIONS = {"without_sft": (39.2, 50.8), "without_judge": (27.5, 37.6), "without_extractor": (39.5, 52.5)}


def summarize():
    identifiers, versions, rows, sums = {}, set(), [], []
    for name, (dataset, retriever, method) in FULL_TASKS.items():
        run = ROOT / "runs" / ("full-" + name)
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        ids = manifest["expected_ids"]
        if (manifest["config"]["task"] != name or len(ids) != MATRIX["dev_counts"][dataset]
                or identifiers.setdefault(dataset, ids) != ids):
            raise ValueError(f"Unmatched dataset coverage: {name}")
        versions.add(manifest["project_commit"])
        metrics = evaluate(run, write=False)
        full, first = metrics["full"], metrics["first_1000"]
        ref = ABLATIONS.get(method)
        if ref is None:
            ref = PAPER[method + "_" + retriever][["triviaqa", "hotpotqa", "2wikimultihopqa"].index(dataset)]
        times = [json.loads(p.read_text()) for p in run.glob("time-*.json")]
        if sum(t["count"] for t in times) != len(ids):
            raise ValueError(f"Incomplete timings: {name}")
        elapsed = sum(t["seconds_including_model_load"] for t in times)
        rows.append([name, run.name, len(ids), *ref, full["EM"], full["F1"], full["EM"] - ref[0],
                     full["F1"] - ref[1], first["EM"], first["F1"], elapsed, manifest["project_commit"]])
        archive = ROOT / "dist" / (run.name + ".zip")
        sums.append(digest(archive) + "  " + archive.name)
    if len(versions) != 1:
        raise ValueError("Formal runs came from mixed code versions")
    dist = ROOT / "dist"
    with (dist / "results.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["task", "run", "N", "paper_EM", "paper_F1", "EM", "F1", "delta_EM_pp",
                         "delta_F1_pp", "first1000_EM", "first1000_F1", "shard_wall_seconds", "commit"])
        writer.writerows(rows)
    (dist / "SHA256SUMS").write_bytes(("\n".join(sums) + "\n").encode())
    print("12 runs verified. Results:", dist / "results.csv")


if __name__ == "__main__":
    summarize()
