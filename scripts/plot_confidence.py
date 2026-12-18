"""Generate five local figures and a descriptive report after CPU audit."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


def plot(root):
    stats = rows(root / "metrics.csv")
    panels = list(dict.fromkeys(r["group"].rsplit("_", 1)[0] for r in stats))
    if len(stats) != 24 or len(panels) != 6:
        raise ValueError("Full 24-group metrics required")
    folder = root / "figures"
    folder.mkdir(exist_ok=True)
    arms = ["E0", "E1", "E2", "E3"]
    colors = ["#40516e", "#019c91", "#e09321", "#aa4480"]
    hist = {r["group"]:r for r in rows(root / "histograms.csv")}
    for kind in ("quality", "retrievals", "tradeoff", "confidence"):
        fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
        for panel, ax in zip(panels, axes.flat):
            subset = [r for r in stats if r["group"].startswith(panel+"_")]
            costs = [float(r["retrievals"]) for r in subset]
            ax.set_title(panel)
            ax.grid(alpha=.22)
            if kind == "quality":
                for k in ("EM", "F1"):
                    ax.plot(arms, [float(r[k]) for r in subset], "o-", label=k)
                ax.set_ylabel("Score (%)")
                ax.legend()
            elif kind == "retrievals":
                ax.bar(arms, costs, color=colors)
                ax.set_ylabel("Retrievals / question")
            elif kind == "tradeoff":
                for a, x, r, c in zip(arms, costs, subset, colors):
                    ax.scatter(x, float(r["F1"]), color=c, label=a)
                ax.set(xlabel="Retrievals / question", ylabel="F1 (%)")
                ax.legend()
            else:
                for a in arms[1:]:
                    row = hist[panel+"_"+a]
                    counts = [int(row[f"bin{i}"]) for i in range(10)]
                    ax.stairs([n/max(1,sum(counts)) for n in counts],
                              [i/10 for i in range(11)], label=a)
                ax.set(xlabel="Confidence in raw judgment", ylabel="Fraction of valid decisions")
                ax.legend()
        fig.savefig(folder / (kind+".png"), dpi=170)
        plt.close(fig)
    sample = root / "review_labeled.csv"
    labels = Counter(r["label"] for r in rows(sample) if r["label"]) if sample.exists() else {}
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    if labels:
        ax.bar(list(labels), list(labels.values()), color=colors)
        ax.set_title("Manual review of disputed decisions (sample only)")
    else:
        counts = Counter(r["action"] for r in rows(root/"review.csv")) if (root/"review.csv").exists() else {}
        ax.bar(["Earlier stop", "Additional retrieval"], [counts.get("active",0), counts.get("continue",0)])
        ax.set_title("Disputed actions in review sample (not error labels)")
    ax.set_ylabel("Sample count")
    fig.savefig(folder / "cases.png", dpi=170)
    plt.close(fig)
    lines = ["# 双 RTX 4090 实验结果", "",
             "每组 1000 个固定开发集问题。Δ 为相对同机 E0 的配对均值差，括号内为逐项 95% bootstrap 区间。",
             "EM 和 F1 的差值采用百分点。检索次数变化未包含额外打分时间。", "",
             "|组别|ΔEM|ΔF1|Δ检索次数|改对|改错|", "|---|---|---|---|---|---|"]
    for r in rows(root / "comparison.csv"):
        def delta(k):
            return f"{float(r['delta_'+k]):+.3f} ({float(r[k+'_low']):+.3f}, {float(r[k+'_high']):+.3f})"
        lines.append(f"|{r['group']}|{delta('EM')}|{delta('F1')}|{delta('retrievals')}|{r['corrected']}|{r['regressed']}|")
    lines.extend(["", "分歧样本的人工标注数量为 " + str(sum(labels.values())) +
                  "。证据原句匹配率仅为辅助指标，不能直接推断 Judge 准确率。"])
    (folder/"实验结果.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    plot(parser.parse_args().root)
