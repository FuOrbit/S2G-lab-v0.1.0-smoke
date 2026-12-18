"""Turn-level diagnostics and question-level paired comparisons."""
from statistics import mean
import numpy as np


def usable(traces):
    for rows in traces:
        for row in rows[1:4]:
            if row["Score Status"] == "ok":
                yield row


def fit_temperature(rows):
    rows = list(rows)
    x = np.array([float(r["LogProb True"]) - float(r["LogProb False"]) for r in rows])
    y = np.array([r["proxy"] for r in rows])
    if len(set(y)) != 2 or not np.isfinite(x).all():
        raise ValueError("need finite scores and both label classes")
    # Convex binary NLL in inverse temperature, restricted to [0.05,20].
    lo, hi = .05, 20.
    for _ in range(60):
        beta = (lo + hi) / 2
        gradient = np.mean(x * (1/(1+np.exp(np.clip(-beta*x, -700, 700))) - y))
        if gradient > 0:
            hi = beta
        else:
            lo = beta
    return 1/beta


def calibration(p, y, weights=None):
    p, y = np.asarray(p, float), np.asarray(y, int)
    if not len(p):
        return {"n": 0}
    w = np.ones(len(p)) if weights is None else np.asarray(weights, float)
    if not (np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))):
        raise ValueError("bad probability")
    bins, ece = [], 0.
    for i in range(10):
        mask = np.minimum((10*p).astype(int), 9) == i
        if mask.any():
            confidence = np.average(p[mask], weights=w[mask])
            fraction = np.average(y[mask], weights=w[mask])
            bins.append([float(confidence), float(fraction), int(mask.sum())])
            ece += abs(confidence-fraction)*w[mask].sum()/w.sum()
    unique, indices = np.unique(p, return_inverse=True)
    positive = np.bincount(indices, weights=w*y, minlength=len(unique))
    negative = np.bincount(indices, weights=w*(1-y), minlength=len(unique))
    pairs = positive.sum()*negative.sum()
    auc = float(positive @ (negative.cumsum()-negative/2)/pairs) if pairs else None
    loss = -np.log(np.clip(np.where(y, p, 1-p), 1e-12, 1))
    return dict(n=len(y), ECE=float(ece), bins=bins, AUROC=auc,
                Brier=float(np.average((p-y)**2, weights=w)), NLL=float(np.average(loss, weights=w)))


def diagnostics(traces):
    eligible = [r for t in traces for r in t[1:4]]
    valid = list(usable(traces))
    all_rows = [r for t in traces for r in t]
    durations = [float(r["Batch Seconds"]) for r in all_rows if r.get("Batch Seconds")]
    def rate(rows, key, value):
        return mean(r[key] == value for r in rows) if rows else None
    yes = [r for r in eligible if r["proxy"]]
    no = [r for r in eligible if not r["proxy"]]
    stopped = [r for r in eligible if r["Stop Reason"] == "active"]
    result = dict(score_failures=sum(r["Score Status"] != "ok" for r in all_rows),
                  seconds_per_question=sum(durations)/len(traces) if durations else None,
                  p95_batch_seconds=float(np.quantile(durations, .95)) if durations else None,
                  fallback_count=sum(r["Gap Fallback"] == "True" for r in all_rows),
                  score_seconds=sum(float(r["Score Seconds"]) for r in all_rows),
                  judge_calls_per_question=len(all_rows)/len(traces),
                  judge_tokens=sum(int(r["Judge Input Tokens"])+int(r["Judge Output Tokens"]) for r in all_rows),
                  proxy_false_stop=rate(no, "Stop Reason", "active"),
                  proxy_missed_stop=rate(yes, "Stop Reason", "continue"),
                  proxy_precision=rate(stopped, "proxy", 1), proxy_recall=rate(yes, "Stop Reason", "active"))
    for key in ("P Sufficient", "P Calibrated"):
        result[key] = calibration([r[key] for r in valid], [r["proxy"] for r in valid])
    return result


def paired(base, arm):
    if [(t[-1]["ID"], t[-1]["Gold Answer"]) for t in base] != [
            (t[-1]["ID"], t[-1]["Gold Answer"]) for t in arm]:
        raise ValueError("unpaired inputs")
    def values(ts):
        return np.array([[t[-1]["em"]*100, t[-1]["f1"]*100, len(t)-1] for t in ts])
    delta = values(arm)-values(base)
    rng = np.random.default_rng(42)
    means = np.concatenate([delta[rng.integers(len(delta), size=(100, len(delta)))].mean(axis=1)
                            for _ in range(100)])
    results = dict(gained=int(sum(delta[:, 0] > 0)), lost=int(sum(delta[:, 0] < 0)))
    for i, key in enumerate(("EM", "F1", "retrievals")):
        results[key] = dict(delta=float(delta[:, i].mean()),
                            ci95=np.quantile(means[:, i], [.025, .975]).tolist())
    results["cost_target"] = bool(values(arm)[:, 2].mean() <= .9*values(base)[:, 2].mean()
                                  and results["F1"]["ci95"][0] >= -.5)
    return results
