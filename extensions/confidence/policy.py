"""Confidence of a JSON boolean conditional on the generated field prefix."""
import json
import math
import os
import re
import time

FIELDS = ["Raw Gate Output", "LogProb True", "LogProb False", "P Sufficient",
          "P Calibrated", "Threshold", "Policy Stop", "Stop Reason", "Gap Fallback",
          "Retrieval Count", "Judge Evidence Before", "Score Status", "Score Seconds",
          "Judge Input Tokens", "Judge Output Tokens", "Batch Seconds"]


def probability(margin, temperature=1.0):
    if temperature <= 0 or not math.isfinite(temperature) or not math.isfinite(margin):
        raise ValueError("invalid temperature or margin")
    return 1 / (1 + math.exp(min(700, -margin / temperature)))


def candidates(text, tokenizer):
    matches = list(re.finditer(r'"sufficient"\s*:\s*(true|false)(?=\s*[,}])', text, re.I))
    if len(matches) != 1:
        raise ValueError("ambiguous_boolean")
    match = matches[0]
    prefix = text[:match.start(1)]
    words = ["true", "false"]
    if match[1].isupper():
        words = [s.upper() for s in words]
    elif match[1][0].isupper():
        words = [s.capitalize() for s in words]
    yes, no = [tokenizer.encode(prefix + word, add_special_tokens=False) for word in words]
    common = 0
    while common < min(len(yes), len(no)) and yes[common] == no[common]:
        common += 1
    if common == min(len(yes), len(no)):
        raise ValueError("ambiguous_tokens")
    return yes[:common], yes[common:], no[common:]


def score_batch(model, tokenizer, ids, masks, outputs):
    import torch
    batch = []
    with torch.inference_mode():
        for inputs, mask, output in zip(ids, masks, outputs):
            started = time.perf_counter()
            generated = output[len(inputs):].tolist()
            text = tokenizer.decode(generated, skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False)
            row = {"Judge Input Tokens": int(mask.sum()),
                   "Judge Output Tokens": sum(i != tokenizer.pad_token_id for i in generated)}
            try:
                prefix, yes, no = candidates(text, tokenizer)
                prompt = inputs[mask.bool()].tolist() + prefix
                # Evaluate the shared prefix once, then only the necessary suffixes.
                cache = {}
                def logprob(suffix):
                    total = 0.0
                    for i, token in enumerate(suffix):
                        previous = tuple(suffix[:i])
                        if previous not in cache:
                            x = torch.tensor([prompt + list(previous)], device=model.device)
                            logits = model(input_ids=x, use_cache=False, logits_to_keep=1).logits
                            cache[previous] = logits[0, -1].float().log_softmax(-1)
                        total += cache[previous][token].item()
                    return total
                a, b = logprob(yes), logprob(no)
                if not math.isfinite(a - b):
                    raise ValueError("nonfinite")
                row.update({"LogProb True": a, "LogProb False": b, "Score Status": "ok"})
            except ValueError as exc:
                row["Score Status"] = str(exc)
            row["Score Seconds"] = time.perf_counter() - started
            batch.append(row)
    return batch


def decide(raw, score, turn, limit, evidence, gaps, temperature, threshold):
    row = dict(score)
    stop = raw
    if score["Score Status"] == "ok":
        margin = score["LogProb True"] - score["LogProb False"]
        p = probability(margin, temperature)
        row.update({"Decision Confidence": p if raw else 1-p, "P Sufficient": probability(margin), "P Calibrated": p})
        if threshold is not None:
            stop = p >= threshold
    if turn == limit:
        reason = "budget"
        stop = raw  # retain the baseline terminal flag for legacy readers
    elif turn == 0 and not evidence.strip():
        reason, stop = "first", False
    else:
        reason = "active" if stop else "continue"
    row.update({"Raw Gate Output": raw, "Threshold": threshold,
                "Policy Stop": reason == "active", "Stop Reason": reason,
                "Gap Fallback": reason == "continue" and not gaps,
                "Retrieval Count": turn + int(reason in ("first", "continue")),
                "Judge Evidence Before": evidence})
    return stop, row


def apply_policy(scores, verdicts, contexts, gaps, turn, limit):
    config = json.loads(os.environ["S2G_CONFIDENCE"])
    if not scores or len(scores) != len(verdicts):
        raise RuntimeError("missing scores: check judge hook")
    records = []
    for i, raw in enumerate(verdicts):
        verdicts[i], row = decide(raw, scores[i], turn, limit, contexts[i], gaps[i],
                                  config["temperature"], config["threshold"])
        records.append(row)
    return records
