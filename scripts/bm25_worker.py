"""Run the pinned upstream loop with the paper's K=1 and title deduplication."""
import functools
import importlib.util
import os
import random
from pathlib import Path

from common import CFG, task_config


def configure(upstream, cfg):
    method = cfg.get("method", "s2g")
    if method in ("standard_rag", "without_judge"):
        upstream.call_suff_gate_batch = lambda questions, *_: ([False] * len(questions), [[] for _ in questions])
    elif method == "without_sft":
        trained_gate = upstream.call_suff_gate_batch

        def base_gate(questions, contexts, model, tokenizer):
            with model.disable_adapter():
                return trained_gate(questions, contexts, model, tokenizer)

        upstream.call_suff_gate_batch = base_gate
    if method in ("standard_rag", "without_extractor"):
        upstream.concat_and_pick_sentences_batch = lambda questions, **kwargs: [None] * len(questions)
        upstream.merge_evidence_only = lambda titles, texts, _: upstream.concat_raw_retrieved_docs(titles, texts)
    upstream.build_query_from_missing = functools.partial(upstream.build_query_from_missing,
                                                         max_facts=cfg["max_gap_items"])
    search_name = cfg["retriever"] + "_search_batch"
    original = getattr(upstream, search_name)

    def search(queries, past, k=6, remove_repeat_docs=True):
        # Upstream searches the first max(k, 50) hits and filters document IDs.
        titles, texts, ids = original(queries, past, k=max(50, k), remove_repeat_docs=remove_repeat_docs)
        out_titles, out_texts, out_ids = [], [], []
        for query_titles, query_texts, query_ids, past_ids in zip(titles, texts, ids, past):
            seen = {upstream.corpus[i]["title"] for i in past_ids if i in upstream.corpus}
            kept = []
            for title, text, doc_id in zip(query_titles, query_texts, query_ids):
                if title not in seen:
                    kept.append((title, text, doc_id))
                    seen.add(title)
                if len(kept) == k:
                    break
            if not kept:
                kept = [("No results found.", "No results found.", "")]
            names, bodies, keys = zip(*kept)
            out_titles.append(list(names))
            out_texts.append(list(bodies))
            out_ids.append(list(keys))
        return out_titles, out_texts, out_ids

    setattr(upstream, search_name, search)


def main():
    import numpy as np
    import torch

    cfg = task_config(os.getenv("S2G_TASK", CFG["task"]))
    source = Path(os.environ["S2G_DATA"]) / "upstream/inference" / f"inference_{cfg['retriever']}.py"
    spec = importlib.util.spec_from_file_location("s2g_inference", source)
    upstream = importlib.util.module_from_spec(spec)
    if "S2G_4090_THRESHOLD" in os.environ:
        import json
        from gpu_runtime import load
        load(upstream, source, json.loads(os.environ["S2G_4090_THRESHOLD"]))
    else:
        spec.loader.exec_module(upstream)
    configure(upstream, cfg)
    # Preserve literal strings such as "NA" in answer columns.
    upstream.pd.read_csv = functools.partial(upstream.pd.read_csv, keep_default_na=False, dtype={"ID": str, "Answer": str})
    seed = int(os.environ["S2G_SEED"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    upstream.main()


if __name__ == "__main__":
    main()
