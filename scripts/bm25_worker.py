"""Run the pinned upstream loop with the paper's K=1 and title deduplication."""
import functools
import importlib.util
import os
import random
from pathlib import Path

import numpy as np
import torch
from common import CFG


def main():
    source = Path(os.environ["S2G_DATA"]) / "upstream/inference/inference_bm25.py"
    spec = importlib.util.spec_from_file_location("s2g_bm25", source)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    upstream.build_query_from_missing = functools.partial(upstream.build_query_from_missing,
                                                         max_facts=CFG["max_gap_items"])
    original = upstream.bm25_search_batch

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

    upstream.bm25_search_batch = search
    seed = int(os.environ["S2G_SEED"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    upstream.main()


if __name__ == "__main__":
    main()
