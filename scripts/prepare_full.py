"""Build the additional two development sets and their shared retrieval corpora."""
import argparse
import csv
import fcntl
import functools
import json
import runpy
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from common import MATRIX, PIN, check_source, data_root, digest, save
from prepare import build_index


def prepare(dataset):
    from datasets import load_dataset
    from pyserini.search.lucene import LuceneSearcher

    root = data_root()
    source = check_source()
    base = json.loads((root / "resources.json").read_text())
    ready = root / f"{dataset}-resources.json"
    csv_path = root / f"{dataset}_dev.csv"
    if ready.exists():
        info = json.loads(ready.read_text())
        if info["upstream"] != PIN or info["csv_sha256"] != digest(csv_path):
            raise ValueError("Prepared resources differ; use a fresh data directory")
        print("Already prepared:", ready)
        return

    start = time.monotonic()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source / "bm25_search"))
    from fullwiki_resources import save_outputs, write_jsonl
    work = Path(tempfile.mkdtemp(prefix=dataset + "-", dir=root))
    bm25 = work / "bm25_search"
    writer = runpy.run_path(str(source / f"data/prepare_{dataset}.py"))["save_split_to_csv"]
    raw_hashes = {}
    if dataset == "triviaqa":
        import bm25_init_triviaqa as builder
        revision = MATRIX["trivia_revision"]
        load = functools.partial(load_dataset, revision=revision)
        builder.load_dataset_modules = lambda: (load, None)
        dev = load("mandarjoshi/trivia_qa", "rc.wikipedia", split="validation")
        writer(dev, csv_path)
        corpus = builder.load_triviaqa_union_corpus("rc.wikipedia", builder.PREFERRED_SPLITS,
                    builder.DEFAULT_CHUNK_MAX_CHARS, builder.DEFAULT_CHUNK_OVERLAP_SENTENCES)
        prefix = "triviaqa"
    else:
        import bm25_init_2wikiqa as builder
        raw = work / "raw"
        subprocess.run([sys.executable, str(source / "data/download_2wikimultihopqa.py"),
                        "--output-dir", str(raw)], check=True)
        splits = [raw / name for name in ("train.json", "dev.json", "test.json")]
        raw_hashes = {p.name: digest(p) for p in splits}
        writer(json.loads(splits[1].read_text(encoding="utf-8")), csv_path)
        corpus = builder.load_2wiki_ircot_corpus(splits)
        revision = "data_ids_april7.zip"
        prefix = "2wiki"
    csv.field_size_limit(100_000_000)
    with csv_path.open(encoding="utf-8", newline="") as stream:
        ids = [r["ID"] for r in csv.DictReader(stream)]
    if len(ids) != MATRIX["dev_counts"][dataset] or len(set(ids)) != len(ids):
        raise ValueError(f"Unexpected {dataset} IDs: {len(ids)} rows, {len(set(ids))} unique")
    write_jsonl(corpus, bm25 / "collection/corpus.jsonl")
    index = bm25 / "index"
    build_index(bm25 / "collection", index)
    cp = bm25 / "corpus" / f"{prefix}_corpus.pkl"
    settings = cp.with_name(prefix + "_retriever_settings.pkl")
    save_outputs(corpus, cp, settings, index, k1=builder.K1, b=builder.B, source=dataset)
    searcher = LuceneSearcher(str(index))
    if searcher.num_docs != len(corpus) or not searcher.search("United States", k=1):
        raise ValueError("Lucene index failed the coverage/control-query check")
    save(ready, {"upstream": PIN, "work": str(work), "settings_file": settings.relative_to(work).as_posix(),
         "settings_sha256": digest(settings), "csv_sha256": digest(csv_path), "dev_rows": len(ids),
         "documents": len(corpus), "corpus_sha256": digest(cp), "raw_sha256": raw_hashes,
         "data_revision": revision, "adapter_sha256": base["adapter_sha256"], "model_paths": base["model_paths"],
         "prepare_seconds": round(time.monotonic() - start, 2)})
    print("Prepared:", ready)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["triviaqa", "2wikimultihopqa"], required=True)
    args = parser.parse_args()
    with (data_root() / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare(args.dataset)
