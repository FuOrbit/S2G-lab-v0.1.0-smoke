"""Build the portable smoke-test BM25 resources from the verified BEIR download."""
import argparse
import hashlib
import json
import pickle
import subprocess
import zipfile
from pathlib import Path

from common import PIN, digest, save


def convert(archive, output):
    with archive.open("rb") as handle:
        if hashlib.file_digest(handle, "md5").hexdigest() != "f412724f78b0d91183a0e86805e16114":
            raise ValueError("BEIR HotpotQA archive checksum mismatch")
    collection = output / "collection"
    collection.mkdir(parents=True, exist_ok=True)
    corpus_dir = output / "bm25_search/corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    corpus = {}
    with zipfile.ZipFile(archive) as z, z.open("hotpotqa/corpus.jsonl") as rows, (
        collection / "corpus.jsonl"
    ).open("w", encoding="utf-8", newline="\n") as stream:
        for line in rows:
            doc = json.loads(line)
            key, title, text = doc["_id"], doc["title"], doc["text"]
            corpus[key] = {"title": title, "text": text}
            contents = f"{title.strip()} {text.strip()}".strip()
            stream.write(json.dumps({"id": key, "contents": contents}, ensure_ascii=False) + "\n")
    if len(corpus) != 5233329:
        raise ValueError(f"Unexpected HotpotQA corpus size: {len(corpus)}")
    with (corpus_dir / "corpus.pkl").open("wb") as handle:
        pickle.dump(corpus, handle, protocol=4)
    return len(corpus)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "jar", "java", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    index = out / "bm25_search/index"
    if index.exists():
        parser.error("Choose a new output directory; existing indexes are preserved")
    count = convert(args.archive, out)
    subprocess.run([str(args.java), "-Xmx6g", "-cp", str(args.jar),
                    "io.anserini.index.IndexCollection", "-collection", "JsonCollection",
                    "-input", str(out / "collection"), "-index", str(index),
                    "-generator", "DefaultLuceneDocumentGenerator", "-threads", "4",
                    "-storePositions", "-storeDocvectors", "-storeRaw"], check=True)
    subprocess.run([str(args.java), "-cp", str(args.jar), str(Path(__file__).with_name("VerifyIndex.java")),
                    str(index), str(count)], check=True)
    # Upstream opens these paths relative to its worker's cwd on Linux.
    with (out / "bm25_search/corpus/retriever_settings.pkl").open("wb") as handle:
        pickle.dump({"index_dir": "bm25_search/index", "k1": 0.9, "b": 0.4,
                     "source": "official_fullwiki"}, handle)
    save(out / "bm25.json", {"upstream": PIN, "documents": count,
         "corpus_sha256": digest(out / "bm25_search/corpus/corpus.pkl"),
         "index_files": {p.name: digest(p) for p in sorted(index.iterdir()) if p.is_file()}})


if __name__ == "__main__":
    main()
