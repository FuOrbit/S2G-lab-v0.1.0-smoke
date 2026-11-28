import csv
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bm25_worker import configure
from common import FULL_TASKS, save, task_config
import summarize_full


class FullExperiment(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(len(FULL_TASKS), 12)
        self.assertEqual(sum(task_config(k)["count"] for k in FULL_TASKS), 106137)

    def test_variants(self):
        for task in FULL_TASKS:
            cfg = task_config(task)
            method = cfg["method"]
            search = lambda *a, **kw: ([["A", "A", "B"]], [["one", "two", "three"]], [["1", "2", "3"]])
            state = {"adapter": True}

            @contextmanager
            def disable():
                state["adapter"] = False
                try:
                    yield
                finally:
                    state["adapter"] = True

            loop = SimpleNamespace(corpus={}, build_query_from_missing=lambda *args, max_facts: max_facts,
                                   call_suff_gate_batch=lambda *args: ([state["adapter"]], [["gap"]]),
                                   concat_and_pick_sentences_batch=lambda **kw: [["1"]],
                                   merge_evidence_only=lambda *args: "selected",
                                   concat_raw_retrieved_docs=lambda *args: "raw",
                                   bm25_search_batch=search, e5_search_batch=search)
            configure(loop, cfg)
            with self.subTest(task=task):
                gate, gaps = loop.call_suff_gate_batch(["q"], [""], SimpleNamespace(disable_adapter=disable), None)
                self.assertEqual(gate, [method in ("s2g", "without_extractor")])
                self.assertTrue(state["adapter"])
                self.assertEqual(gaps == [[]], method in ("without_judge", "standard_rag"))
                self.assertEqual(cfg["max_turns"], 1 if method == "standard_rag" else 4)
                self.assertEqual(loop.build_query_from_missing("q", []), 1)
                picked = loop.concat_and_pick_sentences_batch(questions=["q"])[0]
                merged = loop.merge_evidence_only(["a"], ["b"], picked)
                self.assertEqual(merged, "raw" if method in ("standard_rag", "without_extractor") else "selected")
                self.assertEqual(getattr(loop, cfg["retriever"] + "_search_batch")(["q"], [[]])[0], [["A", "B"]])

    def test_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "dist").mkdir()
            for name in FULL_TASKS:
                cfg = task_config(name)
                run = root / "runs" / ("full-" + name)
                run.mkdir(parents=True)
                save(run / "manifest.json", {"config": cfg, "expected_ids": ["q"], "project_commit": "test"})
                save(run / "time-00000.json", {"count": 1, "seconds_including_model_load": 12})
                (run / "shard-00000.csv").write_text(
                    "ID,Turn,Gate Output,Reasoner Answer,Gold Answer,Correct Answer\nq,1,True,cat,['cat'],True\n")
                (root / "dist" / (run.name + ".zip")).write_bytes(b"test digest input")
            counts = {d: 1 for d, _, _ in FULL_TASKS.values()}
            with patch.object(summarize_full, "ROOT", root), patch.dict(summarize_full.MATRIX, dev_counts=counts):
                summarize_full.summarize()
            with (root / "dist/results.csv").open(encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 12)
            self.assertTrue(all(float(row["EM"]) == 100 for row in rows))
