"""Offline tests with deterministic doubles for the pinned upstream loop."""
import ast
import csv
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_4090 import DATASETS, fixed_ids, groups
from common import PIN, ROOT, save
from confidence_suite import freeze, pack
from gpu_runtime import adapt, decide
from summarize_confidence import audit, summarize, table
from extensions.confidence.policy import candidates


def upstream_loop(kind):
    src = Path(os.getenv("S2G_DATA", str(ROOT / "runtime"))) / "upstream"
    if not src.is_dir():
        src = ROOT / "vendor" / ("S2G-RAG-" + PIN)
    path = src / "inference" / f"inference_{kind}.py"
    if not path.exists():
        raise unittest.SkipTest("Set S2G_DATA to test pinned upstream")
    tree = ast.parse(adapt(path.read_text(encoding="utf-8")))
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in {"main_batch", "append_evidence_context",
                                   "update_task_with_evidence", "should_force_first_retrieval",
                                   "build_query_from_missing"}]
    return compile(tree, str(path), "exec")


def simulate(loop, cfg, qid):
    def gate(questions, contexts, *args):
        score = {"Score Seconds": 0, "Score Status": "disabled"}
        if cfg["threshold"] is not None:
            score.update({"Score Status": "ok", "LogProb True": -1., "LogProb False": -1.})
        return [bool(contexts[0])], [[]], [score]

    def search(*args, **kwargs):
        return [["title"]], [["text"]], [["id"]]

    env = dict(gate_model=None, gate_tokenizer=None, decide=decide, clock=time.perf_counter,
               threshold=cfg["threshold"], call_suff_gate_batch=gate,
               concat_raw_retrieved_docs=lambda *a:"doc",
               concat_and_pick_sentences_batch=lambda **kw:[[]],
               merge_evidence_only=lambda *a:"fact", get_answer_system_prompt=lambda d:"",
               call_reasoner_batch=lambda **kw:["ans"],
               extract_final_answer_and_rationale=lambda *a:("ans",""),
               normalize_answer=str, exact_match_multiple=lambda *a:1)
    env[cfg["retriever"]+"_search_batch"] = search
    exec(loop, env)
    rows = env["main_batch"](["Question: q\nContext:\n"], "OEQ", [qid], [["ans"]], [["title"]],
                             None, 4, cfg["dataset"], False, 6, True, ["q"], False)
    for row in rows:
        for key in ("P Sufficient", "Decision Confidence"):
            row.setdefault(key, "")
    return rows


class DualGPU(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(len(dict(groups())), 24)
        self.assertEqual(sum(c["count"] for _, c in groups()), 24000)
        self.assertEqual(sum(c["count"] for _, c in groups(True)), 128)
        for d in DATASETS:
            self.assertEqual(len(set(fixed_ids(d))), 1000)

    def test_policy(self):
        tok = SimpleNamespace(encode=lambda text, **kw: list(text))
        prefix, yes, no = candidates('{"sufficient": true}', tok)
        self.assertEqual("".join(prefix+no), '{"sufficient": false')
        self.assertEqual("".join(yes), "true")
        with self.assertRaises(ValueError):
            candidates('{"sufficient":"false"}', tok)
        score = {"Score Status":"ok", "LogProb True":-2, "LogProb False":-1}
        self.assertFalse(decide(True, score, 0, 4, "", [], 1, .1)[0])
        self.assertGreater(decide(False, score, 1, 4, "x", [], 1, .3)[1]["Decision Confidence"], .7)
        self.assertTrue(decide(True, {"Score Status":"invalid"}, 1, 4, "x", [], 1, .7)[0])
        self.assertEqual(decide(False, score, 4, 4, "x", [], 1, .1)[1]["Stop Reason"], "budget")

    def test_resume_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"manifest.json"
            freeze(path, {"commit":"a"})
            with self.assertRaises(ValueError):
                freeze(path, {"commit":"b"})

    def test_24_arms(self):
        loops = {k:upstream_loop(k) for k in ("e5", "bm25")}
        tasks = [(name, dict(cfg, count=1)) for name, cfg in groups()]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"delivery"
            for name, cfg in tasks:
                qid = fixed_ids(cfg["dataset"])[0]
                run = root / "predictions" / name
                run.mkdir(parents=True)
                save(run.parent / (cfg["dataset"]+"-support.json"), {qid:["fact"]})
                save(run/"manifest.json", dict(config=cfg, expected_ids=[qid], project_commit="test"))
                rows = simulate(loops[cfg["retriever"]], cfg, qid)
                table(run/"shard-00000.csv", rows)
                self.assertEqual(len(rows), 5 if cfg["strategy"] == "E3" else 2)
                self.assertEqual(rows[1]["Judge Evidence Before"], "fact")
            save(root/"run_manifest.json", {"commit":"test"})
            with patch("summarize_confidence.groups", return_value=tasks), patch("builtins.print"):
                summarize(root)
            with (root/"metrics.csv").open(encoding="utf-8-sig") as h:
                result = list(csv.DictReader(h))
                self.assertEqual(len(result), 24)
                self.assertEqual(float(result[3]["retrievals"]), 4)
            with patch("confidence_suite.ROOT", Path(tmp)), patch("builtins.print"):
                pack(root)
            self.assertTrue((root/"SHA256SUMS").exists())
            rows[-1]["Stop Reason"] = "active"
            table(run/"shard-00000.csv", rows)
            with self.assertRaises(ValueError):
                audit(run, cfg, {})
