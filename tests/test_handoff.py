import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import save
from evaluate import evaluate, final_rows
from pack import pack
from verify import verify


class Handoff(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run = self.root / "smoke-test"
        self.run.mkdir()
        self.ids = [str(i) for i in range(32)]
        save(self.run / "manifest.json", {"expected_ids": self.ids, "config": {"max_turns": 4}})
        for name in ["environment.txt", "worker.log", "upstream.log"]:
            (self.run / name).write_text("synthetic QA fixture\n")
        self.fields = ["ID", "Turn", "Gate Output", "Reasoner Answer", "Gold Answer", "Correct Answer"]
        self.rows = []
        for i, qid in enumerate(self.ids):
            self.rows.append([qid, 1, False, "", "['New York City']", False])
            answer = "the New York City!" if i % 2 == 0 else "new york"
            self.rows.append([qid, 2, True, answer, "['New York City']", i % 2 == 0])
        self.shard = self.run / "shard-00000.csv"
        self.write(self.rows)

    def write(self, rows):
        with self.shard.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(self.fields)
            writer.writerows(rows)

    def test_round_trip(self):
        pack(self.run, self.root)
        with ZipFile(self.root / "smoke-test.zip") as archive:
            archive.extractall(self.root / "receiver")
        received = self.root / "receiver/smoke-test"
        scores = verify(received)["full"]
        self.assertEqual((scores["count"], scores["EM"]), (32, 50.0))
        self.assertAlmostEqual(scores["F1"], 90)
        (received / "worker.log").write_text("changed")
        with self.assertRaisesRegex(ValueError, "verification failed"):
            verify(received)

    def test_incomplete_and_duplicate(self):
        for rows in (self.rows[:-1], self.rows + [self.rows[-1]], self.rows[1:]):
            with self.subTest(count=len(rows)):
                self.write(rows)
                with self.assertRaises(ValueError):
                    evaluate(self.run)

    def test_budget_terminal(self):
        rows = [["x", t, False, "", "['cat']", False] for t in range(1, 6)]
        self.write(rows)
        self.assertEqual(final_rows([self.shard], ["x"], 4)["x"][1:], (0, 0.0))

    def test_first_thousand_follows_input(self):
        ids = [str(i) for i in range(1001)]
        save(self.run / "manifest.json", {"expected_ids": ids, "config": {"max_turns": 4}})
        self.write([[i, 1, True, "cat" if i == "1000" else "dog", "['cat']", i == "1000"]
                    for i in reversed(ids)])
        result = evaluate(self.run)
        self.assertEqual(result["first_1000"]["EM"], 0)
        self.assertGreater(result["full"]["EM"], 0)


if __name__ == "__main__":
    unittest.main()
