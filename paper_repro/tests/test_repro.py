import json
import tempfile
import unittest
from pathlib import Path

from paper_repro.experiments import REGISTRY
from paper_repro.statistics import summarize
from paper_repro.workload import generate


ROOT = Path(__file__).resolve().parents[1]


class ReproTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / "configs" / "default.json").read_text(encoding="utf-8"))

    def test_trace_is_deterministic(self):
        args = ("MATH", self.config["datasets"]["MATH"], self.config["options"], 11, 8)
        self.assertEqual(generate(*args), generate(*args))

    def test_all_experiments_smoke(self):
        for name, run in REGISTRY.items():
            with self.subTest(name=name):
                rows = run(self.config, quick=True)
                self.assertTrue(rows)
                summary = summarize(rows)
                self.assertTrue(summary)
                self.assertTrue(all(x["mean_jct_s"] > 0 for x in summary))

    def test_paired_methods_use_same_workflow_ids(self):
        rows = REGISTRY["joint"](self.config, quick=True)
        keys = {}
        for row in rows:
            keys.setdefault((row.seed, row.workers, row.method), set()).add(row.workflow_id)
        for seed in self.config["scale_seeds"]:
            for workers in self.config["scale_workers"]:
                self.assertEqual(keys[(seed, workers, "CoFlow")], keys[(seed, workers, "CoFlow-Sequential")])


if __name__ == "__main__":
    unittest.main()

