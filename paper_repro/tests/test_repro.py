import json
import tempfile
import unittest
from pathlib import Path

from paper_repro.experiments import REGISTRY
from paper_repro.statistics import summarize
from paper_repro.workload import generate
from paper_repro.tools.prepare_math import last_boxed, prepare
from paper_repro.tools.evaluate_math import normalize
from paper_repro.tools.calibrate_option_costs import fit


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

    def test_nested_boxed_answer(self):
        self.assertEqual(last_boxed(r"work \boxed{\frac{7}{27}}"), r"\frac{7}{27}")
        self.assertEqual(normalize(r"FINAL_ANSWER: \boxed{\frac{7}{27}}"), "7/27")

    def test_nonnegative_latency_fit_recomputes_constant_intercept(self):
        intercept, slope = fit([(100, 0.040), (100, 0.042), (200, 0.030), (200, 0.032)])
        self.assertEqual(slope, 0.0)
        self.assertAlmostEqual(intercept, 0.036, places=9)


if __name__ == "__main__":
    unittest.main()

