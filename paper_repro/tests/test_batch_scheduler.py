import unittest
import random

from paper_repro.batch.cost import CostModel
from paper_repro.batch.io import validate_formal_inputs
from paper_repro.batch.models import BatchTask, ExecutionOption, ReplicaSnapshot
from paper_repro.batch.scheduler import BatchScheduler


def task(task_id: str) -> BatchTask:
    return BatchTask(
        task_id=task_id, workflow_id=task_id, dataset="test", arrival_s=0.0,
        reference_jct_s=2.0, deferral_cost_s=0.1, quality_target=0.9,
        options=(
            ExecutionOption("A", "a", 100, 5, 0.95, post_jct_s=0.2),
            ExecutionOption("B", "b", 100, 5, 0.95, post_jct_s=0.2),
        ),
    )


class BatchSchedulerTests(unittest.TestCase):
    def setUp(self):
        self.tasks = [task("t0"), task("t1"), task("t2")]
        self.replicas = [
            ReplicaSnapshot(0, 0.05, 0.5, {"A": 100}, prefill_s_per_token=0.001),
            ReplicaSnapshot(1, 0.00, 0.5, {"B": 100}, prefill_s_per_token=0.001),
        ]

    def test_pair_cost_is_option_replica_specific(self):
        model = CostModel(default_decode_tokens_per_s=100)
        pairs = [
            model.evaluate(self.tasks[0], option, replica)
            for option in self.tasks[0].options
            for replica in self.replicas
        ]
        costs = {(pair.option_name, pair.replica_id): pair.service_s for pair in pairs}
        self.assertLess(costs[("A", 0)], costs[("A", 1)])
        self.assertLess(costs[("B", 1)], costs[("B", 0)])

    def test_sequential_and_joint_schedules_respect_capacity(self):
        scheduler = BatchScheduler(CostModel(default_decode_tokens_per_s=100))
        for method in ("Option-First", "Replica-First", "Joint-Greedy"):
            with self.subTest(method=method):
                schedule = scheduler.schedule(method, self.tasks, self.replicas)
                schedule.validate(self.tasks, self.replicas)

    def test_formal_validation_rejects_smoke_defaults(self):
        with self.assertRaisesRegex(ValueError, "formal batch input validation failed"):
            validate_formal_inputs(self.tasks, self.replicas, {})

    def test_coflow_and_exact_respect_capacity(self):
        try:
            import scipy  # noqa: F401
        except ImportError:
            self.skipTest("scipy is not installed")
        scheduler = BatchScheduler(CostModel(default_decode_tokens_per_s=100))
        coflow = scheduler.schedule("COFLOW-Batch", self.tasks, self.replicas)
        exact = scheduler.schedule("Exact", self.tasks, self.replicas)
        coflow.validate(self.tasks, self.replicas)
        exact.validate(self.tasks, self.replicas)
        self.assertGreaterEqual(exact.predicted_utility_s + 1e-9, coflow.predicted_utility_s)
        self.assertGreaterEqual(coflow.predicted_utility_s + 1e-9, 0.5 * exact.predicted_utility_s)

    def test_coflow_half_bound_on_seeded_instances(self):
        try:
            import scipy  # noqa: F401
        except ImportError:
            self.skipTest("scipy is not installed")
        rng = random.Random(19)
        scheduler = BatchScheduler(CostModel(default_prefill_tokens_per_s=100, default_decode_tokens_per_s=100))
        for instance in range(20):
            replicas = [
                ReplicaSnapshot(
                    replica_id=i, queue_wait_s=rng.random() * 0.1,
                    service_budget_s=rng.uniform(0.6, 1.5),
                    cached_prefix_tokens={f"o{k}": rng.randrange(100) for k in range(3)},
                    prefill_s_per_token=0.01,
                )
                for i in range(3)
            ]
            tasks = [
                BatchTask(
                    task_id=f"t{j}", workflow_id=f"w{j}", dataset="test", arrival_s=0,
                    reference_jct_s=3, deferral_cost_s=0.1, quality_target=1,
                    options=tuple(
                        ExecutionOption(f"o{k}", "x", 100, rng.randrange(1, 10), 1, post_jct_s=rng.random() * 0.3)
                        for k in range(3)
                    ),
                )
                for j in range(5)
            ]
            with self.subTest(instance=instance):
                coflow = scheduler.schedule("COFLOW-Batch", tasks, replicas)
                exact = scheduler.schedule("Exact", tasks, replicas)
                self.assertGreaterEqual(coflow.predicted_utility_s + 1e-7, 0.5 * exact.predicted_utility_s)


if __name__ == "__main__":
    unittest.main()
