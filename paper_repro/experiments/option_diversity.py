from __future__ import annotations

from ..models import Result
from ..policies import service_cost
from ..workload import generate
from ..models import Replica


def run(config: dict, quick: bool = False):
    rows: list[Result] = []
    workers, concurrency = config["workers"], 1
    for dataset, spec in config["datasets"].items():
        for seed in config["seeds"]:
            trace = generate(dataset, spec, config["options"], seed, concurrency, 12 if quick else None)
            for workflow in trace:
                for option in workflow.options:
                    replica = Replica(0, workflow.arrival_s, option.name)
                    total, prefill, reused = service_cost(option, replica, config["service"], workflow.arrival_s)
                    rows.append(Result("option_diversity", dataset, option.name, seed, workers, concurrency, workflow.workflow_id, option.name, 0, workflow.arrival_s, workflow.arrival_s, workflow.arrival_s + total, total, prefill, option.predicted_quality, reused, 0.0))
    return rows

