from __future__ import annotations

import random

from .models import Replica, Result, Workflow
from .policies import decide, service_cost


def simulate(experiment: str, workflows: list[Workflow], method: str, seed: int, workers: int, concurrency: int, service: dict, quality_slack: float, reuse_enabled: bool = True) -> list[Result]:
    replicas = [Replica(i) for i in range(workers)]
    results = []
    for workflow in workflows:
        decision = decide(method, workflow, replicas, service, quality_slack)
        total, prefill, reused = service_cost(decision.option, decision.replica, service, workflow.arrival_s, reuse_enabled)
        start = max(workflow.arrival_s, decision.replica.available_s)
        finish = workflow.arrival_s + total
        scheduler_ms = service["scheduler_tick_s"] * 1000 * (len(workflow.options) * workers if method == "CoFlow" else 1)
        finish += scheduler_ms / 1000
        decision.replica.available_s = finish
        if reuse_enabled:
            decision.replica.cached_option = decision.option.name
        # Outcome noise is keyed by workflow and option, never by method. Thus
        # two methods choosing the same option receive the same paired outcome.
        rng = random.Random(f"outcome:{seed}:{workflow.workflow_id}:{decision.option.name}")
        quality = max(0.0, min(1.0, decision.option.predicted_quality + rng.gauss(0, 0.01)))
        results.append(Result(
            experiment, workflow.dataset, method, seed, workers, concurrency,
            workflow.workflow_id, decision.option.name, decision.replica.replica_id,
            workflow.arrival_s, start, finish, finish - workflow.arrival_s,
            max(0.0001, start - workflow.arrival_s + prefill), quality, reused, scheduler_ms,
        ))
    return results

