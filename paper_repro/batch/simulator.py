from __future__ import annotations

import statistics
import time
from dataclasses import replace

from .models import BatchTask, ReplicaSnapshot
from .scheduler import BatchScheduler


def run_simulation(tasks: list[BatchTask], replicas: list[ReplicaSnapshot], method: str, batch_size: int,
                   round_interval_s: float = 0.1) -> tuple[list[dict], dict]:
    scheduler = BatchScheduler()
    rows = []
    round_index = 0
    consecutive_empty_rounds = 0
    pending = list(tasks)
    while pending:
        ready = pending[:batch_size]
        pending = pending[batch_size:]
        task_by_id = {task.task_id: task for task in ready}
        scheduler_started = time.perf_counter()
        schedule = scheduler.schedule(method, ready, replicas)
        scheduler_ms = (time.perf_counter() - scheduler_started) * 1000
        selected_ids = set()
        for pair in schedule.selected:
            selected_ids.add(pair.task_id)
            rows.append({
                "round": round_index,
                "method": schedule.method,
                "task_id": pair.task_id,
                "workflow_id": pair.workflow_id,
                "option": pair.option_name,
                "replica": pair.replica_id,
                "predicted_service_s": pair.service_s,
                "predicted_finish_s": pair.finish_s,
                "jct_s": max(0.0, round_index * round_interval_s - task_by_id[pair.task_id].arrival_s)
                + pair.finish_s + float(pair.metadata.get("post_jct_s", 0.0)),
                "utility_s": pair.utility_s,
                "reused_tokens": pair.reused_tokens,
                "deferred": False,
                "schedule_predicted_utility_s": schedule.predicted_utility_s,
                "schedule_diagnostics": schedule.diagnostics,
                "scheduler_ms": scheduler_ms,
            })
        deferred = [task for task in ready if task.task_id not in selected_ids]
        for task in deferred:
            pending.append(replace(task, deferral_age=task.deferral_age + 1, deferral_cost_s=task.deferral_cost_s * 2))
        if deferred and not schedule.selected:
            consecutive_empty_rounds += 1
            if consecutive_empty_rounds > 64:
                raise RuntimeError("scheduler made no progress for 64 rounds; check service budgets and utilities")
        else:
            consecutive_empty_rounds = 0
        round_index += 1
    jcts = [row["jct_s"] for row in rows]
    report = {
        "method": method,
        "tasks": len(rows),
        "rounds": round_index,
        "mean_jct_s": statistics.fmean(jcts),
        "p95_jct_s": sorted(jcts)[max(0, int(0.95 * len(jcts)) - 1)],
        "mean_reused_tokens": statistics.fmean(row["reused_tokens"] for row in rows),
        "predicted_utility_s": sum(
            next(row["schedule_predicted_utility_s"] for row in rows if row["round"] == index)
            for index in sorted({row["round"] for row in rows})
        ),
    }
    return rows, report
