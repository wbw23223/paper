from __future__ import annotations

import heapq
import math
import statistics
import time
from dataclasses import replace

from paper_repro.batch.live_state import RadixCacheMirror
from paper_repro.batch.scheduler import BatchScheduler


def replay(tasks, replicas, method, concurrency_per_worker=6, token_capacity=53780):
    """Replay a frozen four-stage workflow trace as completion-driven events."""
    if not tasks or not replicas:
        raise ValueError("replay needs tasks and replicas")
    by_workflow = {}
    for task in tasks:
        stage = int(task.metadata["stage"])
        stages = by_workflow.setdefault(task.workflow_id, {})
        if stage in stages:
            raise ValueError(f"duplicate {task.workflow_id} stage {stage}")
        stages[stage] = task
    if any(set(stages) != {0, 1, 2, 3} for stages in by_workflow.values()):
        raise ValueError("each frozen workflow must contain stages 0–3")

    ordered = sorted(by_workflow, key=lambda wid: (by_workflow[wid][0].arrival_s, wid))
    max_live_workflows = min(len(ordered), concurrency_per_worker * len(replicas))
    max_running = 3
    replica_index = {replica.replica_id: replica for replica in replicas}
    cache = {rid: RadixCacheMirror(token_capacity) for rid in replica_index}
    active = {rid: [] for rid in replica_index}
    events = []
    waiting = {}
    workflow_arrivals = {}
    rows = []
    scheduler = BatchScheduler()
    scheduler_times_ms = []
    next_workflow = 0
    completed = 0
    event_id = 0
    now = 0.0

    def admit():
        nonlocal next_workflow
        while next_workflow < len(ordered) and next_workflow - completed < max_live_workflows:
            wid = ordered[next_workflow]
            waiting[wid] = (by_workflow[wid][0], now)
            workflow_arrivals[wid] = now
            next_workflow += 1

    admit()
    while completed < len(ordered):
        while events and events[0][0] <= now + 1e-9:
            finish, _, rid, task, option, dispatch, ready_at, pair = heapq.heappop(events)
            active[rid].remove(finish)
            prompt_ids = tuple(option.metadata.get("prompt_ids", ()))
            if prompt_ids:
                cache[rid].insert(prompt_ids, 1000 if task.metadata["stage"] < 3 else 0)
            stage = int(task.metadata["stage"])
            rows.append({
                "task_id": task.task_id,
                "workflow_id": task.workflow_id,
                "stage": stage,
                "method": method,
                "option": option.name,
                "replica": rid,
                "arrival_s": workflow_arrivals[task.workflow_id],
                "ready_s": ready_at,
                "dispatch_s": dispatch,
                "finish_s": finish,
                "jct_s": finish - workflow_arrivals[task.workflow_id] if stage == 3 else None,
                "queue_wait_s": dispatch - ready_at,
                "ttft_s": pair.uncached_tokens * replica_index[rid].prefill_s_per_token,
                "reused_tokens": pair.reused_tokens,
            })
            if stage == 3:
                completed += 1
            else:
                waiting[task.workflow_id] = (by_workflow[task.workflow_id][stage + 1], finish)
        admit()
        if completed == len(ordered):
            break
        free = {rid: max_running - len(busy) for rid, busy in active.items()}
        if waiting and any(slots > 0 for slots in free.values()):
            ready = []
            candidates = sorted(waiting.values(), key=lambda item: (item[1], item[0].task_id))
            for task, ready_at in candidates[: min(64, max(16, 2 * len(replicas)))]:
                age = max(0, int(now - ready_at))
                ready.append(replace(task, deferral_age=age, deferral_cost_s=task.deferral_cost_s + now - ready_at))
            snapshots = []
            for replica in replicas:
                rid = replica.replica_id
                residual = 0.0 if free[rid] else min(active[rid]) - now
                cached = {}
                for task in ready:
                    for option in task.feasible_options:
                        prompt_ids = tuple(option.metadata.get("prompt_ids", ()))
                        cached[f"{task.task_id}::{option.name}"] = cache[rid].match(prompt_ids)
                snapshots.append(replace(
                    replica,
                    queue_wait_s=residual,
                    service_budget_s=max(0.0, replica.service_budget_s - residual),
                    cached_prefix_tokens=cached,
                ))
            start = time.perf_counter()
            schedule = scheduler.schedule(method, ready, snapshots)
            scheduler_times_ms.append(1000 * (time.perf_counter() - start))
            admitted = 0
            ready_index = {task.task_id: task for task in ready}
            # Realize the selected schedule on finite execution slots without
            # repeatedly bypassing an older ready task.  Utility remains the
            # tie-breaker within an age class; this is the execution-side
            # starvation guard required by work-conserving completion.
            for pair in sorted(schedule.selected, key=lambda item: (
                    -ready_index[item.task_id].deferral_age,
                    -item.utility_s, item.finish_s)):
                rid = pair.replica_id
                if free[rid] <= 0:
                    continue
                task = ready_index[pair.task_id]
                option = next(option for option in task.feasible_options if option.name == pair.option_name)
                _, ready_at = waiting.pop(task.workflow_id)
                finish = now + pair.service_s
                active[rid].append(finish)
                heapq.heappush(events, (finish, event_id, rid, task, option, now, ready_at, pair))
                event_id += 1
                free[rid] -= 1
                admitted += 1
            if admitted == 0 and not events:
                raise RuntimeError(f"{method}: no schedulable task at {now}")
            if admitted and waiting and any(slots > 0 for slots in free.values()):
                continue
        if not events:
            raise RuntimeError("replay ended before all workflows completed")
        now = events[0][0]

    finals = [row for row in rows if row["stage"] == 3]
    jcts = sorted(row["jct_s"] for row in finals)
    if len(rows) != len(tasks) or len(finals) != len(ordered):
        raise RuntimeError("incomplete replay")
    return rows, {
        "tasks": len(rows),
        "workflows": len(finals),
        "mean_jct_s": statistics.mean(jcts),
        "p95_jct_s": jcts[math.ceil(0.95 * len(jcts)) - 1],
        "mean_ttft_s": statistics.mean(row["ttft_s"] for row in rows),
        "mean_scheduler_ms": statistics.mean(scheduler_times_ms),
        "scheduler_calls": len(scheduler_times_ms),
    }
