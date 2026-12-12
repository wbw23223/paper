from __future__ import annotations

import statistics
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
import math

from paper_repro.backends import GenerationRequest, create_backend

from .models import BatchTask, Pair, ReplicaSnapshot
from .scheduler import BatchScheduler, _scipy


def run_online_poisson(
    tasks: list[BatchTask], replicas: list[ReplicaSnapshot], method: str, config: dict, seed: int,
) -> tuple[list[dict], dict]:
    """Run a work-conserving online trace with one live request per replica.

    Every policy starts from the cache state declared by the experiment.  A
    completed foreground request exposes only its option's declared
    common-prefix tokens to later arrivals on that replica.
    """
    scheduler = BatchScheduler()
    if method.lower().replace("_", "-") == "coflow":
        _scipy()
    backends = [
        create_backend(
            config["kind"], replica.endpoint or "", config.get("api_key", "EMPTY"),
            config.get("timeout_s", 600), config.get("retries", 1),
            chat_template_kwargs=config.get("chat_template_kwargs"),
        )
        for replica in replicas
    ]
    for replica, backend in zip(replicas, backends):
        health = backend.health()
        if not health.get("ok"):
            raise RuntimeError(f"replica {replica.replica_id} is unhealthy: {health}")
        backend.flush_cache()

    prewarm_prompts = config.get("cache_prewarm_prompts", [])
    for replica, backend in zip(replicas, backends):
        prompt = prewarm_prompts[replica.replica_id] if replica.replica_id < len(prewarm_prompts) else None
        if prompt:
            backend.generate(GenerationRequest(
                prompt=prompt,
                model=config["model"],
                max_tokens=1,
                temperature=0.0,
                top_p=1.0,
                seed=seed,
                stream=False,
                kv_hint={"enabled": True, "method": method, "prewarm": True},
            ))

    logical_cache = {
        replica.replica_id: dict(replica.cached_prefix_tokens)
        for replica in replicas
    }
    replica_by_id = {replica.replica_id: replica for replica in replicas}
    waiting: list[BatchTask] = []
    ordered = sorted(tasks, key=lambda task: (task.arrival_s, task.task_id))
    next_arrival = 0
    free = set(replica_by_id)
    active: dict[Future, tuple[BatchTask, Pair, float, float]] = {}
    rows: list[dict] = []
    scheduler_total_ms = 0.0
    aging_promotions = 0
    starvation_guard_dispatches = 0
    started = time.perf_counter()

    def execute(pair: Pair, task: BatchTask, dispatch_s: float) -> dict:
        request_started = time.perf_counter()
        try:
            result = backends[pair.replica_id].generate(GenerationRequest(
                prompt=pair.prompt,
                model=config["model"],
                max_tokens=int(config.get("max_tokens", 512)),
                temperature=float(config.get("temperature", 0.0)),
                top_p=float(config.get("top_p", 1.0)),
                seed=seed,
                stream=bool(config.get("stream", True)),
                kv_hint={"enabled": True, "method": method, "task_id": task.task_id, "candidate_id": pair.option_name},
            ))
            error = None
        except Exception as exc:
            result = None
            error = repr(exc)
        finished_s = time.perf_counter() - started
        return {
            "method": method, "task_id": task.task_id, "workflow_id": task.workflow_id,
            "dataset": task.dataset, "arrival_s": task.arrival_s, "dispatch_s": dispatch_s,
            "finish_s": finished_s, "jct_s": finished_s - task.arrival_s,
            "option": pair.option_name, "replica": pair.replica_id,
            "predicted_service_s": pair.service_s, "predicted_finish_s": pair.finish_s,
            "request_latency_s": time.perf_counter() - request_started,
            "backend_latency_s": result.latency_s if result else None,
            "ttft_s": result.ttft_s if result else None,
            "prompt_tokens": result.prompt_tokens if result else None,
            "completion_tokens": result.completion_tokens if result else None,
            "cached_tokens": result.cached_tokens if result else None,
            "output_text": result.text if result else "", "error": error,
        }

    with ThreadPoolExecutor(max_workers=len(replicas)) as pool:
        while next_arrival < len(ordered) or waiting or active:
            now = time.perf_counter() - started
            while next_arrival < len(ordered) and ordered[next_arrival].arrival_s <= now:
                waiting.append(ordered[next_arrival])
                next_arrival += 1

            completed = [future for future in active if future.done()]
            for future in completed:
                task, pair, _, scheduler_ms = active.pop(future)
                row = future.result()
                row["scheduler_ms"] = scheduler_ms
                rows.append(row)
                free.add(pair.replica_id)
                if not row["error"]:
                    option = next(option for option in task.options if option.name == pair.option_name)
                    prefix_tokens = int(option.metadata.get("cache_prefix_tokens", 0))
                    if prefix_tokens > 0:
                        logical_cache[pair.replica_id][pair.option_name] = prefix_tokens

            if waiting and free:
                normalized_method = method.lower().replace("_", "-")
                scheduling_tasks = waiting
                if normalized_method == "coflow":
                    aging_rate = float(config.get("online_aging_utility_s_per_wait_s", 0.0))
                    max_wait_s = float(config.get("online_max_wait_s", 0.0))
                    aged = []
                    for task in waiting:
                        waited_s = max(0.0, now - task.arrival_s)
                        if waited_s > 0.0 and aging_rate > 0.0:
                            aging_promotions += 1
                        aged.append(replace(
                            task,
                            deferral_cost_s=task.deferral_cost_s + aging_rate * waited_s,
                            deferral_age=max(task.deferral_age, int(math.floor(waited_s))),
                            metadata={**task.metadata, "online_wait_s": waited_s},
                        ))
                    if max_wait_s > 0.0:
                        overdue = sorted(
                            (task for task in aged if task.metadata["online_wait_s"] >= max_wait_s),
                            key=lambda task: (-task.metadata["online_wait_s"], task.arrival_s, task.task_id),
                        )
                        if overdue:
                            scheduling_tasks = overdue[:len(free)]
                            starvation_guard_dispatches += len(scheduling_tasks)
                        else:
                            scheduling_tasks = aged
                    else:
                        scheduling_tasks = aged
                snapshots = [
                    replace(replica_by_id[replica_id], queue_wait_s=0.0,
                            cached_prefix_tokens=dict(logical_cache[replica_id]))
                    for replica_id in sorted(free)
                ]
                schedule_started = time.perf_counter()
                schedule = scheduler.schedule(method, scheduling_tasks, snapshots)
                scheduler_ms = (time.perf_counter() - schedule_started) * 1000.0
                scheduler_total_ms += scheduler_ms
                # The online runner exposes one capacity slot per free replica.
                chosen: list[Pair] = []
                used_replicas = set()
                for pair in sorted(schedule.selected, key=lambda item: (-item.utility_s, item.finish_s, item.task_id)):
                    if pair.replica_id not in used_replicas:
                        chosen.append(pair)
                        used_replicas.add(pair.replica_id)
                chosen_ids = {pair.task_id for pair in chosen}
                task_by_id = {task.task_id: task for task in waiting}
                waiting = [task for task in waiting if task.task_id not in chosen_ids]
                dispatch_s = time.perf_counter() - started
                for pair in chosen:
                    free.remove(pair.replica_id)
                    task = task_by_id[pair.task_id]
                    future = pool.submit(execute, pair, task, dispatch_s)
                    active[future] = (task, pair, dispatch_s, scheduler_ms)

            if next_arrival < len(ordered):
                until_arrival = max(0.0, ordered[next_arrival].arrival_s - (time.perf_counter() - started))
                time.sleep(min(0.01, until_arrival) if until_arrival > 0 else 0.001)
            elif active:
                time.sleep(0.005)
            elif waiting and not active:
                raise RuntimeError("online scheduler made no progress")

    valid = [row for row in rows if not row["error"]]
    if not valid:
        raise RuntimeError("all online requests failed")
    jcts = [row["jct_s"] for row in valid]
    return sorted(rows, key=lambda row: row["task_id"]), {
        "method": method, "tasks": len(rows), "failures": len(rows) - len(valid),
        "mean_jct_s": statistics.fmean(jcts),
        "p95_jct_s": sorted(jcts)[max(0, int(0.95 * len(jcts)) - 1)],
        "mean_ttft_s": statistics.fmean(row["ttft_s"] for row in valid if row["ttft_s"] is not None),
        "scheduler_total_ms": scheduler_total_ms,
        "aging_promotions": aging_promotions,
        "starvation_guard_dispatches": starvation_guard_dispatches,
        "duration_s": max(row["finish_s"] for row in valid),
        "throughput_rps": len(valid) / max(row["finish_s"] for row in valid),
    }
