from __future__ import annotations

import json
import statistics
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from urllib.request import urlopen

from paper_repro.backends import GenerationRequest, create_backend

from .models import BatchTask, Pair, ReplicaSnapshot
from .scheduler import BatchScheduler, _scipy


def _read_load(endpoint: str) -> int:
    try:
        with urlopen(endpoint.rstrip("/") + "/get_load", timeout=2) as response:
            return int(json.loads(response.read())["load"])
    except Exception:
        return 0


def _refresh_load(replicas: list[ReplicaSnapshot], load_cost_s: float) -> list[ReplicaSnapshot]:
    endpoints = [replica.endpoint for replica in replicas]
    with ThreadPoolExecutor(max_workers=len(replicas)) as pool:
        loads = list(pool.map(lambda endpoint: _read_load(endpoint) if endpoint else 0, endpoints))
    return [replace(replica, queue_wait_s=load * load_cost_s) for replica, load in zip(replicas, loads)]


def run_real_batches(
    tasks: list[BatchTask], replicas: list[ReplicaSnapshot], method: str, config: dict,
    batch_size: int, seed: int,
) -> tuple[list[dict], dict]:
    scheduler = BatchScheduler()
    if method.lower().replace("_", "-") in {"coflow", "offline-oracle"}:
        # Import and initialize native solver libraries before the online JCT
        # clock starts.  One-time process startup is reported separately from
        # per-round scheduler overhead in the paper protocol.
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
    if config.get("reset_cache_per_method", True):
        for backend in backends:
            backend.flush_cache()
    prewarm_prompts = config.get("cache_prewarm_prompts", [])
    for replica_id, prompt in enumerate(prewarm_prompts):
        if replica_id >= len(backends) or not prompt:
            continue
        backends[replica_id].generate(GenerationRequest(
            prompt=str(prompt), model=config["model"], max_tokens=1,
            temperature=0.0, top_p=1.0, seed=seed, stream=bool(config.get("stream", True)),
        ))

    # Background requests are deliberately unrelated to every candidate
    # prefix.  They create real backend contention; the scheduler observes it
    # only through the ordinary /get_load snapshot below.
    experiment_started = time.perf_counter()
    background_threads: list[threading.Thread] = []

    def run_background(event: dict) -> None:
        target = experiment_started + float(event.get("at_s", 0.0))
        time.sleep(max(0.0, target - time.perf_counter()))
        replica_id = int(event["replica"])
        prompt = str(event.get("prompt", ""))
        if event.get("repeat"):
            prompt = (prompt + " ") * int(event["repeat"])
        try:
            backends[replica_id].generate(GenerationRequest(
                prompt=prompt, model=config["model"], max_tokens=int(event.get("max_tokens", 1)),
                temperature=0.0, top_p=1.0, seed=seed, stream=bool(config.get("stream", True)),
            ))
        except Exception:
            # Background traffic must not make a foreground experiment fail.
            pass

    for event in config.get("background_load", []):
        thread = threading.Thread(target=run_background, args=(event,), daemon=True)
        thread.start()
        background_threads.append(thread)

    pending = list(tasks)
    rows = []
    round_index = 0
    consecutive_empty_rounds = 0
    while pending:
        ready, pending = pending[:batch_size], pending[batch_size:]
        current = _refresh_load(replicas, float(config.get("online_load_cost_s", 0.0)))
        scheduler_started = time.perf_counter()
        schedule = scheduler.schedule(method, ready, current)
        scheduler_ms = (time.perf_counter() - scheduler_started) * 1000
        pair_by_task = {pair.task_id: pair for pair in schedule.selected}
        task_by_id = {task.task_id: task for task in ready}

        def execute(pair: Pair) -> dict:
            request = GenerationRequest(
                prompt=pair.prompt,
                model=config["model"],
                # The profiled decode length is a cost estimate, not a hard
                # stopping condition.  Truncating at the estimate can remove
                # the final answer and violate the quality-feasible contract.
                max_tokens=int(config.get("max_tokens", max(128, pair.decode_tokens))),
                temperature=float(config.get("temperature", 0.0)),
                top_p=float(config.get("top_p", 1.0)),
                seed=seed + round_index,
                stream=bool(config.get("stream", True)),
                kv_hint={"enabled": True, "method": method, "task_id": pair.task_id, "candidate_id": pair.option_name},
            )
            request_started = time.perf_counter()
            try:
                result = backends[pair.replica_id].generate(request)
                error = None
            except Exception as exc:
                result = None
                error = repr(exc)
            request_elapsed = time.perf_counter() - request_started
            task = task_by_id[pair.task_id]
            workflow_elapsed = time.perf_counter() - experiment_started - task.arrival_s
            return {
                "round": round_index,
                "method": schedule.method,
                "task_id": pair.task_id,
                "workflow_id": pair.workflow_id,
                "dataset": task.dataset,
                "option": pair.option_name,
                "replica": pair.replica_id,
                "predicted_service_s": pair.service_s,
                "predicted_finish_s": pair.finish_s,
                "predicted_utility_s": pair.utility_s,
                "schedule_predicted_utility_s": schedule.predicted_utility_s,
                "schedule_diagnostics": schedule.diagnostics,
                "scheduler_ms": scheduler_ms,
                "jct_s": max(0.0, workflow_elapsed) + float(pair.metadata.get("post_jct_s", 0.0)),
                "request_latency_s": request_elapsed,
                "backend_latency_s": result.latency_s if result else None,
                "ttft_s": result.ttft_s if result else None,
                "prompt_tokens": result.prompt_tokens if result else None,
                "completion_tokens": result.completion_tokens if result else None,
                "cached_tokens": result.cached_tokens if result else None,
                "output_text": result.text if result else "",
                "error": error,
            }

        with ThreadPoolExecutor(max_workers=max(1, len(schedule.selected))) as pool:
            futures = [pool.submit(execute, pair) for pair in schedule.selected]
            rows.extend(future.result() for future in as_completed(futures))

        selected_ids = set(pair_by_task)
        for task in ready:
            if task.task_id not in selected_ids:
                pending.append(replace(task, deferral_age=task.deferral_age + 1, deferral_cost_s=task.deferral_cost_s * 2))
        if not schedule.selected:
            consecutive_empty_rounds += 1
            if consecutive_empty_rounds > 64:
                raise RuntimeError("batch scheduler made no progress for 64 rounds; check service budgets and utilities")
            time.sleep(float(config.get("scheduling_round_interval_s", 0.1)))
        else:
            consecutive_empty_rounds = 0
        # Materialized requests become future cache candidates on their chosen replicas.
        updated = []
        for replica in replicas:
            cache = dict(replica.cached_prefix_tokens)
            for pair in schedule.selected:
                if pair.replica_id == replica.replica_id:
                    task = task_by_id[pair.task_id]
                    option = next(item for item in task.options if item.name == pair.option_name)
                    cache[f"{pair.task_id}::{pair.option_name}"] = option.prompt_tokens
                    cache[pair.option_name] = max(cache.get(pair.option_name, 0), option.prompt_tokens)
            updated.append(replace(replica, cached_prefix_tokens=cache))
        replicas = updated
        round_index += 1

    valid = [row for row in rows if not row["error"]]
    if not valid:
        raise RuntimeError("all real requests failed")
    jcts = [row["jct_s"] for row in valid]
    report = {
        "method": method,
        "tasks": len(rows),
        "failures": len(rows) - len(valid),
        "rounds": round_index,
        "mean_jct_s": statistics.fmean(jcts),
        "p95_jct_s": sorted(jcts)[max(0, int(0.95 * len(jcts)) - 1)],
        "mean_ttft_s": statistics.fmean(row["ttft_s"] for row in valid if row["ttft_s"] is not None),
        "predicted_utility_s": sum(
            next(row["schedule_predicted_utility_s"] for row in valid if row["round"] == index)
            for index in sorted({row["round"] for row in valid})
        ),
        "background_events": len(background_threads),
    }
    for thread in background_threads:
        thread.join()
    return sorted(rows, key=lambda row: (row["round"], row["task_id"])), report
