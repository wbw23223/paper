from __future__ import annotations

import threading
import time
import json
import hashlib
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor, as_completed

from .backends import GenerationRequest, create_backend
from .models import Replica, Result, Workflow
from .policies import decide


def run_real(workflows: list[Workflow], method: str, seed: int, backend_config: dict, quality_slack: float = 0.02) -> list[Result]:
    endpoints = backend_config["endpoints"]
    backends = [create_backend(
        backend_config["kind"], endpoint, backend_config.get("api_key", "EMPTY"),
        backend_config.get("timeout_s", 600), backend_config.get("retries", 2),
        chat_template_kwargs=backend_config.get("chat_template_kwargs"),
    ) for endpoint in endpoints]
    initial_states = backend_config.get("initial_replica_states", [])
    replicas = []
    for i in range(len(backends)):
        state = initial_states[i] if i < len(initial_states) else {}
        replicas.append(Replica(i, float(state.get("available_s", 0.0)), state.get("cached_option")))
    lock = threading.Lock()
    service_proxy = {"prefill_tokens_per_s": 5000.0, "decode_tokens_per_s": 50.0, "base_network_s": 0.0}
    started = time.perf_counter()
    background_threads: list[threading.Thread] = []

    def run_background(event: dict) -> None:
        target = started + float(event.get("at_s", 0.0))
        time.sleep(max(0.0, target - time.perf_counter()))
        replica_id = int(event["replica"])
        prompt = str(event.get("prompt", ""))
        if event.get("repeat"):
            prompt = (prompt + " ") * int(event["repeat"])
        max_tokens = int(event.get("max_tokens", 1))
        # Make the load visible to every policy before submitting it to the
        # real server.  The same deterministic proxy is used by the foreground
        # scheduler, while the request itself creates the real SGLang queue.
        estimated = float(event.get(
            "estimated_s", len(prompt.split()) / service_proxy["prefill_tokens_per_s"]
            + max_tokens / service_proxy["decode_tokens_per_s"],
        ))
        with lock:
            replicas[replica_id].available_s = max(
                replicas[replica_id].available_s, time.perf_counter() - started,
            ) + estimated
        request = GenerationRequest(
            prompt=prompt, model=backend_config["model"], max_tokens=max_tokens,
            temperature=0.0, top_p=1.0, seed=seed, stream=backend_config.get("stream", True),
        )
        try:
            backends[replica_id].generate(request)
        finally:
            finished = time.perf_counter() - started
            with lock:
                replicas[replica_id].available_s = max(finished, replicas[replica_id].available_s)

    background_load = backend_config.get("background_load", [])
    variants = backend_config.get("background_load_variants")
    if variants and workflows:
        digest = hashlib.sha256(f"{seed}:{workflows[0].workflow_id}".encode()).hexdigest()
        background_load = variants[int(digest[:16], 16) % len(variants)]
    for event in background_load:
        thread = threading.Thread(target=run_background, args=(event,), daemon=True)
        thread.start()
        background_threads.append(thread)

    def execute(workflow: Workflow) -> Result:
        interval = float(backend_config.get("foreground_interval_s", 0.0))
        index = workflow_index[workflow.workflow_id]
        target = started + float(backend_config.get("foreground_start_delay_s", 0.0)) + index * interval
        time.sleep(max(0.0, target - time.perf_counter()))
        decision_started = time.perf_counter()
        observed_loads = None
        if backend_config.get("online_load_cost_s") is not None:
            def read_load(endpoint: str) -> int:
                try:
                    with urlopen(endpoint.rstrip("/") + "/get_load", timeout=2) as response:
                        return int(json.loads(response.read())["load"])
                except Exception:
                    return 0
            with ThreadPoolExecutor(max_workers=len(endpoints)) as probe_pool:
                observed_loads = list(probe_pool.map(read_load, endpoints))
        with lock:
            if observed_loads is not None:
                now = time.perf_counter() - started
                unit = float(backend_config["online_load_cost_s"])
                for current, load in zip(replicas, observed_loads):
                    current.available_s = now + load * unit
            decision = decide(method, workflow, replicas, service_proxy, quality_slack)
            replica = decision.replica
            # Reserve using the cost proxy so simultaneous submissions spread.
            replica.available_s += (decision.option.prompt_tokens / 5000 + decision.option.decode_tokens / 50)
        scheduler_ms = (time.perf_counter() - decision_started) * 1000
        request = GenerationRequest(
            prompt=decision.option.prompt, model=backend_config["model"],
            max_tokens=backend_config.get("max_tokens", 384),
            temperature=backend_config.get("temperature", 0.0), top_p=backend_config.get("top_p", 1.0),
            seed=seed, stream=backend_config.get("stream", True),
            kv_hint={"enabled": True, "method": method, "task_id": workflow.workflow_id, "candidate_id": decision.option.name} if method in {"KVFlow", "DualMap", "CoFlow"} else None,
        )
        arrival = time.perf_counter() - started
        try:
            generated = backends[replica.replica_id].generate(request)
            finish = time.perf_counter() - started
            with lock:
                replica.cached_option = decision.option.name
                replica.available_s = max(replica.available_s, finish)
            return Result("real", workflow.dataset, method, seed, len(backends), backend_config.get("concurrency", 1), workflow.workflow_id, decision.option.name, replica.replica_id, arrival, arrival, finish, finish-arrival, generated.ttft_s if generated.ttft_s is not None else generated.latency_s, decision.option.predicted_quality, generated.cached_tokens or 0, scheduler_ms, generated.prompt_tokens, generated.completion_tokens, generated.cached_tokens, generated.latency_s, backend_config["kind"], generated.text)
        except Exception as exc:
            finish = time.perf_counter() - started
            return Result("real", workflow.dataset, method, seed, len(backends), backend_config.get("concurrency", 1), workflow.workflow_id, decision.option.name, replica.replica_id, arrival, arrival, finish, finish-arrival, finish-arrival, decision.option.predicted_quality, 0, scheduler_ms, backend=backend_config["kind"], error=repr(exc))

    results = []
    workflow_index = {workflow.workflow_id: index for index, workflow in enumerate(workflows)}
    with ThreadPoolExecutor(max_workers=backend_config.get("concurrency", 1)) as pool:
        futures = [pool.submit(execute, workflow) for workflow in workflows]
        for future in as_completed(futures):
            results.append(future.result())
    for thread in background_threads:
        thread.join()
    return sorted(results, key=lambda x: x.workflow_id)


def doctor(backend_config: dict) -> list[dict]:
    reports = []
    for endpoint in backend_config["endpoints"]:
        backend = create_backend(backend_config["kind"], endpoint, backend_config.get("api_key", "EMPTY"), backend_config.get("timeout_s", 600), backend_config.get("retries", 2), chat_template_kwargs=backend_config.get("chat_template_kwargs"))
        report = backend.health()
        report["endpoint"] = endpoint
        reports.append(report)
    return reports

