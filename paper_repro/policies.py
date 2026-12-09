from __future__ import annotations

from dataclasses import dataclass
import hashlib

from .models import Option, Replica, Workflow


@dataclass(frozen=True)
class Decision:
    option: Option
    replica: Replica


def eligible(workflow: Workflow, slack: float) -> list[Option]:
    best = max(x.predicted_quality for x in workflow.options)
    return [x for x in workflow.options if x.predicted_quality >= best - slack]


def service_cost(option: Option, replica: Replica, service: dict, now: float, reuse_enabled: bool = True) -> tuple[float, float, int]:
    reuse = option.reuse_fraction if reuse_enabled and replica.cached_option == option.name else 0.0
    reused = round(option.prompt_tokens * reuse)
    calibrated = option.cached_service_s if reuse and option.cached_service_s is not None else option.uncached_service_s
    if calibrated is not None:
        prefill = calibrated
    else:
        prefill = (option.prompt_tokens - reused) / service["prefill_tokens_per_s"]
    decode = option.decode_tokens / service["decode_tokens_per_s"]
    wait = max(0.0, replica.available_s - now)
    return wait + prefill + decode + service["base_network_s"], prefill, reused


def decide(method: str, workflow: Workflow, replicas: list[Replica], service: dict, slack: float) -> Decision:
    opts = eligible(workflow, slack)
    if method == "Static":
        stable_hash = int(hashlib.sha256(workflow.workflow_id.encode()).hexdigest()[:16], 16)
        return Decision(next((x for x in opts if x.name == "C2"), opts[0]), replicas[stable_hash % len(replicas)])
    if method == "DyFlow":
        option = min(opts, key=lambda x: x.prompt_tokens + 4 * x.decode_tokens)
        return Decision(option, min(replicas, key=lambda r: (r.available_s, r.replica_id)))
    if method == "KVFlow":
        option = next((x for x in opts if x.name == "C2"), opts[0])
        replica = min(replicas, key=lambda r: (0 if r.cached_option == option.name else 1, r.available_s, r.replica_id))
        return Decision(option, replica)
    if method == "DualMap":
        option = next((x for x in opts if x.name == "C2"), opts[0])
        replica = min(replicas, key=lambda r: (service_cost(option, r, service, workflow.arrival_s)[0], r.replica_id))
        return Decision(option, replica)
    if method == "CoFlow-Sequential":
        option = min(opts, key=lambda x: x.prompt_tokens * (1 - x.reuse_fraction) + 4 * x.decode_tokens)
        replica = min(replicas, key=lambda r: (service_cost(option, r, service, workflow.arrival_s)[0], r.replica_id))
        return Decision(option, replica)
    if method == "CoFlow-Replica-First":
        replica = min(replicas, key=lambda r: (r.available_s, r.replica_id))
        option = min(opts, key=lambda o: (service_cost(o, replica, service, workflow.arrival_s)[0], o.name))
        return Decision(option, replica)
    if method == "CoFlow":
        pairs = ((service_cost(o, r, service, workflow.arrival_s)[0], o.name, r.replica_id, o, r) for o in opts for r in replicas)
        _, _, _, option, replica = min(pairs)
        return Decision(option, replica)
    raise ValueError(f"unknown method: {method}")

