from __future__ import annotations

import json
from pathlib import Path

from .models import BatchTask, ExecutionOption, ReplicaSnapshot


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_tasks(path: Path, quality_slack: float = 0.0) -> list[BatchTask]:
    tasks = []
    for index, row in enumerate(read_jsonl(path)):
        candidates = row.get("candidates", row.get("options"))
        if not candidates:
            raise ValueError(f"row {index} has no candidates/options")
        options = []
        items = candidates.items() if isinstance(candidates, dict) else ((item.get("name", f"option_{i}"), item) for i, item in enumerate(candidates))
        for name, item in items:
            options.append(ExecutionOption(
                name=str(name),
                prompt=str(item.get("prompt_text", item.get("prompt", ""))),
                prompt_tokens=int(item.get("prompt_tokens", 0)),
                decode_tokens=int(item.get("predicted_decode_tokens", item.get("decode_tokens", 32))),
                predicted_quality=float(item.get("predicted_quality", item.get("quality", 1.0))),
                post_jct_s=float(item.get("post_jct_s", item.get("predicted_post_jct_s", 0.0))),
                decode_time_s=float(item["decode_time_s"]) if item.get("decode_time_s") is not None else None,
                metadata={key: value for key, value in item.items() if key not in {"prompt_text", "prompt"}},
            ))
        best_quality = max(option.predicted_quality for option in options)
        target = float(row.get("quality_target", best_quality - quality_slack))
        reference = float(row.get("reference_jct_s", row.get("predicted_reference_jct_s", 1.0)))
        tasks.append(BatchTask(
            task_id=str(row.get("task_id", f"task_{index}")),
            workflow_id=str(row.get("workflow_id", row.get("task_id", f"workflow_{index}"))),
            dataset=str(row.get("source_dataset", row.get("dataset", "unknown"))),
            arrival_s=float(row.get("arrival_s", 0.0)),
            reference_jct_s=reference,
            deferral_cost_s=float(row.get("deferral_cost_s", 0.01)),
            options=tuple(options),
            quality_target=target,
            deferral_age=int(row.get("deferral_age", 0)),
            metadata={key: value for key, value in row.items() if key not in {"candidates", "options"}},
        ))
    return tasks


def load_replicas(config: dict) -> list[ReplicaSnapshot]:
    states = config.get("replicas", config.get("initial_replica_states", []))
    endpoints = config.get("endpoints", [])
    count = max(len(states), len(endpoints), int(config.get("workers", 0)))
    if count <= 0:
        raise ValueError("configuration must provide replicas, endpoints, or workers")
    replicas = []
    for replica_id in range(count):
        state = states[replica_id] if replica_id < len(states) else {}
        cached = dict(state.get("cached_prefix_tokens", {}))
        cached_option = state.get("cached_option")
        if cached_option and cached_option not in cached:
            cached[cached_option] = int(state.get("cached_tokens", config.get("default_cached_tokens", 0)))
        replicas.append(ReplicaSnapshot(
            replica_id=replica_id,
            queue_wait_s=float(state.get("queue_wait_s", state.get("available_s", 0.0))),
            service_budget_s=float(state.get("service_budget_s", config.get("service_budget_s", 1.0))),
            cached_prefix_tokens=cached,
            prefill_s_per_token=float(state.get("prefill_s_per_token", config.get("prefill_s_per_token", 0.0))),
            admission_margin_s=float(state.get("admission_margin_s", config.get("admission_margin_s", 0.0))),
            endpoint=endpoints[replica_id] if replica_id < len(endpoints) else None,
            metadata={key: value for key, value in state.items() if key not in {"cached_prefix_tokens"}},
        ))
    return replicas


def validate_formal_inputs(tasks: list[BatchTask], replicas: list[ReplicaSnapshot], config: dict) -> None:
    errors = []
    for task in tasks:
        source = task.metadata
        for field in ("quality_target", "reference_jct_s", "deferral_cost_s"):
            if field not in source:
                errors.append(f"task {task.task_id}: missing explicit {field}")
        for option in task.options:
            for field in ("post_jct_s", "decode_time_s"):
                if field not in option.metadata:
                    errors.append(f"task {task.task_id} option {option.name}: missing explicit {field}")
    if "service_budget_s" not in config and not all("service_budget_s" in replica.metadata for replica in replicas):
        errors.append("missing explicit per-replica or global service_budget_s")
    if not any(replica.cached_prefix_tokens for replica in replicas) and not config.get("allow_empty_cache_state", False):
        errors.append("all cached_prefix_tokens maps are empty")
    if errors:
        preview = "\n- ".join(errors[:20])
        suffix = f"\n... and {len(errors) - 20} more" if len(errors) > 20 else ""
        raise ValueError("formal batch input validation failed:\n- " + preview + suffix)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
