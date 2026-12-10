from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ExecutionOption:
    name: str
    prompt: str
    prompt_tokens: int
    decode_tokens: int
    predicted_quality: float
    post_jct_s: float = 0.0
    decode_time_s: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BatchTask:
    task_id: str
    workflow_id: str
    dataset: str
    arrival_s: float
    reference_jct_s: float
    deferral_cost_s: float
    options: tuple[ExecutionOption, ...]
    quality_target: float = 0.0
    deferral_age: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def feasible_options(self) -> tuple[ExecutionOption, ...]:
        return tuple(option for option in self.options if option.predicted_quality >= self.quality_target)


@dataclass(frozen=True)
class ReplicaSnapshot:
    replica_id: int
    queue_wait_s: float
    service_budget_s: float
    cached_prefix_tokens: dict[str, int] = field(default_factory=dict)
    prefill_s_per_token: float = 0.0
    admission_margin_s: float = 0.0
    endpoint: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Pair:
    task_id: str
    workflow_id: str
    option_name: str
    replica_id: int
    service_s: float
    finish_s: float
    value_s: float
    utility_s: float
    reused_tokens: int
    uncached_tokens: int
    prompt: str
    decode_tokens: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> tuple[str, str, int]:
        return self.task_id, self.option_name, self.replica_id


@dataclass
class Schedule:
    method: str
    selected: list[Pair]
    deferred_task_ids: list[str]
    predicted_utility_s: float
    replica_load_s: dict[int, float]
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def validate(self, tasks: list[BatchTask], replicas: list[ReplicaSnapshot], tolerance: float = 1e-8) -> None:
        task_ids = [pair.task_id for pair in self.selected]
        if len(task_ids) != len(set(task_ids)):
            raise ValueError("schedule selects a task more than once")
        known_tasks = {task.task_id for task in tasks}
        if not set(task_ids).issubset(known_tasks):
            raise ValueError("schedule contains an unknown task")
        budgets = {replica.replica_id: replica.service_budget_s for replica in replicas}
        loads: dict[int, float] = {}
        for pair in self.selected:
            loads[pair.replica_id] = loads.get(pair.replica_id, 0.0) + pair.service_s
        for replica_id, load in loads.items():
            if load > budgets[replica_id] + tolerance:
                raise ValueError(f"replica {replica_id} exceeds budget: {load} > {budgets[replica_id]}")
