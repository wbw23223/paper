from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict

from .models import BatchTask, ExecutionOption, Pair, ReplicaSnapshot


@dataclass(frozen=True)
class CostModel:
    default_prefill_tokens_per_s: float = 5000.0
    default_decode_tokens_per_s: float = 50.0

    def evaluate(self, task: BatchTask, option: ExecutionOption, replica: ReplicaSnapshot) -> Pair:
        cache_key = f"{task.task_id}::{option.name}"
        cached = replica.cached_prefix_tokens.get(cache_key, replica.cached_prefix_tokens.get(option.name, 0))
        reused = min(option.prompt_tokens, max(0, int(cached)))
        uncached = max(0, option.prompt_tokens - reused)
        prefill_rate = replica.prefill_s_per_token
        if prefill_rate <= 0:
            prefill_rate = 1.0 / self.default_prefill_tokens_per_s
        decode = option.decode_time_s
        if decode is None:
            decode = option.decode_tokens / self.default_decode_tokens_per_s
        service = uncached * prefill_rate + decode
        finish = replica.queue_wait_s + service + replica.admission_margin_s
        value = max(0.0, task.reference_jct_s - finish - option.post_jct_s)
        return Pair(
            task_id=task.task_id,
            workflow_id=task.workflow_id,
            option_name=option.name,
            replica_id=replica.replica_id,
            service_s=service,
            finish_s=finish,
            value_s=value,
            utility_s=value + task.deferral_cost_s,
            reused_tokens=reused,
            uncached_tokens=uncached,
            prompt=option.prompt,
            decode_tokens=option.decode_tokens,
            metadata={
                "predicted_quality": option.predicted_quality,
                "post_jct_s": option.post_jct_s,
                **option.metadata,
            },
        )


def evaluate_pairs(tasks: list[BatchTask], replicas: list[ReplicaSnapshot], model: CostModel) -> list[Pair]:
    pairs = []
    for task in tasks:
        options = task.feasible_options
        if not options:
            raise ValueError(f"task {task.task_id!r} has no quality-feasible option")
        for option in options:
            for replica in replicas:
                pair = model.evaluate(task, option, replica)
                if pair.service_s <= replica.service_budget_s:
                    pairs.append(pair)
    return prune_dominated(pairs)


def prune_dominated(pairs: list[Pair]) -> list[Pair]:
    """Apply Eq. 12 independently for every (task, replica)."""
    # Dominance is local to one task-replica group.  Comparing every pair
    # against the complete batch made this O((T O R)^2), even though each
    # pair only needs to be compared with the O options in its own group.
    grouped: dict[tuple[str, int], list[Pair]] = defaultdict(list)
    for pair in pairs:
        grouped[(pair.task_id, pair.replica_id)].append(pair)
    kept = []
    for pair in pairs:
        candidates = grouped[(pair.task_id, pair.replica_id)]
        dominated = any(
            other.key != pair.key
            and other.service_s <= pair.service_s
            and other.utility_s >= pair.utility_s
            and (other.service_s < pair.service_s or other.utility_s > pair.utility_s)
            for other in candidates
        )
        if not dominated:
            kept.append(pair)
    return kept
