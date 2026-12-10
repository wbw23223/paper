from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from .cost import CostModel, evaluate_pairs
from .models import BatchTask, Pair, ReplicaSnapshot, Schedule


def _scipy():
    try:
        from scipy.optimize import linear_sum_assignment, linprog
    except ImportError as exc:
        raise RuntimeError(
            "COFLOW-Batch requires scipy (python -m pip install scipy). "
            "No silent greedy fallback is used for paper results."
        ) from exc
    return linprog, linear_sum_assignment


@dataclass(frozen=True)
class SlotEdge:
    task_id: str
    replica_id: int
    slot: int
    pair: Pair
    fraction: float


class BatchScheduler:
    def __init__(self, cost_model: CostModel | None = None):
        self.cost_model = cost_model or CostModel()

    def schedule(self, method: str, tasks: list[BatchTask], replicas: list[ReplicaSnapshot]) -> Schedule:
        if not tasks or not replicas:
            return Schedule(method, [], [task.task_id for task in tasks], 0.0, {})
        pairs = evaluate_pairs(tasks, replicas, self.cost_model)
        if not pairs:
            return Schedule(method, [], [task.task_id for task in tasks], 0.0, {}, {"candidate_pairs": 0})
        normalized = method.lower().replace("_", "-")
        if normalized in {"coflow", "coflow-batch", "joint-batch"}:
            result = self._coflow_batch(tasks, replicas, pairs)
        elif normalized in {"joint", "joint-greedy"}:
            result = self._greedy_joint(tasks, replicas, pairs)
        elif normalized in {"option-first", "sequential", "coflow-sequential"}:
            result = self._option_first(tasks, replicas, pairs)
        elif normalized in {"replica-first", "coflow-replica-first"}:
            result = self._replica_first(tasks, replicas, pairs)
        elif normalized in {"exact", "oracle"}:
            result = self._exact(tasks, replicas, pairs)
        else:
            raise ValueError(f"unknown batch scheduling method: {method}")
        result.validate(tasks, replicas)
        return result

    @staticmethod
    def _finish(method: str, tasks: list[BatchTask], selected: Iterable[Pair], diagnostics: dict | None = None) -> Schedule:
        chosen = list(selected)
        selected_ids = {pair.task_id for pair in chosen}
        loads: dict[int, float] = defaultdict(float)
        for pair in chosen:
            loads[pair.replica_id] += pair.service_s
        return Schedule(
            method=method,
            selected=chosen,
            deferred_task_ids=[task.task_id for task in tasks if task.task_id not in selected_ids],
            predicted_utility_s=sum(pair.utility_s for pair in chosen),
            replica_load_s=dict(loads),
            diagnostics=diagnostics or {},
        )

    @staticmethod
    def _fits(pair: Pair, loads: dict[int, float], budgets: dict[int, float]) -> bool:
        return loads.get(pair.replica_id, 0.0) + pair.service_s <= budgets[pair.replica_id] + 1e-12

    def _greedy_joint(self, tasks: list[BatchTask], replicas: list[ReplicaSnapshot], pairs: list[Pair]) -> Schedule:
        budgets = {r.replica_id: r.service_budget_s for r in replicas}
        loads: dict[int, float] = defaultdict(float)
        selected = []
        by_task = self._by_task(pairs)
        for task in sorted(tasks, key=lambda x: (-x.deferral_age, x.arrival_s, x.task_id)):
            candidates = [pair for pair in by_task.get(task.task_id, []) if self._fits(pair, loads, budgets)]
            if candidates:
                pair = max(candidates, key=lambda x: (x.utility_s, -x.finish_s, -x.service_s, -x.replica_id))
                if pair.utility_s >= 0:
                    selected.append(pair)
                    loads[pair.replica_id] += pair.service_s
        return self._finish("Joint-Greedy", tasks, selected)

    def _option_first(self, tasks: list[BatchTask], replicas: list[ReplicaSnapshot], pairs: list[Pair]) -> Schedule:
        budgets = {r.replica_id: r.service_budget_s for r in replicas}
        loads: dict[int, float] = defaultdict(float)
        selected = []
        by_task = self._by_task(pairs)
        for task in sorted(tasks, key=lambda x: (-x.deferral_age, x.arrival_s, x.task_id)):
            candidates = by_task.get(task.task_id, [])
            if not candidates:
                continue
            # Freeze the option before observing replica queue/cache state.
            # This is intentionally based only on option-intrinsic work and
            # continuation cost, matching the paper's sequential ablation.
            option = min(
                task.feasible_options,
                key=lambda item: (
                    item.post_jct_s
                    + item.prompt_tokens / self.cost_model.default_prefill_tokens_per_s
                    + (item.decode_time_s if item.decode_time_s is not None else item.decode_tokens / self.cost_model.default_decode_tokens_per_s),
                    item.name,
                ),
            ).name
            placements = [p for p in candidates if p.option_name == option and self._fits(p, loads, budgets)]
            if placements:
                pair = max(placements, key=lambda x: (x.utility_s, -x.finish_s, -x.replica_id))
                if pair.utility_s >= 0:
                    selected.append(pair)
                    loads[pair.replica_id] += pair.service_s
        return self._finish("Option-First", tasks, selected)

    def _replica_first(self, tasks: list[BatchTask], replicas: list[ReplicaSnapshot], pairs: list[Pair]) -> Schedule:
        budgets = {r.replica_id: r.service_budget_s for r in replicas}
        waits = {r.replica_id: r.queue_wait_s for r in replicas}
        loads: dict[int, float] = defaultdict(float)
        selected = []
        by_task = self._by_task(pairs)
        for task in sorted(tasks, key=lambda x: (-x.deferral_age, x.arrival_s, x.task_id)):
            candidates = by_task.get(task.task_id, [])
            replica_ids = sorted({p.replica_id for p in candidates if self._fits(p, loads, budgets)}, key=lambda rid: (waits[rid] + loads[rid], rid))
            if not replica_ids:
                continue
            replica_id = replica_ids[0]
            options = [p for p in candidates if p.replica_id == replica_id and self._fits(p, loads, budgets)]
            if options:
                pair = max(options, key=lambda x: (x.utility_s, -x.finish_s, x.option_name))
                if pair.utility_s >= 0:
                    selected.append(pair)
                    loads[pair.replica_id] += pair.service_s
        return self._finish("Replica-First", tasks, selected)

    def _coflow_batch(self, tasks: list[BatchTask], replicas: list[ReplicaSnapshot], pairs: list[Pair]) -> Schedule:
        fractions, lp_utility = self._linear_relaxation(tasks, replicas, pairs)
        edges = self._make_slots(replicas, pairs, fractions)
        matching = self._maximum_weight_matching(tasks, edges)
        head = [edge.pair for edge in matching if edge.slot == 0]
        tail = [edge.pair for edge in matching if edge.slot > 0]
        budgets = {r.replica_id: r.service_budget_s for r in replicas}
        head = self._capacity_filter(head, budgets)
        tail = self._capacity_filter(tail, budgets)
        selected = head if sum(p.utility_s for p in head) >= sum(p.utility_s for p in tail) else tail
        selected = self._work_conserving_completion(tasks, pairs, selected, budgets)
        return self._finish("COFLOW-Batch", tasks, selected, {
            "candidate_pairs": len(pairs),
            "positive_lp_pairs": sum(value > 1e-10 for value in fractions),
            "slots": len({(edge.replica_id, edge.slot) for edge in edges}),
            "matching_edges": len(matching),
            "lp_utility_s": lp_utility,
            "head_utility_s": sum(p.utility_s for p in head),
            "tail_utility_s": sum(p.utility_s for p in tail),
        })

    def _linear_relaxation(self, tasks: list[BatchTask], replicas: list[ReplicaSnapshot], pairs: list[Pair]) -> tuple[list[float], float]:
        linprog, _ = _scipy()
        task_index = {task.task_id: i for i, task in enumerate(tasks)}
        replica_index = {r.replica_id: i for i, r in enumerate(replicas)}
        rows = len(tasks) + len(replicas)
        a = [[0.0] * len(pairs) for _ in range(rows)]
        b = [1.0] * len(tasks) + [r.service_budget_s for r in replicas]
        for column, pair in enumerate(pairs):
            a[task_index[pair.task_id]][column] = 1.0
            a[len(tasks) + replica_index[pair.replica_id]][column] = pair.service_s
        solved = linprog(c=[-pair.utility_s for pair in pairs], A_ub=a, b_ub=b, bounds=[(0.0, 1.0)] * len(pairs), method="highs")
        if not solved.success:
            raise RuntimeError(f"COFLOW LP failed: {solved.message}")
        fractions = [float(value) for value in solved.x]
        return fractions, sum(pair.utility_s * value for pair, value in zip(pairs, fractions))

    @staticmethod
    def _make_slots(replicas: list[ReplicaSnapshot], pairs: list[Pair], fractions: list[float]) -> list[SlotEdge]:
        by_replica: dict[int, list[tuple[Pair, float]]] = defaultdict(list)
        for pair, fraction in zip(pairs, fractions):
            if fraction > 1e-10:
                by_replica[pair.replica_id].append((pair, fraction))
        edges = []
        for replica in replicas:
            cursor = 0.0
            ordered = sorted(by_replica.get(replica.replica_id, []), key=lambda item: (-item[0].service_s, item[0].task_id, item[0].option_name))
            for pair, fraction in ordered:
                remaining = fraction
                while remaining > 1e-10:
                    slot = int(cursor + 1e-10)
                    room = (slot + 1.0) - cursor
                    piece = min(remaining, room)
                    edges.append(SlotEdge(pair.task_id, replica.replica_id, slot, pair, piece))
                    cursor += piece
                    remaining -= piece
        return edges

    @staticmethod
    def _maximum_weight_matching(tasks: list[BatchTask], edges: list[SlotEdge]) -> list[SlotEdge]:
        _, linear_sum_assignment = _scipy()
        slots = sorted({(edge.replica_id, edge.slot) for edge in edges})
        if not slots:
            return []
        task_ids = [task.task_id for task in tasks]
        edge_map: dict[tuple[int, int], SlotEdge] = {}
        for edge in edges:
            key = (task_ids.index(edge.task_id), slots.index((edge.replica_id, edge.slot)))
            current = edge_map.get(key)
            if current is None or edge.pair.utility_s > current.pair.utility_s:
                edge_map[key] = edge
        # Dummy columns allow any task to remain unmatched at zero utility.
        width = len(slots) + len(task_ids)
        cost = [[0.0] * width for _ in task_ids]
        for (row, column), edge in edge_map.items():
            cost[row][column] = -max(0.0, edge.pair.utility_s)
        rows, columns = linear_sum_assignment(cost)
        return [edge_map[(int(row), int(column))] for row, column in zip(rows, columns) if (int(row), int(column)) in edge_map and edge_map[(int(row), int(column))].pair.utility_s >= 0]

    @staticmethod
    def _capacity_filter(pairs: list[Pair], budgets: dict[int, float]) -> list[Pair]:
        loads: dict[int, float] = defaultdict(float)
        selected = []
        for pair in sorted(pairs, key=lambda x: (-x.utility_s, x.service_s, x.task_id)):
            if loads[pair.replica_id] + pair.service_s <= budgets[pair.replica_id] + 1e-12:
                selected.append(pair)
                loads[pair.replica_id] += pair.service_s
        return selected

    def _work_conserving_completion(self, tasks: list[BatchTask], pairs: list[Pair], selected: list[Pair], budgets: dict[int, float]) -> list[Pair]:
        result = list(selected)
        used_tasks = {pair.task_id for pair in result}
        loads: dict[int, float] = defaultdict(float)
        for pair in result:
            loads[pair.replica_id] += pair.service_s
        by_task = self._by_task(pairs)
        for task in sorted(tasks, key=lambda x: (-x.deferral_age, x.arrival_s, x.task_id)):
            if task.task_id in used_tasks:
                continue
            feasible = [p for p in by_task.get(task.task_id, []) if p.utility_s >= 0 and self._fits(p, loads, budgets)]
            if feasible:
                pair = min(feasible, key=lambda x: (x.finish_s, x.service_s, -x.utility_s, x.replica_id))
                result.append(pair)
                used_tasks.add(pair.task_id)
                loads[pair.replica_id] += pair.service_s
        return result

    def _exact(self, tasks: list[BatchTask], replicas: list[ReplicaSnapshot], pairs: list[Pair]) -> Schedule:
        try:
            from scipy.optimize import Bounds, LinearConstraint, milp
            import numpy as np
        except (ImportError, AttributeError) as exc:
            raise RuntimeError("Exact oracle requires scipy.optimize.milp") from exc
        task_index = {task.task_id: i for i, task in enumerate(tasks)}
        replica_index = {r.replica_id: i for i, r in enumerate(replicas)}
        a = np.zeros((len(tasks) + len(replicas), len(pairs)))
        for column, pair in enumerate(pairs):
            a[task_index[pair.task_id], column] = 1.0
            a[len(tasks) + replica_index[pair.replica_id], column] = pair.service_s
        upper = np.array([1.0] * len(tasks) + [r.service_budget_s for r in replicas])
        result = milp(c=-np.array([p.utility_s for p in pairs]), integrality=np.ones(len(pairs)), bounds=Bounds(0, 1), constraints=LinearConstraint(a, 0, upper))
        if not result.success:
            raise RuntimeError(f"exact MILP failed: {result.message}")
        selected = [pair for pair, value in zip(pairs, result.x) if value > 0.5]
        return self._finish("Exact-Oracle", tasks, selected, {"objective_s": -float(result.fun)})

    @staticmethod
    def _by_task(pairs: list[Pair]) -> dict[str, list[Pair]]:
        grouped: dict[str, list[Pair]] = defaultdict(list)
        for pair in pairs:
            grouped[pair.task_id].append(pair)
        return grouped
