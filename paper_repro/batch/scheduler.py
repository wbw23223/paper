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
            "COFLOW requires scipy (python -m pip install scipy). "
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
        self._dyflow_rr_cursor = 0

    def schedule(self, method: str, tasks: list[BatchTask], replicas: list[ReplicaSnapshot]) -> Schedule:
        if not tasks or not replicas:
            return Schedule(method, [], [task.task_id for task in tasks], 0.0, {})
        normalized = method.lower().replace("_", "-")
        if normalized in ("option-first", "static", "dyflow", "kvflow", "dualmap"):
            # Its option is fixed before replica placement.  Pruning a
            # dominated option using replica state can remove that fixed
            # option from every replica and permanently defer the task.
            pairs = [
                pair for task in tasks for option in task.feasible_options for replica in replicas
                if (pair := self.cost_model.evaluate(task, option, replica)).service_s <= replica.service_budget_s
            ]
        else:
            pairs = evaluate_pairs(tasks, replicas, self.cost_model)
        if not pairs:
            return Schedule(method, [], [task.task_id for task in tasks], 0.0, {}, {"candidate_pairs": 0})
        if normalized in ("coflow", "coflow-origin", "coflow-pub"):
            result = self._coflow_batch(
                tasks, replicas, pairs, work_conserving=True)
        elif normalized == "option-first":
            result = self._option_first(tasks, replicas, pairs)
        elif normalized == "replica-first":
            result = self._replica_first(tasks, replicas, pairs)
        elif normalized in ("static", "dyflow", "kvflow", "dualmap"):
            result = self._figure3_baseline(method, tasks, replicas, pairs, normalized)
        elif normalized == "offline-oracle":
            result = self._offline_oracle(tasks, replicas, pairs)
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

    def _figure3_baseline(self, method: str, tasks: list[BatchTask],
                          replicas: list[ReplicaSnapshot], pairs: list[Pair], mode: str) -> Schedule:
        budgets = {r.replica_id: r.service_budget_s for r in replicas}
        waits = {r.replica_id: r.queue_wait_s for r in replicas}
        loads: dict[int, float] = defaultdict(float)
        by_task = self._by_task(pairs)
        selected = []
        replica_ids = sorted(budgets)
        for task in sorted(tasks, key=lambda x: (-x.deferral_age, x.arrival_s, x.task_id)):
            candidates = [p for p in by_task.get(task.task_id, []) if self._fits(p, loads, budgets)]
            if mode == "static":
                fixed = replica_ids[sum(task.workflow_id.encode()) % len(replica_ids)]
                candidates = [p for p in candidates if p.replica_id == fixed and p.option_name == "C2_stable_prefix"]
            elif mode == "dyflow":
                # Table II freezes the workflow to C2. DyFlow therefore forms
                # the same request as every other method and uses a serving
                # oblivious round-robin dispatcher. In particular, it must not
                # inspect live replica queues, KV reuse, or pair finish times.
                target = replica_ids[self._dyflow_rr_cursor % len(replica_ids)]
                candidates = [
                    p for p in candidates
                    if p.replica_id == target and p.option_name == "C2_stable_prefix"
                ]
            else:
                candidates = [p for p in candidates if p.option_name == "C2_stable_prefix"]
            if not candidates:
                continue
            if mode == "static":
                pair = min(candidates, key=lambda p: p.finish_s)
            elif mode == "dyflow":
                pair = candidates[0]
                self._dyflow_rr_cursor += 1
            elif mode == "kvflow":
                pair = max(candidates, key=lambda p: (p.reused_tokens, -p.finish_s))
            elif mode == "dualmap":
                from .dualmap_official_adapter import choose
                pair = choose(task, candidates, replicas, loads)
                if pair is None:
                    continue
            else:
                pair = min(candidates, key=lambda p: (
                    waits[p.replica_id] + loads[p.replica_id] + p.service_s
                    - 0.5 * p.reused_tokens / self.cost_model.default_prefill_tokens_per_s, p.finish_s))
            if pair.utility_s >= 0:
                selected.append(pair)
                loads[pair.replica_id] += pair.service_s
        return self._finish(method, tasks, selected, {"baseline_adapter": mode})
    def _coflow_batch(self, tasks: list[BatchTask], replicas: list[ReplicaSnapshot],
                      pairs: list[Pair], work_conserving: bool = True) -> Schedule:
        fractions, lp_utility, capacity_prices = self._linear_relaxation(tasks, replicas, pairs)
        edges = self._make_slots(replicas, pairs, fractions)
        matching = self._maximum_weight_matching(tasks, edges)
        head = [edge.pair for edge in matching if edge.slot == 0]
        tail = [edge.pair for edge in matching if edge.slot > 0]
        budgets = {r.replica_id: r.service_budget_s for r in replicas}
        # Algorithm 1 and the proof of Theorem 1 make both partitions
        # feasible by construction.  Do not silently filter either set: that
        # would implement a different rounding algorithm and could hide a
        # broken slot construction.
        self._assert_capacity_feasible(head, budgets, "head")
        self._assert_capacity_feasible(tail, budgets, "tail")
        if work_conserving:
            # Complete both feasible rounding partitions before comparing them.
            # Comparing the bare partitions first can discard the partition that
            # admits the higher-utility work-conserving completion.
            completed_head = self._joint_local_repair(
                tasks, pairs,
                self._work_conserving_completion(tasks, pairs, head, budgets), budgets)
            completed_tail = self._joint_local_repair(
                tasks, pairs,
                self._work_conserving_completion(tasks, pairs, tail, budgets), budgets)
            selected = max((completed_head, completed_tail),
                           key=lambda chosen: sum(p.utility_s for p in chosen))
        else:
            selected = head if sum(p.utility_s for p in head) >= sum(p.utility_s for p in tail) else tail
        label = "COFLOW"
        return self._finish(label, tasks, selected, {
            "candidate_pairs": len(pairs),
            "positive_lp_pairs": sum(value > 1e-10 for value in fractions),
            "slots": len({(edge.replica_id, edge.slot) for edge in edges}),
            "matching_edges": len(matching),
            "lp_utility_s": lp_utility,
            "capacity_prices": capacity_prices,
            "head_utility_s": sum(p.utility_s for p in head),
            "tail_utility_s": sum(p.utility_s for p in tail),
            "work_conserving_completion": work_conserving,
        })

    def _linear_relaxation(self, tasks: list[BatchTask], replicas: list[ReplicaSnapshot], pairs: list[Pair]) -> tuple[list[float], float, dict[int, float]]:
        linprog, _ = _scipy()
        from scipy.sparse import coo_matrix
        task_index = {task.task_id: i for i, task in enumerate(tasks)}
        replica_index = {r.replica_id: i for i, r in enumerate(replicas)}
        rows = len(tasks) + len(replicas)
        row_indices = []
        column_indices = []
        values = []
        b = [1.0] * len(tasks) + [r.service_budget_s for r in replicas]
        for column, pair in enumerate(pairs):
            row_indices.extend((task_index[pair.task_id], len(tasks) + replica_index[pair.replica_id]))
            column_indices.extend((column, column))
            values.extend((1.0, pair.service_s))
        a = coo_matrix((values, (row_indices, column_indices)), shape=(rows, len(pairs))).tocsr()
        import numpy as np
        from scipy.sparse import diags
        utility_scale = max(1.0, max(abs(pair.utility_s) for pair in pairs))
        row_scale = np.array([1.0] * len(tasks) +
                             [1.0 / max(1.0, r.service_budget_s) for r in replicas])
        scaled_a = diags(row_scale) @ a
        scaled_b = np.asarray(b) * row_scale
        objective = [-pair.utility_s for pair in pairs]
        bounds = [(0.0, 1.0)] * len(pairs)
        attempts = (
            ("highs", a, b, objective, None, 1.0, np.ones(rows)),
            ("highs-ds", scaled_a, scaled_b,
             [value / utility_scale for value in objective], None,
             utility_scale, row_scale),
            ("highs-ipm", scaled_a, scaled_b,
             [value / utility_scale for value in objective], None,
             utility_scale, row_scale),
            ("highs-ipm", scaled_a, scaled_b,
             [value / utility_scale for value in objective], {"presolve": False},
             utility_scale, row_scale),
        )
        failures = []
        for method, matrix, rhs, cost, options, dual_scale, constraint_scale in attempts:
            solved = linprog(c=cost, A_ub=matrix, b_ub=rhs,
                             bounds=bounds, method=method, options=options)
            if not solved.success:
                failures.append(f"{method}: {solved.message}")
                continue
            candidate = np.asarray(solved.x, dtype=float)
            residual = a @ candidate - np.asarray(b)
            if (not np.all(np.isfinite(candidate)) or
                np.min(candidate) < -1e-7 or np.max(candidate) > 1.0 + 1e-7 or
                np.max(residual / np.maximum(1.0, np.abs(b))) > 1e-7):
                failures.append(f"{method}: invalid primal solution")
                continue
            fractions = candidate.tolist()
            marginals = np.asarray(solved.ineqlin.marginals) * dual_scale * constraint_scale
            capacity_prices = {
                replica.replica_id: max(0.0, -float(marginals[len(tasks) + index]))
                for index, replica in enumerate(replicas)
            }
            break
        else:
            raise RuntimeError("COFLOW LP failed after numerical solver retries: " +
                               "; ".join(failures))
        return (
            fractions,
            sum(pair.utility_s * value for pair, value in zip(pairs, fractions)),
            capacity_prices,
        )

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
        task_index = {task_id: index for index, task_id in enumerate(task_ids)}
        slot_index = {slot: index for index, slot in enumerate(slots)}
        edge_map: dict[tuple[int, int], SlotEdge] = {}
        for edge in edges:
            key = (task_index[edge.task_id], slot_index[(edge.replica_id, edge.slot)])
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
    def _assert_capacity_feasible(pairs: list[Pair], budgets: dict[int, float], partition: str) -> None:
        loads: dict[int, float] = defaultdict(float)
        for pair in pairs:
            loads[pair.replica_id] += pair.service_s
        violations = {
            replica_id: load for replica_id, load in loads.items()
            if load > budgets[replica_id] + 1e-9
        }
        if violations:
            raise RuntimeError(f"COFLOW {partition} partition violates capacity: {violations}")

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
                pair = max(feasible, key=lambda x: (x.utility_s, -x.finish_s, -x.service_s, -x.replica_id))
                result.append(pair)
                used_tasks.add(pair.task_id)
                loads[pair.replica_id] += pair.service_s
        return result

    def _joint_local_repair(self, tasks: list[BatchTask], pairs: list[Pair],
                            selected: list[Pair], budgets: dict[int, float]) -> list[Pair]:
        """Improve a rounded assignment with feasible P1-utility moves."""
        chosen = {pair.task_id: pair for pair in selected}
        loads: dict[int, float] = defaultdict(float)
        for pair in chosen.values():
            loads[pair.replica_id] += pair.service_s
        by_task = self._by_task(pairs)
        for _ in range(max(1, 4 * len(tasks))):
            best = None
            best_delta = 1e-10
            for task in tasks:
                current = chosen.get(task.task_id)
                for pair in by_task.get(task.task_id, []):
                    trial_load = loads.get(pair.replica_id, 0.0) + pair.service_s
                    if current is not None and current.replica_id == pair.replica_id:
                        trial_load -= current.service_s
                    if trial_load <= budgets[pair.replica_id] + 1e-12:
                        delta = pair.utility_s - (current.utility_s if current else 0.0)
                        if delta > best_delta:
                            best_delta = delta
                            best = (current.task_id if current else None, pair)
            deferred = [task for task in tasks if task.task_id not in chosen]
            for task in deferred:
                for pair in by_task.get(task.task_id, []):
                    for removed in list(chosen.values()):
                        trial_load = loads.get(pair.replica_id, 0.0) + pair.service_s
                        if removed.replica_id == pair.replica_id:
                            trial_load -= removed.service_s
                        if trial_load <= budgets[pair.replica_id] + 1e-12:
                            delta = pair.utility_s - removed.utility_s
                            if delta > best_delta:
                                best_delta = delta
                                best = (removed.task_id, pair)
            if best is None:
                break
            removed_id, added = best
            if removed_id is not None and removed_id in chosen:
                old = chosen.pop(removed_id)
                loads[old.replica_id] -= old.service_s
            chosen[added.task_id] = added
            loads[added.replica_id] += added.service_s
        return list(chosen.values())

    def _offline_oracle(self, tasks: list[BatchTask], replicas: list[ReplicaSnapshot], pairs: list[Pair]) -> Schedule:
        try:
            from scipy.optimize import Bounds, LinearConstraint, milp
            import numpy as np
        except (ImportError, AttributeError) as exc:
            raise RuntimeError("Offline-Oracle requires scipy.optimize.milp") from exc
        task_index = {task.task_id: i for i, task in enumerate(tasks)}
        replica_index = {r.replica_id: i for i, r in enumerate(replicas)}
        a = np.zeros((len(tasks) + len(replicas), len(pairs)))
        for column, pair in enumerate(pairs):
            a[task_index[pair.task_id], column] = 1.0
            a[len(tasks) + replica_index[pair.replica_id], column] = pair.service_s
        upper = np.array([1.0] * len(tasks) + [r.service_budget_s for r in replicas])
        result = milp(c=-np.array([p.utility_s for p in pairs]), integrality=np.ones(len(pairs)), bounds=Bounds(0, 1), constraints=LinearConstraint(a, 0, upper))
        if not result.success:
            raise RuntimeError(f"Offline-Oracle MILP failed: {result.message}")
        selected = [pair for pair, value in zip(pairs, result.x) if value > 0.5]
        return self._finish("Offline-Oracle", tasks, selected, {
            "objective_s": -float(result.fun),
            "candidate_pairs": len(pairs),
            "scope": "exact optimum of the paper's per-round predicted-utility problem P1",
        })

    @staticmethod
    def _by_task(pairs: list[Pair]) -> dict[str, list[Pair]]:
        grouped: dict[str, list[Pair]] = defaultdict(list)
        for pair in pairs:
            grouped[pair.task_id].append(pair)
        return grouped
