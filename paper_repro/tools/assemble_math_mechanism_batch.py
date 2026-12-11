from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Assemble a pre-registered MATH joint-scheduling mechanism workload from quality-only profiles"
    )
    parser.add_argument("--feasible-menus", nargs="+", required=True, type=Path)
    parser.add_argument("--backend-config", required=True, type=Path)
    parser.add_argument("--prefixes", required=True, type=Path)
    parser.add_argument("--profile-summary", required=True, type=Path)
    parser.add_argument("--output-menu", required=True, type=Path)
    parser.add_argument("--output-config", required=True, type=Path)
    parser.add_argument("--tasks", type=int, default=32)
    parser.add_argument("--service-budget-s", type=float, default=11.0)
    args = parser.parse_args()
    if args.tasks <= 0 or args.service_budget_s <= 0:
        parser.error("--tasks and --service-budget-s must be positive")

    # Menus are generated from disjoint fixed slices using the same seed and
    # quality protocol. Selection is only stable-menu order: no policy result,
    # utility, JCT, or oracle value is read here.
    selected: list[dict] = []
    seen: set[str] = set()
    for path in args.feasible_menus:
        for task in read_rows(path):
            task_id = str(task["task_id"])
            if task_id in seen:
                raise ValueError(f"duplicate task in feasible menus: {task_id}")
            seen.add(task_id)
            if len(selected) < args.tasks:
                selected.append(task)
    if len(selected) < args.tasks:
        raise ValueError(f"need {args.tasks} stable tasks, found {len(selected)}")

    prefix_data = json.loads(args.prefixes.read_text(encoding="utf-8"))
    summary = json.loads(args.profile_summary.read_text(encoding="utf-8"))
    backend = json.loads(args.backend_config.read_text(encoding="utf-8"))
    families = list(summary["families"])
    endpoints = list(backend["endpoints"])
    if len(endpoints) % len(families) != 0:
        raise ValueError("replica count must be divisible by the prefix-family count")

    for task in selected:
        task["quality_target"] = 1.0
        task["deferral_cost_s"] = 0.1
        for option in task["candidates"].values():
            option["stable_quality_seeds"] = summary["seeds"]

    replicas, prewarm = [], []
    for replica_id, _ in enumerate(endpoints):
        family = families[replica_id % len(families)]
        replicas.append({
            "queue_wait_s": 0.0,
            "service_budget_s": args.service_budget_s,
            "cached_prefix_tokens": {family: int(summary["prefix_tokens"][family])},
        })
        prewarm.append(prefix_data["prefixes"][family])

    backend.update({
        "replicas": replicas,
        "cache_prewarm_prompts": prewarm,
        "reset_cache_per_method": True,
        "service_budget_s": args.service_budget_s,
        "prefill_s_per_token": float(backend.get("prefill_s_per_token", 0.0002)),
        "admission_margin_s": float(backend.get("admission_margin_s", 0.01)),
        "scheduling_round_interval_s": 0.05,
        "max_tokens": 1024,
        "mechanism_stress_test": {
            "purpose": "development-only joint-option-replica mechanism test; not a natural-workload headline result",
            "selection_rule": "first quality-stable tasks in fixed candidate-slice order",
            "quality_seeds": summary["seeds"],
            "prefix_families": families,
            "replicas_per_family": len(endpoints) // len(families),
            "service_budget_s": args.service_budget_s,
            "demonstration_task_ids": prefix_data["demonstration_task_ids"],
            "evaluation_task_ids": [task["task_id"] for task in selected],
        },
    })
    write_rows(args.output_menu, selected)
    args.output_config.parent.mkdir(parents=True, exist_ok=True)
    args.output_config.write_text(json.dumps(backend, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "tasks": len(selected), "families": families, "replicas": len(replicas),
        "service_budget_s": args.service_budget_s,
        "selection_rule": "quality-stable input order",
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
