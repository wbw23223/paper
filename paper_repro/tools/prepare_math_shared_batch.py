from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare a formal batch config from stable shared-prefix MATH profiles")
    parser.add_argument("--backend-config", required=True, type=Path)
    parser.add_argument("--feasible-menu", required=True, type=Path)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--prefixes", required=True, type=Path)
    parser.add_argument("--profile-summary", required=True, type=Path)
    parser.add_argument("--output-menu", required=True, type=Path)
    parser.add_argument("--output-config", required=True, type=Path)
    parser.add_argument("--service-budget-s", type=float, default=8.0)
    args = parser.parse_args()
    menu = rows(args.feasible_menu)
    profile = rows(args.profile)
    prefix_data = json.loads(args.prefixes.read_text(encoding="utf-8"))
    summary = json.loads(args.profile_summary.read_text(encoding="utf-8"))
    grouped = defaultdict(list)
    for sample in profile:
        grouped[(sample["task_id"], sample["candidate_id"])].append(sample)
    for task in menu:
        task["quality_target"] = 1.0
        task["deferral_cost_s"] = 0.1
        for family, option in task["candidates"].items():
            samples = [sample for sample in grouped[(task["task_id"], family)] if not sample.get("error")]
            option["prompt_tokens"] = round(statistics.median(int(sample["prompt_tokens"] or 0) for sample in samples))
            option["stable_quality_seeds"] = summary["seeds"]

    cfg = json.loads(args.backend_config.read_text(encoding="utf-8"))
    families = summary["families"]
    endpoints = cfg["endpoints"]
    replicas, prewarm = [], []
    for replica_id in range(len(endpoints)):
        family = families[replica_id % len(families)]
        replicas.append({
            "queue_wait_s": 0.0,
            "service_budget_s": args.service_budget_s,
            "cached_prefix_tokens": {family: int(summary["prefix_tokens"][family])},
        })
        prewarm.append(prefix_data["prefixes"][family])
    cfg.update({
        "replicas": replicas,
        "cache_prewarm_prompts": prewarm,
        "reset_cache_per_method": True,
        "service_budget_s": args.service_budget_s,
        "prefill_s_per_token": float(cfg.get("prefill_s_per_token", 0.0002)),
        "admission_margin_s": float(cfg.get("admission_margin_s", 0.01)),
        "scheduling_round_interval_s": 0.1,
        "max_tokens": 1024,
        "shared_prefix_metadata": {
            "families": families,
            "prefix_tokens": summary["prefix_tokens"],
            "quality_seeds": summary["seeds"],
            "demonstration_task_ids": prefix_data["demonstration_task_ids"],
            "evaluation_task_ids": [task["task_id"] for task in menu],
        },
    })
    args.output_menu.parent.mkdir(parents=True, exist_ok=True)
    args.output_menu.write_text("".join(json.dumps(task, ensure_ascii=False, sort_keys=True) + "\n" for task in menu), encoding="utf-8")
    args.output_config.parent.mkdir(parents=True, exist_ok=True)
    args.output_config.write_text(json.dumps(cfg, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"tasks": len(menu), "families": families, "replicas": len(replicas)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
