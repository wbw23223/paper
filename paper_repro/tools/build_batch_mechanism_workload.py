from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a controlled, seed-reproducible joint-scheduling mechanism workload")
    parser.add_argument("--output-menu", required=True, type=Path)
    parser.add_argument("--output-config", required=True, type=Path)
    parser.add_argument("--tasks", type=int, default=32)
    parser.add_argument("--replicas", type=int, default=8)
    parser.add_argument("--options", type=int, default=4)
    parser.add_argument("--prompt-tokens", type=int, default=800)
    parser.add_argument("--cache-skew", type=float, default=0.75, help="fraction of options attracted to hotspot replicas")
    parser.add_argument("--load", type=float, default=0.75, help="fraction of one-round replica capacity consumed")
    parser.add_argument("--seed", type=int, default=2401)
    args = parser.parse_args()
    if not 0 <= args.cache_skew <= 1 or not 0 < args.load <= 1:
        parser.error("cache-skew must be in [0,1] and load in (0,1]")
    rng = random.Random(args.seed)
    menu = []
    option_names = [f"option_{index}" for index in range(args.options)]
    for task_index in range(args.tasks):
        candidates = {}
        for option_index, name in enumerate(option_names):
            tokens = max(64, round(args.prompt_tokens * (0.8 + 0.4 * rng.random())))
            candidates[name] = {
                "prompt_text": f"Controlled task {task_index}, execution family {option_index}. " + "context " * tokens,
                "prompt_tokens": tokens,
                "predicted_decode_tokens": 32 + 16 * (option_index % 3),
                "predicted_quality": 1.0,
                "post_jct_s": 0.05 * (option_index % 2),
            }
        menu.append({
            "task_id": f"mechanism_{task_index:04d}",
            "workflow_id": f"workflow_{task_index:04d}",
            "dataset": "CONTROLLED-MECHANISM",
            "quality_target": 1.0,
            "reference_jct_s": 3.0,
            "deferral_cost_s": 0.1,
            "candidates": candidates,
        })

    hotspots = max(1, args.replicas // 4)
    replicas = []
    for replica_id in range(args.replicas):
        cache = {}
        for option_index, name in enumerate(option_names):
            attracted = option_index < round(args.options * args.cache_skew)
            home = option_index % hotspots if attracted else option_index % args.replicas
            cache[name] = args.prompt_tokens if replica_id == home else 0
        replicas.append({
            "queue_wait_s": 0.04 * (replica_id % 3),
            "service_budget_s": 1.0,
            "cached_prefix_tokens": cache,
        })
    config = {
        "workers": args.replicas,
        "service_budget_s": 1.0,
        "prefill_s_per_token": 0.0002,
        "admission_margin_s": 0.01,
        "scheduling_round_interval_s": 0.1,
        "offered_load": args.load,
        "cache_skew": args.cache_skew,
        "seed": args.seed,
        "replicas": replicas,
    }
    # Convert the requested offered load into a common per-replica admission budget.
    estimated_task_service = args.prompt_tokens * 0.0002 + 48 / 50
    budget = estimated_task_service * args.tasks / args.replicas / args.load
    for replica in config["replicas"]:
        replica["service_budget_s"] = budget

    args.output_menu.parent.mkdir(parents=True, exist_ok=True)
    args.output_menu.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in menu), encoding="utf-8")
    args.output_config.parent.mkdir(parents=True, exist_ok=True)
    args.output_config.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"tasks": args.tasks, "replicas": args.replicas, "options": args.options, "budget_s": budget}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
