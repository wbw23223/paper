from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description="Build disjoint calibration/evaluation inputs for a small formal MATH batch pilot")
    parser.add_argument("--menu", required=True, type=Path)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--backend-config", required=True, type=Path)
    parser.add_argument("--output-menu", required=True, type=Path)
    parser.add_argument("--output-config", required=True, type=Path)
    parser.add_argument("--evaluation-tasks", type=int, default=8)
    parser.add_argument("--calibration-tasks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2501)
    parser.add_argument("--service-budget-s", type=float, default=8.0)
    parser.add_argument("--round-interval-s", type=float, default=0.1)
    args = parser.parse_args()

    menu = lines(args.menu)
    profiles = lines(args.profile)
    by_task = {row["task_id"]: row for row in menu}
    profiled_ids = sorted({row["task_id"] for row in profiles if row.get("correct") and not row.get("error") and row["task_id"] in by_task})
    required = args.calibration_tasks + args.evaluation_tasks
    if len(profiled_ids) < required:
        raise ValueError(f"need {required} fully profiled tasks, found {len(profiled_ids)}")
    # Stable hash-like split by seed without depending on input file order.
    import random
    random.Random(args.seed).shuffle(profiled_ids)
    calibration_ids = set(profiled_ids[:args.calibration_tasks])
    evaluation_ids = profiled_ids[args.calibration_tasks:required]

    decode_per_token: dict[str, list[float]] = defaultdict(list)
    reference_samples: dict[str, list[float]] = defaultdict(list)
    for row in profiles:
        if row["task_id"] not in calibration_ids or not row.get("correct") or row.get("error"):
            continue
        completion = max(1, int(row.get("completion_tokens") or 1))
        decode = max(0.001, float(row["jct_s"]) - float(row.get("ttft_s") or 0.0))
        decode_per_token[row["candidate_id"]].append(decode / completion)
        reference_samples[row["candidate_id"]].append(float(row["jct_s"]))
    rates = {name: statistics.median(values) for name, values in decode_per_token.items()}
    reference_option = "C2_stable_prefix"
    reference_jct = statistics.median(reference_samples.get(reference_option, [statistics.median(x for values in reference_samples.values() for x in values)]))

    evaluation = []
    profile_keys = {(row["task_id"], row["candidate_id"]) for row in profiles if row.get("correct") and not row.get("error")}
    for task_id in evaluation_ids:
        row = json.loads(json.dumps(by_task[task_id]))
        row.update({
            "workflow_id": task_id,
            "quality_target": 1.0,
            "reference_jct_s": reference_jct,
            "deferral_cost_s": args.round_interval_s,
            "calibration_split": "disjoint",
        })
        for name, option in row["candidates"].items():
            if (task_id, name) not in profile_keys:
                raise ValueError(f"evaluation option is not quality verified: {task_id}/{name}")
            option["predicted_quality"] = 1.0
            option["post_jct_s"] = 0.0
            option["decode_time_s"] = rates[name] * int(option["predicted_decode_tokens"])
        evaluation.append(row)

    config = json.loads(args.backend_config.read_text(encoding="utf-8"))
    endpoints = config["endpoints"]
    replicas = []
    prewarm = []
    for replica_id in range(len(endpoints)):
        task = evaluation[replica_id % len(evaluation)]
        option_names = sorted(task["candidates"])
        option_name = option_names[replica_id % len(option_names)]
        option = task["candidates"][option_name]
        cache_key = f"{task['task_id']}::{option_name}"
        replicas.append({
            "queue_wait_s": 0.0,
            "service_budget_s": args.service_budget_s,
            "cached_prefix_tokens": {cache_key: int(option["prompt_tokens"])},
        })
        prewarm.append(option["prompt_text"])
    config.update({
        "replicas": replicas,
        "service_budget_s": args.service_budget_s,
        "prefill_s_per_token": float(config.get("prefill_s_per_token", 0.0002)),
        "admission_margin_s": float(config.get("admission_margin_s", 0.01)),
        "scheduling_round_interval_s": args.round_interval_s,
        "reset_cache_per_method": True,
        "cache_prewarm_prompts": prewarm,
        "max_tokens": max(1024, 2 * max(int(option["predicted_decode_tokens"]) for task in evaluation for option in task["candidates"].values())),
        "pilot_metadata": {
            "calibration_task_ids": sorted(calibration_ids),
            "evaluation_task_ids": evaluation_ids,
            "decode_s_per_token_by_option": rates,
            "reference_option": reference_option,
            "reference_jct_s": reference_jct,
        },
    })
    args.output_menu.parent.mkdir(parents=True, exist_ok=True)
    args.output_menu.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in evaluation), encoding="utf-8")
    args.output_config.parent.mkdir(parents=True, exist_ok=True)
    args.output_config.write_text(json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(config["pilot_metadata"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
