from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build a MATH mechanism diagnostic with all profiled options and no quality filtering"
    )
    parser.add_argument("--candidate-menus", nargs="+", required=True, type=Path)
    parser.add_argument("--profiles", nargs="+", required=True, type=Path)
    parser.add_argument("--backend-config", required=True, type=Path)
    parser.add_argument("--prefixes", required=True, type=Path)
    parser.add_argument("--profile-summary", required=True, type=Path)
    parser.add_argument("--output-menu", required=True, type=Path)
    parser.add_argument("--output-config", required=True, type=Path)
    parser.add_argument("--tasks", type=int, default=32)
    parser.add_argument("--service-budget-s", type=float, default=11.0)
    parser.add_argument("--background-load", action="store_true",
                        help="inject reproducible unrelated real requests on two prefix families")
    args = parser.parse_args()
    if args.tasks <= 0 or args.service_budget_s <= 0:
        parser.error("--tasks and --service-budget-s must be positive")

    candidates = [task for path in args.candidate_menus for task in read_rows(path)][:args.tasks]
    if len(candidates) != args.tasks:
        raise ValueError(f"need {args.tasks} candidates, found {len(candidates)}")
    profiled = defaultdict(list)
    for profile_path in args.profiles:
        for sample in read_rows(profile_path):
            if not sample.get("error"):
                profiled[(sample["task_id"], sample["candidate_id"])].append(sample)

    for task in candidates:
        measured_latencies = []
        for family, option in task["candidates"].items():
            samples = profiled[(task["task_id"], family)]
            if not samples:
                raise ValueError(f"missing successful profile for {task['task_id']}/{family}")
            option["prompt_tokens"] = round(statistics.median(int(sample["prompt_tokens"] or 0) for sample in samples))
            option["predicted_decode_tokens"] = round(statistics.median(max(1, int(sample["completion_tokens"] or 1)) for sample in samples))
            option["decode_time_s"] = statistics.median(
                max(0.001, float(sample["jct_s"]) - float(sample["ttft_s"] or 0.0)) for sample in samples
            )
            # Deliberately bypass the quality constraint for this diagnostic.
            option["predicted_quality"] = 1.0
            option["quality_filter_bypassed"] = True
            measured_latencies.extend(float(sample["jct_s"]) for sample in samples)
        task["quality_target"] = 0.0
        task["quality_filter_bypassed"] = True
        task["reference_jct_s"] = statistics.median(measured_latencies)
        task["deferral_cost_s"] = 0.1

    prefix_data = json.loads(args.prefixes.read_text(encoding="utf-8"))
    summary = json.loads(args.profile_summary.read_text(encoding="utf-8"))
    backend = json.loads(args.backend_config.read_text(encoding="utf-8"))
    families, endpoints = list(summary["families"]), list(backend["endpoints"])
    replicas, prewarm = [], []
    for replica_id, _ in enumerate(endpoints):
        family = families[replica_id % len(families)]
        replicas.append({"queue_wait_s": 0.0, "service_budget_s": args.service_budget_s,
                         "cached_prefix_tokens": {family: int(summary["prefix_tokens"][family])}})
        prewarm.append(prefix_data["prefixes"][family])
    background_load = []
    if args.background_load:
        for replica_id, repeat in ((0, 1200), (1, 1800), (4, 1200), (5, 1800)):
            background_load.append({
                "at_s": 0.0, "replica": replica_id, "repeat": repeat, "max_tokens": 128,
                "prompt": "Process this unrelated background document and preserve all details.",
            })
    backend.update({
        "replicas": replicas, "cache_prewarm_prompts": prewarm, "reset_cache_per_method": True,
        "service_budget_s": args.service_budget_s,
        "prefill_s_per_token": float(backend.get("prefill_s_per_token", 0.0002)),
        "admission_margin_s": float(backend.get("admission_margin_s", 0.01)),
        "scheduling_round_interval_s": 0.05, "max_tokens": 1024,
        "background_load": background_load,
        "online_load_cost_s": 0.35 if background_load else 0.0,
        "mechanism_stress_test": {
            "purpose": "diagnostic only: quality constraint intentionally disabled; never use as a quality-preserving paper result",
            "selection_rule": "first candidate tasks in fixed candidate-menu order",
            "quality_filter_bypassed": True, "prefix_families": families,
            "service_budget_s": args.service_budget_s,
            "background_load": bool(background_load),
            "evaluation_task_ids": [task["task_id"] for task in candidates],
        },
    })
    write_rows(args.output_menu, candidates)
    args.output_config.parent.mkdir(parents=True, exist_ok=True)
    args.output_config.write_text(json.dumps(backend, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"tasks": len(candidates), "options_per_task": len(candidates[0]["candidates"]),
                      "quality_filter_bypassed": True, "service_budget_s": args.service_budget_s}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
