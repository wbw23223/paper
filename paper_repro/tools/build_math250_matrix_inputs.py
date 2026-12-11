from __future__ import annotations

import argparse
import json
from pathlib import Path


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def prefix(prompt: str, name: str) -> str:
    if name == "C2_stable_prefix" and "\n\nProblem:\n" in prompt:
        return prompt.split("\n\nProblem:\n", 1)[0]
    # The other natural MATH option families have only a short instruction
    # before task-specific content.  Prewarming that short common prefix is
    # nevertheless physical and does not fabricate a cache hit.
    return prompt.split("\n", 1)[0]


def write_jsonl(path: Path, values: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n" for value in values), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build formal 250-MATH matrix inputs from the fixed project slice")
    parser.add_argument("--menu", required=True, type=Path)
    parser.add_argument("--backend-config", required=True, type=Path)
    parser.add_argument("--output-menu", required=True, type=Path)
    parser.add_argument("--output-config", required=True, type=Path)
    parser.add_argument("--replicas", type=int, default=8)
    parser.add_argument("--load", choices=("none", "low", "medium", "high"), default="medium")
    parser.add_argument("--limit", type=int, help="Use only the first N tasks from the fixed slice")
    parser.add_argument("--prewarm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--service-budget-s", type=float, default=13.0)
    parser.add_argument("--quality-menu", type=Path)
    args = parser.parse_args()

    source = rows(args.quality_menu or args.menu)
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")
        source = source[:args.limit]
    backend = json.loads(args.backend_config.read_text(encoding="utf-8"))
    endpoints = list(backend["endpoints"])[:args.replicas]
    if len(endpoints) != args.replicas:
        raise ValueError(f"requested {args.replicas} replicas, only {len(endpoints)} endpoints available")
    prepared = []
    option_names = []
    for task in source:
        copied = {key: value for key, value in task.items() if key != "candidates"}
        copied["quality_target"] = 1.0 if args.quality_menu else 0.0
        copied["reference_jct_s"] = 12.0
        copied["deferral_cost_s"] = 0.1
        candidates = {}
        for name, option in task["candidates"].items():
            item = dict(option)
            item["post_jct_s"] = float(item.get("post_jct_s", 0.0))
            item["decode_time_s"] = float(item.get("decode_time_s", item.get("predicted_decode_tokens", 192) / 50.0))
            item["predicted_quality"] = 1.0
            candidates[name] = item
            if name not in option_names:
                option_names.append(name)
        copied["candidates"] = candidates
        prepared.append(copied)

    prewarm_by_replica, states = [], []
    for replica_id in range(args.replicas):
        name = option_names[replica_id % len(option_names)]
        sample = prepared[0]["candidates"][name]["prompt_text"]
        common = prefix(sample, name)
        cache = {name: max(1, len(common.split()))} if args.prewarm else {}
        states.append({"queue_wait_s": 0.0, "service_budget_s": args.service_budget_s, "cached_prefix_tokens": cache})
        prewarm_by_replica.append(common if args.prewarm else None)

    scale = {"none": (0, 0, 0.0), "low": (2, 500, 0.18), "medium": (4, 1200, 0.35), "high": (6, 2200, 0.55)}[args.load]
    event_count, repeat, load_cost = scale
    background = [
        {"at_s": 0.0, "replica": index % args.replicas, "repeat": repeat + 300 * (index % 2), "max_tokens": 128,
         "prompt": "Process this unrelated background document and preserve all details."}
        for index in range(event_count)
    ]
    backend.update({
        "endpoints": endpoints, "workers": args.replicas, "replicas": states,
        "cache_prewarm_prompts": prewarm_by_replica, "reset_cache_per_method": True,
        "allow_empty_cache_state": not args.prewarm,
        "service_budget_s": args.service_budget_s, "prefill_s_per_token": 0.0002,
        "admission_margin_s": 0.01, "scheduling_round_interval_s": 0.05,
        "background_load": background, "online_load_cost_s": load_cost,
        "max_tokens": 1024,
        "matrix_metadata": {"tasks": len(prepared), "replicas": args.replicas, "load": args.load,
                            "prewarm": args.prewarm, "quality_required": bool(args.quality_menu),
                            "background_events": len(background)},
    })
    write_jsonl(args.output_menu, prepared)
    args.output_config.parent.mkdir(parents=True, exist_ok=True)
    args.output_config.write_text(json.dumps(backend, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(backend["matrix_metadata"], indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
