from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def common_prefixes() -> dict[str, str]:
    direct = "You are the direct-answer mathematics solver. Give a compact derivation and finish with FINAL_ANSWER: \\boxed{...}."
    cot = (
        "You are the step-by-step mathematics solver. Identify the mathematical structure, derive the result carefully, "
        "check intermediate expressions, and finish with FINAL_ANSWER: \\boxed{...}. " * 5
    ).strip()
    examples = (
        "Reusable solved-example protocol: translate the statement into variables; simplify symbolically; check domain restrictions; "
        "substitute the result back; present a concise derivation; finish with FINAL_ANSWER: \\boxed{...}. " * 18
    ).strip()
    verify = (
        "You are the verification mathematics solver. Solve once, independently verify by a second method or substitution, resolve "
        "any disagreement, then finish with FINAL_ANSWER: \\boxed{...}. " * 8
    ).strip()
    return {"Direct": direct, "CoT": cot, "FewShot": examples, "Verify": verify}


def extract_problem(row: dict) -> str:
    prompt = row["candidates"]["C1_append_only"]["prompt_text"]
    prefix = "Solve this mathematics problem carefully.\n\n"
    suffix = "\n\nGive the final answer exactly as FINAL_ANSWER:"
    if prompt.startswith(prefix) and suffix in prompt:
        return prompt[len(prefix):].split(suffix, 1)[0]
    return prompt


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a cold-start Poisson MATH trace with four natural-cache option families")
    parser.add_argument("--menu", required=True, type=Path)
    parser.add_argument("--backend-config", required=True, type=Path)
    parser.add_argument("--output-menu", required=True, type=Path)
    parser.add_argument("--output-config", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=250)
    parser.add_argument("--replicas", type=int, default=8)
    parser.add_argument("--arrival-rate", type=float, default=1.6, help="Poisson requests per second")
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()

    source = read_jsonl(args.menu)[:args.limit]
    prefixes = common_prefixes()
    rng = random.Random(args.seed)
    arrival = 0.0
    output = []
    # All options are feasible.  Decode estimates vary mildly by task family,
    # causing cold-start requests to seed more than one natural cache family.
    base_decode = {"Direct": 3.55, "CoT": 3.75, "FewShot": 3.85, "Verify": 3.95}
    names = list(prefixes)
    for index, row in enumerate(source):
        if index:
            arrival += rng.expovariate(args.arrival_rate)
        problem = extract_problem(row)
        preferred = names[index % len(names)]
        candidates = {}
        for name, prefix in prefixes.items():
            prompt = prefix + "\n\nTARGET PROBLEM\n" + problem
            decode_time = base_decode[name] - (0.55 if name == preferred else 0.0)
            candidates[name] = {
                "prompt_text": prompt,
                "prompt_tokens": len(prompt.split()),
                "predicted_decode_tokens": 192,
                "predicted_quality": 1.0,
                "post_jct_s": 0.0,
                "decode_time_s": decode_time,
                "cache_prefix_tokens": len(prefix.split()),
            }
        output.append({
            "task_id": row["task_id"], "workflow_id": row.get("workflow_id", row["task_id"]),
            "dataset": "MATH-poisson-online", "arrival_s": round(arrival, 6),
            "quality_target": 0.0, "reference_jct_s": 30.0, "deferral_cost_s": 0.1,
            "candidates": candidates,
        })

    config = json.loads(args.backend_config.read_text(encoding="utf-8"))
    endpoints = config["endpoints"][:args.replicas]
    if len(endpoints) != args.replicas:
        raise ValueError("not enough backend endpoints")
    config.update({
        "endpoints": endpoints, "workers": args.replicas,
        "replicas": [{"queue_wait_s": 0.0, "service_budget_s": 4.8, "cached_prefix_tokens": {}} for _ in endpoints],
        "service_budget_s": 4.8, "prefill_s_per_token": 0.001,
        "admission_margin_s": 0.01, "allow_empty_cache_state": True,
        "cache_prewarm_prompts": [], "reset_cache_per_method": True,
        "background_load": [], "max_tokens": 512,
        "online_poisson": {"arrival_rate_rps": args.arrival_rate, "seed": args.seed, "tasks": len(output),
                           "initial_cache": "empty", "natural_cache_only": True, "global_barrier": False},
    })
    args.output_menu.parent.mkdir(parents=True, exist_ok=True)
    args.output_menu.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in output), encoding="utf-8")
    args.output_config.parent.mkdir(parents=True, exist_ok=True)
    args.output_config.write_text(json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"tasks": len(output), "arrival_rate_rps": args.arrival_rate, "trace_duration_s": arrival,
                      "replicas": args.replicas, "options": names}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
