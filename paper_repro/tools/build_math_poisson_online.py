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


def domain_prefixes() -> dict[str, str]:
    protocols = {
        "Algebra": "Introduce variables, derive equations, simplify symbolically, check domains, and substitute the result back.",
        "Geometry": "Identify geometric objects, state the relevant theorem, track lengths and angles, and verify geometric constraints.",
        "Counting": "Define the sample space, split into disjoint cases, avoid double counting, and verify the count combinatorially.",
        "NumberTheory": "Use divisibility, residues, factorization, and integer constraints; verify the final integer result.",
    }
    return {
        name: (
            f"You are the {name} specialist in a distributed mathematics solver. "
            f"Follow this reusable {name} protocol: {protocol} " * 6
            + "Give concise reasoning and finish exactly with FINAL_ANSWER: \\boxed{...}."
        ).strip()
        for name, protocol in protocols.items()
    }


def classify_domain(problem: str) -> str:
    text = problem.lower()
    keywords = {
        "Geometry": ("triangle", "circle", "angle", "polygon", "perimeter", "area", "radius", "coordinate", "line "),
        "Counting": ("probability", "arrange", "choose", "ways", "permutation", "combination", "random", "sequence"),
        "NumberTheory": ("integer", "prime", "divisible", "remainder", "modulo", "gcd", "lcm", "factor"),
        "Algebra": ("equation", "polynomial", "function", "solve", "value of", "root", "logarithm", "matrix"),
    }
    scores = {name: sum(text.count(word) for word in words) for name, words in keywords.items()}
    order = ("Algebra", "Geometry", "Counting", "NumberTheory")
    return max(order, key=lambda name: (scores[name], -order.index(name)))


def extract_problem(row: dict) -> str:
    prompt = row["candidates"]["C1_append_only"]["prompt_text"]
    prefix = "Solve this mathematics problem carefully.\n\n"
    suffix = "\n\nGive the final answer exactly as FINAL_ANSWER:"
    if prompt.startswith(prefix) and suffix in prompt:
        return prompt[len(prefix):].split(suffix, 1)[0]
    return prompt


def c1_c4_prefix(prompt: str, name: str) -> str:
    if name == "C2_stable_prefix" and "\n\nProblem:\n" in prompt:
        return prompt.split("\n\nProblem:\n", 1)[0]
    return prompt.split("\n", 1)[0]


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
    parser.add_argument("--option-scheme", choices=("new", "c1-c4", "domain4"), default="new")
    parser.add_argument("--prewarm", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--aging-rate", type=float, default=0.0,
                        help="COFLOW utility added per second already waited")
    parser.add_argument("--max-wait", type=float, default=0.0,
                        help="COFLOW hard starvation guard in seconds; zero disables it")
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
        if args.option_scheme == "c1-c4":
            for name, original in row["candidates"].items():
                item = dict(original)
                common = c1_c4_prefix(item["prompt_text"], name)
                item.update({
                    "predicted_quality": 1.0,
                    "post_jct_s": 0.0,
                    "decode_time_s": float(item.get("predicted_decode_tokens", 192)) / 50.0,
                    "cache_prefix_tokens": max(1, len(common.split())),
                })
                candidates[name] = item
        elif args.option_scheme == "domain4":
            domain_common = domain_prefixes()
            preferred_domain = classify_domain(problem)
            domain_order = list(domain_common)
            preferred_index = domain_order.index(preferred_domain)
            for option_index, (name, prefix) in enumerate(domain_common.items()):
                distance = min((option_index - preferred_index) % 4, (preferred_index - option_index) % 4)
                decode_time = (3.0, 3.9, 4.6)[distance]
                prompt = prefix + "\n\nTARGET PROBLEM\n" + problem
                candidates[name] = {
                    "prompt_text": prompt,
                    "prompt_tokens": len(prompt.split()),
                    "predicted_decode_tokens": 192,
                    "predicted_quality": 1.0,
                    "post_jct_s": 0.0,
                    "decode_time_s": decode_time,
                    "cache_prefix_tokens": len(prefix.split()),
                    "profiled_domain": preferred_domain,
                }
        else:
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
    option_names = list(output[0]["candidates"])
    service_budget_s = 5.5 if args.option_scheme == "domain4" else 4.8
    prewarm_prompts = []
    replica_states = []
    for replica_id, _ in enumerate(endpoints):
        name = option_names[replica_id % len(option_names)]
        prompt = output[0]["candidates"][name]["prompt_text"]
        if args.option_scheme == "c1-c4":
            common = c1_c4_prefix(prompt, name)
        elif args.option_scheme == "domain4":
            common = domain_prefixes()[name]
        else:
            common = prefixes[name]
        cached = {name: max(1, len(common.split()))} if args.prewarm else {}
        prewarm_prompts.append(common if args.prewarm else None)
        replica_states.append({"queue_wait_s": 0.0, "service_budget_s": service_budget_s,
                               "cached_prefix_tokens": cached})
    config.update({
        "endpoints": endpoints, "workers": args.replicas,
        "replicas": replica_states,
        "service_budget_s": service_budget_s,
        "prefill_s_per_token": 0.001,
        "admission_margin_s": 0.01, "allow_empty_cache_state": not args.prewarm,
        "cache_prewarm_prompts": prewarm_prompts, "reset_cache_per_method": True,
        "background_load": [], "max_tokens": 512,
        "online_aging_utility_s_per_wait_s": args.aging_rate,
        "online_max_wait_s": args.max_wait,
        "online_poisson": {"arrival_rate_rps": args.arrival_rate, "seed": args.seed, "tasks": len(output),
                           "option_scheme": args.option_scheme,
                           "initial_cache": "prewarmed" if args.prewarm else "empty",
                           "aging_utility_s_per_wait_s": args.aging_rate,
                           "max_wait_s": args.max_wait,
                           "natural_cache_only": True, "global_barrier": False},
    })
    args.output_menu.parent.mkdir(parents=True, exist_ok=True)
    args.output_menu.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in output), encoding="utf-8")
    args.output_config.parent.mkdir(parents=True, exist_ok=True)
    args.output_config.write_text(json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"tasks": len(output), "arrival_rate_rps": args.arrival_rate, "trace_duration_s": arrival,
                      "replicas": args.replicas, "options": option_names}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
