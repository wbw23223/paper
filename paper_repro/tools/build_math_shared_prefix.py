from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description="Build MATH options with disjoint, naturally reusable few-shot prefixes")
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--output-menu", required=True, type=Path)
    parser.add_argument("--output-prefixes", required=True, type=Path)
    parser.add_argument("--demonstrations", type=int, default=8)
    parser.add_argument("--evaluation-tasks", type=int, default=12)
    parser.add_argument("--skip-evaluation", type=int, default=0,
                        help="skip this many candidate tasks after the fixed demonstration split")
    parser.add_argument("--seed", type=int, default=2601)
    args = parser.parse_args()
    data = rows(args.gold)
    random.Random(args.seed).shuffle(data)
    if args.skip_evaluation < 0:
        parser.error("--skip-evaluation must be non-negative")
    required = args.demonstrations + args.skip_evaluation + args.evaluation_tasks
    if len(data) < required:
        raise ValueError(f"need {required} MATH rows, found {len(data)}")
    demonstrations = data[:args.demonstrations]
    start = args.demonstrations + args.skip_evaluation
    evaluation = data[start:required]
    styles = [
        ("fewshot_algebra", "Use rigorous algebraic derivations and check every transformation."),
        ("fewshot_concise", "Use the shortest correct derivation and avoid unnecessary prose."),
        ("fewshot_verify", "Solve independently, then verify the derived result before answering."),
        ("fewshot_structured", "Organize the solution into assumptions, derivation, and verification."),
    ]
    prefixes = {}
    for index, (name, instruction) in enumerate(styles):
        first = demonstrations[(2 * index) % len(demonstrations)]
        second = demonstrations[(2 * index + 1) % len(demonstrations)]
        examples = []
        for number, item in enumerate((first, second), 1):
            examples.append(
                f"EXAMPLE {number}\nProblem: {item['problem']}\n"
                f"Solution: {item['raw_solution']}\nFinal answer: \\boxed{{{item['gold']}}}"
            )
        prefixes[name] = (
            "You are a mathematics problem-solving system. " + instruction
            + " Always finish with exactly FINAL_ANSWER: \\boxed{...}.\n\n"
            + "\n\n".join(examples)
        )
    menu = []
    for item in evaluation:
        candidates = {}
        for name, prefix in prefixes.items():
            prompt = (
                prefix + "\n\nTARGET PROBLEM\n" + item["problem"]
                + "\n\nSolve the target problem. Do not copy an example answer. "
                + "Finish with exactly FINAL_ANSWER: \\boxed{...}."
            )
            candidates[name] = {
                "prompt_text": prompt,
                "prompt_tokens": max(1, len(prompt.split())),
                "predicted_decode_tokens": 512,
                "predicted_quality": 1.0,
                "post_jct_s": 0.0,
            }
        menu.append({
            "task_id": item["task_id"], "workflow_id": item["task_id"], "dataset": "MATH",
            "quality_target": 1.0, "reference_jct_s": 8.0, "deferral_cost_s": 0.1,
            "candidates": candidates,
        })
    args.output_menu.parent.mkdir(parents=True, exist_ok=True)
    args.output_menu.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in menu), encoding="utf-8")
    args.output_prefixes.parent.mkdir(parents=True, exist_ok=True)
    args.output_prefixes.write_text(json.dumps({
        "prefixes": prefixes,
        "demonstration_task_ids": [item["task_id"] for item in demonstrations],
        "evaluation_task_ids": [item["task_id"] for item in evaluation],
        "seed": args.seed,
    }, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"demonstrations": len(demonstrations), "skipped_candidates": args.skip_evaluation,
                      "evaluation_tasks": len(evaluation), "families": list(prefixes)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
