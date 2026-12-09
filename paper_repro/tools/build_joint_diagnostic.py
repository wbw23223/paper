from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


REFERENCE_BLOCK = """Reusable mathematics reference.
Work with exact integers and rational numbers whenever possible. Check signs,
domains, boundary cases, and arithmetic before giving the result. Standard
methods include substitution, factoring, counting complementary events,
linearity of expectation, similar triangles, and verification by an
independent calculation. This reference is background only; solve the actual
problem below. Keep the final response concise and use the required boxed
answer format.
"""


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def build(source: Path, output: Path, limit: int, seed: int, prefix_words: int) -> dict:
    rows = read_jsonl(source)
    random.Random(seed).shuffle(rows)
    selected = rows[:limit]
    block_words = REFERENCE_BLOCK.split()
    repeated = (block_words * ((prefix_words + len(block_words) - 1) // len(block_words)))[:prefix_words]
    shared_prefix = " ".join(repeated)
    built = []
    for index, row in enumerate(selected):
        candidates = row.get("candidates") or row.get("options") or {}
        candidate_values = list(candidates.values()) if isinstance(candidates, dict) else candidates
        base = min(
            (item.get("prompt_text") or item.get("prompt") or "" for item in candidate_values),
            key=len,
        )
        verbose = (
            base
            + "\n\nGive a detailed derivation. Verify the answer using a second method when possible, "
            "explain every algebraic step, and only then provide FINAL_ANSWER: \\boxed{...}."
        )
        concise = (
            shared_prefix
            + "\n\nACTUAL PROBLEM\n"
            + base
            + "\nUse the reference silently. Return only a very short justification and FINAL_ANSWER: \\boxed{...}."
        )
        built.append({
            "task_id": row.get("task_id", f"diagnostic_{index:03d}"),
            "dataset": "MATH-JOINT-DIAGNOSTIC",
            "cluster_id": "shared_math_reference",
            "candidates": {
                "short_verbose": {
                    "prompt_text": verbose,
                    "prompt_tokens": max(1, len(verbose.split())),
                    "predicted_decode_tokens": 512,
                    "prefix_stability": 0.0,
                    "predicted_quality": 1.0,
                },
                "long_shared_concise": {
                    "prompt_text": concise,
                    "prompt_tokens": max(1, len(concise.split())),
                    "predicted_decode_tokens": 96,
                    "prefix_stability": 0.10,
                    "predicted_quality": 1.0,
                },
            },
        })
    write_jsonl(output, built)
    return {
        "tasks": len(built),
        "options_per_task": 2,
        "shared_prefix_words": len(repeated),
        "output": str(output),
        "seed": seed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a small option/replica-coupled MATH diagnostic workload")
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--prefix-words", type=int, default=1800)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.output, args.limit, args.seed, args.prefix_words), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
