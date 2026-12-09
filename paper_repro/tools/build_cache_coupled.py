from __future__ import annotations

import argparse
import json
from pathlib import Path


TOPICS = {
    "cache_A": "Algebra reference: preserve exact fractions; check substitutions and signs. ",
    "cache_B": "Counting reference: define the sample space; check complements and boundary cases. ",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a two-prefix cache-coupled diagnostic menu")
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--prefix-words", type=int, default=1400)
    args = parser.parse_args()
    source = [json.loads(line) for line in args.source.read_text(encoding="utf-8").splitlines() if line.strip()][:args.limit]
    output = []
    for index, row in enumerate(source):
        candidates = row["candidates"]
        base = min((item["prompt_text"] for item in candidates.values()), key=len)
        options = {}
        for name, seed_text in TOPICS.items():
            words = seed_text.split()
            prefix_words = args.prefix_words if name == "cache_A" else max(400, args.prefix_words * 2 // 3)
            prefix = " ".join((words * ((prefix_words + len(words) - 1) // len(words)))[:prefix_words])
            unique_pad = (("task-specific verification note " + str(index) + " ") * 250) if name == "cache_A" else ""
            prompt = prefix + "\nCACHE_BOUNDARY\n" + unique_pad + base + "\nReturn exactly one line: FINAL_ANSWER: \\boxed{...}. Do not include reasoning."
            options[name] = {
                "prompt_text": prompt,
                "prompt_tokens": len(prompt.split()),
                "predicted_decode_tokens": 16,
                "prefix_stability": 0.82,
                "predicted_quality": 1.0,
            }
        output.append({"task_id": row["task_id"], "dataset": "MATH-CACHE-COUPLED", "candidates": options})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in output), encoding="utf-8")
    print(json.dumps({"tasks": len(output), "options": list(TOPICS), "prefix_words": args.prefix_words}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
