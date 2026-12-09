from __future__ import annotations

import argparse
import json
from pathlib import Path

from .prepare_math import last_boxed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=250)
    args = parser.parse_args()
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install the dataset client first: python -m pip install datasets huggingface_hub") from exc
    dataset = load_dataset("qwedsacf/competition_math", split=args.split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with args.output.open("w", encoding="utf-8") as stream:
        for index, row in enumerate(dataset):
            problem = row.get("problem", "")
            solution = row.get("solution", "")
            answer = last_boxed(solution)
            if not problem or not answer:
                continue
            obj = {
                "task_id": f"math_{args.split}_{index:05d}", "dataset": "MATH",
                "task_type": "math", "evaluator": "math", "problem": problem,
                "gold": answer, "raw_problem": problem, "raw_solution": solution,
                "source": row.get("type", "unknown"),
                "source_dataset": f"qwedsacf/competition_math:{args.split}",
            }
            stream.write(json.dumps(obj, ensure_ascii=False) + "\n"); kept += 1
            if args.limit > 0 and kept >= args.limit: break
    print(json.dumps({"output": str(args.output), "split": args.split, "rows": kept}, indent=2))
    return 0


if __name__ == "__main__": raise SystemExit(main())
