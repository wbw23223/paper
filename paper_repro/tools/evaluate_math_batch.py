from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from paper_repro.tools.prepare_math import last_boxed
from paper_repro.tools.evaluate_math import normalize


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate MATH accuracy for a batch experiment")
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    gold = {row["task_id"]: normalize(str(row.get("gold", row.get("answer", "")))) for row in (json.loads(line) for line in args.gold.read_text(encoding="utf-8").splitlines() if line.strip())}
    by_method = defaultdict(list)
    for row in (json.loads(line) for line in args.raw.read_text(encoding="utf-8").splitlines() if line.strip()):
        prediction = normalize(last_boxed(row.get("output_text", "")) or row.get("output_text", ""))
        expected = gold.get(row["task_id"])
        correct = expected is not None and prediction == expected
        by_method[row["method"]].append({"task_id": row["task_id"], "round": row.get("experiment_round", 0), "correct": correct, "prediction": prediction, "gold": expected})
    report = {
        method: {
            "samples": len(rows),
            "correct": sum(row["correct"] for row in rows),
            "accuracy_pct": 100 * sum(row["correct"] for row in rows) / len(rows),
        }
        for method, rows in sorted(by_method.items())
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
