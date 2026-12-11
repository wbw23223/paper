from __future__ import annotations

import argparse
import json
import re
import string
from collections import defaultdict
from pathlib import Path


def normalize(value: str) -> str:
    value = value.lower().strip()
    value = "".join(char for char in value if char not in string.punctuation)
    return " ".join(word for word in value.split() if word not in {"a", "an", "the"})


def answer_text(value: str) -> str:
    match = re.search(r"FINAL_ANSWER\s*:\s*\\boxed\{([^}]*)\}", value, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1)
    match = re.search(r"FINAL_ANSWER\s*:\s*([^\n]+)", value, re.IGNORECASE)
    return match.group(1) if match else value.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate extractive QA accuracy for an online trace")
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    gold = {row["task_id"]: {normalize(answer) for answer in row["answers"]}
            for row in (json.loads(line) for line in args.gold.read_text(encoding="utf-8").splitlines() if line.strip())}
    by_method = defaultdict(list)
    for row in (json.loads(line) for line in args.raw.read_text(encoding="utf-8").splitlines() if line.strip()):
        prediction = normalize(answer_text(row.get("output_text", "")))
        by_method[row["method"]].append(prediction in gold.get(row["task_id"], set()))
    report = {method: {"samples": len(values), "correct": sum(values),
                       "accuracy_pct": 100.0 * sum(values) / len(values)}
              for method, values in sorted(by_method.items())}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
