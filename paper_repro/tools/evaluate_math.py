from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from .prepare_math import last_boxed


def normalize(value: str | None) -> str | None:
    if value is None: return None
    text = last_boxed(value) or str(value)
    text = text.replace("$", "").replace(r"\left", "").replace(r"\right", "")
    text = re.sub(r"\s+", "", text).strip(".,")
    match = re.fullmatch(r"\\frac\{(-?\d+)\}\{(-?\d+)\}", text)
    if match:
        try: return str(Fraction(int(match.group(1)), int(match.group(2))))
        except ZeroDivisionError: pass
    match = re.fullmatch(r"(-?\d+)\s*/\s*(-?\d+)", text)
    if match:
        try: return str(Fraction(int(match.group(1)), int(match.group(2))))
        except ZeroDivisionError: pass
    return text


def evaluate(raw: Path, gold_path: Path) -> dict:
    gold = {str(row["task_id"]): normalize(row["gold"]) for row in map(json.loads, gold_path.read_text(encoding="utf-8").splitlines()) if row}
    stats = defaultdict(lambda: {"n": 0, "correct": 0, "missing": 0})
    for line in raw.read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        row = json.loads(line); method = row["method"]
        task_id = str(row["workflow_id"]).split(":", 1)[-1]
        task_id = task_id.rsplit("::", 1)[-1]
        prediction = normalize(row.get("output_text"))
        stats[method]["n"] += 1
        if prediction is None or task_id not in gold: stats[method]["missing"] += 1
        elif prediction == gold[task_id]: stats[method]["correct"] += 1
    for item in stats.values(): item["accuracy_pct"] = 100.0 * item["correct"] / item["n"] if item["n"] else 0.0
    return dict(stats)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(); report = evaluate(args.raw, args.gold)
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.output: args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__": raise SystemExit(main())
