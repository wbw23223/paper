from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from paper_repro.tools.profile_squad_options import normalize


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    gold = {row["task_id"]: {normalize(answer) for answer in row["answers"]} for row in map(json.loads, args.gold.read_text(encoding="utf-8").splitlines())}
    stats = defaultdict(lambda: {"n": 0, "correct": 0, "missing": 0})
    for row in map(json.loads, args.raw.read_text(encoding="utf-8").splitlines()):
        task_id = str(row["workflow_id"]).split(":", 1)[-1]
        method = row["method"]; stats[method]["n"] += 1
        if task_id not in gold: stats[method]["missing"] += 1
        elif normalize(row.get("output_text")) in gold[task_id]: stats[method]["correct"] += 1
    for item in stats.values(): item["accuracy_pct"] = 100.0 * item["correct"] / item["n"] if item["n"] else 0.0
    text = json.dumps(dict(stats), indent=2, sort_keys=True)
    args.output.write_text(text + "\n", encoding="utf-8"); print(text); return 0


if __name__ == "__main__":
    raise SystemExit(main())
