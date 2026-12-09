from __future__ import annotations

import argparse
import json
from pathlib import Path


def lines(path: Path, limit: int) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()][:limit]


def main() -> int:
    parser = argparse.ArgumentParser(description="Interleave two quality-feasible JSONL menus")
    parser.add_argument("--option-menu", required=True, type=Path)
    parser.add_argument("--replica-menu", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--each", type=int, default=5)
    args = parser.parse_args()
    left = [json.loads(item) for item in lines(args.option_menu, args.each)]
    right = [json.loads(item) for item in lines(args.replica_menu, args.each)]
    for row in left:
        row["task_id"] = "option::" + str(row["task_id"])
    for row in right:
        row["task_id"] = "replica::" + str(row["task_id"])
    mixed = [json.dumps(item, sort_keys=True) for pair in zip(left, right) for item in pair]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(mixed) + "\n", encoding="utf-8")
    print(f"wrote {len(mixed)} tasks to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
