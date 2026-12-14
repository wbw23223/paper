from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Freeze equal-size held-out system manifests")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--count", type=int, default=96)
    parser.add_argument("--seed", type=int, default=303)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    random.Random(args.seed).shuffle(rows)
    if len(rows) < args.count:
        raise ValueError(f"requested {args.count}, only {len(rows)} available")
    chosen = rows[:args.count]
    ids = [str(row["workflow_id"]) for row in chosen]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate workflow IDs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in chosen), encoding="utf-8")
    print(json.dumps({"count": len(chosen), "seed": args.seed, "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
