from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.results.read_text().splitlines() if line.strip()]
    grouped = {}
    for row in rows:
        grouped.setdefault(str(row["condition_id"]), []).append(row)
    summary = []
    for condition_id, items in sorted(grouped.items()):
        names = sorted({name for item in items for name, value in item.get("metrics", {}).items() if isinstance(value, (int, float))})
        metrics = {}
        for name in names:
            values = [float(item["metrics"][name]) for item in items if name in item.get("metrics", {})]
            metrics[name] = {"mean": statistics.mean(values), "stddev": statistics.stdev(values) if len(values) > 1 else 0.0, "n": len(values)}
        summary.append({"condition_id": condition_id, "condition": items[0].get("condition", {}), "metrics": metrics})
    report = {"result_rows": len(rows), "conditions": summary}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"rows": len(rows), "conditions": len(summary)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
