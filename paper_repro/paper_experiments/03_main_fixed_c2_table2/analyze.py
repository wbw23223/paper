from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


DATASETS = ("math", "humaneval", "pubmedqa")
METHODS = ("Static", "DyFlow", "KVFlow", "DualMap", "COFLOW")
METRICS = ("mean_jct_s", "p95_jct_s", "mean_ttft_s", "throughput_workflows_s")


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate Table II as mean +/- sample SD over three rounds")
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.results.read_text(encoding="utf-8").splitlines() if line.strip()]
    table = []
    for dataset in DATASETS:
        for method in METHODS:
            group = [r for r in rows if r["condition"]["dataset"] == dataset and r["condition"]["method"] == method]
            if len(group) != 3:
                raise ValueError(f"{dataset}.{method}: expected 3 rounds, got {len(group)}")
            metrics = {}
            for name in METRICS:
                values = [float(r["metrics"][name]) for r in group]
                metrics[name] = {"mean": statistics.mean(values), "sample_stddev": statistics.stdev(values), "n": 3}
            table.append({"dataset": dataset, "method": method, "metrics": metrics})
    geo = []
    for method in METHODS:
        block = [r for r in table if r["method"] == method]
        geo.append({"method": method, "metrics": {
            name: math.prod(r["metrics"][name]["mean"] for r in block) ** (1 / len(block))
            for name in METRICS
        }})
    report = {"result_rows": len(rows), "table": table, "geometric_means": geo}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(rows), "conditions": len(table)}))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
