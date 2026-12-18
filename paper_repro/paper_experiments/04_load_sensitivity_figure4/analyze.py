from __future__ import annotations

import argparse
import json
from pathlib import Path


DATASETS = ("math", "humaneval", "pubmedqa")
METHODS = ("Static", "DyFlow", "KVFlow", "DualMap", "COFLOW")
CONCURRENCIES = (4, 16, 32, 48)


def main() -> int:
    parser = argparse.ArgumentParser(description="Normalize Figure 4 to Static")
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in args.results.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    table = []
    for dataset in DATASETS:
        for concurrency in CONCURRENCIES:
            block = [
                row for row in rows
                if row["condition"]["dataset"] == dataset
                and row["condition"]["concurrency"] == concurrency
                and row["condition"]["seed"] == 11
            ]
            by_method = {row["condition"]["method"]: row for row in block}
            if set(by_method) != set(METHODS):
                raise ValueError(
                    f"{dataset}.c{concurrency}: methods={sorted(by_method)}"
                )
            static_jct = float(by_method["Static"]["metrics"]["mean_jct_s"])
            for method in METHODS:
                metrics = by_method[method]["metrics"]
                table.append({
                    "dataset": dataset,
                    "concurrency": concurrency,
                    "method": method,
                    "mean_jct_s": float(metrics["mean_jct_s"]),
                    "normalized_mean_jct": float(metrics["mean_jct_s"]) / static_jct,
                    "failures": int(metrics["failures"]),
                })
    report = {"result_rows": len(rows), "figure4": table}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"rows": len(rows), "points": len(table)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
