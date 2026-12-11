from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

from paper_repro.batch.io import load_replicas, load_tasks, write_json
from paper_repro.batch.online_runner import run_online_poisson


METHODS = ("Option-First", "Replica-First", "COFLOW")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the cold-start asynchronous Poisson experiment")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--menu", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    tasks = load_tasks(args.menu)
    args.output.mkdir(parents=True, exist_ok=True)
    all_rows, reports = [], []
    for method in METHODS:
        rows, report = run_online_poisson(tasks, load_replicas(config), method, config, args.seed)
        all_rows.extend(rows)
        reports.append(report)
    with (args.output / "raw.jsonl").open("w", encoding="utf-8") as stream:
        for row in all_rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    by_key = {(row["task_id"], row["method"]): row for row in all_rows if not row["error"]}
    paired = {}
    for baseline in METHODS[:-1]:
        pairs = [(by_key[(task.task_id, baseline)]["jct_s"], by_key[(task.task_id, "COFLOW")]["jct_s"])
                 for task in tasks if (task.task_id, baseline) in by_key and (task.task_id, "COFLOW") in by_key]
        baseline_mean = statistics.fmean(value[0] for value in pairs)
        joint_mean = statistics.fmean(value[1] for value in pairs)
        rng = random.Random(args.seed + len(baseline))
        bootstrap = []
        for _ in range(10_000):
            sample = [rng.choice(pairs) for _ in pairs]
            b_mean = statistics.fmean(value[0] for value in sample)
            j_mean = statistics.fmean(value[1] for value in sample)
            bootstrap.append(100.0 * (b_mean - j_mean) / b_mean)
        bootstrap.sort()
        paired[f"COFLOW_vs_{baseline}"] = {
            "pairs": len(pairs), "baseline_mean_jct_s": baseline_mean, "joint_mean_jct_s": joint_mean,
            "mean_paired_delta_s": statistics.fmean(b - j for b, j in pairs),
            "aggregate_jct_improvement_pct": 100.0 * (baseline_mean - joint_mean) / baseline_mean,
            "ci95_low_pct": bootstrap[250], "ci95_high_pct": bootstrap[9749],
            "joint_win_rate_pct": 100.0 * sum(j < b for b, j in pairs) / len(pairs),
        }
    report = {"runs": reports, "paired": paired, "protocol": config["online_poisson"]}
    write_json(args.output / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
