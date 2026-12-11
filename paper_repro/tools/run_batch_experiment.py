from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

from paper_repro.batch.io import load_replicas, load_tasks, validate_formal_inputs, write_json
from paper_repro.batch.real_runner import run_real_batches
from paper_repro.batch.scheduler import BatchScheduler
from paper_repro.batch.simulator import run_simulation


METHODS = ("Option-First", "Replica-First", "COFLOW", "Offline-Oracle")


def main() -> int:
    parser = argparse.ArgumentParser(description="Round-based paper-faithful COFLOW experiment")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--menu", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", choices=("simulate", "real"), default="simulate")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2401)
    parser.add_argument("--quality-slack", type=float, default=0.0)
    parser.add_argument("--formal", action="store_true", help="reject all placeholder/default cost and workflow fields")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    source_tasks = load_tasks(args.menu, args.quality_slack)
    if args.limit is not None:
        source_tasks = source_tasks[:args.limit]
    if args.formal:
        validate_formal_inputs(source_tasks, load_replicas(config), config)
    args.output.mkdir(parents=True, exist_ok=True)
    all_rows, reports = [], []
    for round_index in range(args.rounds):
        tasks = list(source_tasks)
        random.Random(args.seed + round_index).shuffle(tasks)
        order = args.methods[round_index % len(args.methods):] + args.methods[:round_index % len(args.methods)]
        for method in order:
            replicas = load_replicas(config)
            # The integer oracle is an offline upper bound for Eq. (11), not
            # an online serving policy.  In a real experiment it must use the
            # same pre-dispatch snapshot but must not issue model requests:
            # doing so would turn sampling variation into a false comparison.
            offline_only = args.mode == "real" and method == "Offline-Oracle"
            if args.mode == "real" and not offline_only:
                rows, report = run_real_batches(tasks, replicas, method, config, args.batch_size, args.seed + round_index)
            else:
                rows, report = run_simulation(
                    tasks, replicas, method, args.batch_size,
                    float(config.get("scheduling_round_interval_s", 0.1)),
                )
            if offline_only:
                for row in rows:
                    row["predicted_jct_s"] = row.pop("jct_s")
                    row["measurement_source"] = "offline_model"
                report["mean_predicted_jct_s"] = report.pop("mean_jct_s")
                report["p95_predicted_jct_s"] = report.pop("p95_jct_s")
                report["measurement_source"] = "offline_model"
            for row in rows:
                row["experiment_round"] = round_index
            report["experiment_round"] = round_index
            all_rows.extend(rows)
            reports.append(report)

    with (args.output / "raw.jsonl").open("w", encoding="utf-8") as stream:
        for row in all_rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    paired = {}
    by_key = {(row["experiment_round"], row["task_id"], row["method"]): row for row in all_rows if not row.get("error")}
    joint_name = "COFLOW"
    for baseline in ("Option-First", "Replica-First"):
        gains = []
        for round_index in range(args.rounds):
            for task in source_tasks:
                joint = by_key.get((round_index, task.task_id, joint_name))
                other = by_key.get((round_index, task.task_id, baseline))
                if joint and other and other["jct_s"] > 0:
                    gains.append(100.0 * (other["jct_s"] - joint["jct_s"]) / other["jct_s"])
        if gains:
            rng = random.Random(args.seed + len(baseline))
            bootstrap = sorted(statistics.fmean(rng.choice(gains) for _ in gains) for _ in range(10_000))
            paired[f"{joint_name}_vs_{baseline}"] = {
                "groups": len(gains),
                "mean_jct_improvement_pct": statistics.fmean(gains),
                "ci95_low_pct": bootstrap[250],
                "ci95_high_pct": bootstrap[9749],
                "win_rate_pct": 100.0 * sum(value > 0 for value in gains) / len(gains),
            }
    # Compare COFLOW and the exact oracle on one fixed initial snapshot.  Do
    # not compare utilities accumulated across real rounds: policies then have
    # different cache and deferral histories, so those totals are no longer a
    # common instance of P1.
    initial_tasks = source_tasks[:args.batch_size]
    optimization = {
        "oracle_scope": "exact optimum of the fixed initial per-round predicted-utility problem P1; not an upper bound on measured real-system JCT",
        "initial_snapshot_tasks": len(initial_tasks),
    }
    if initial_tasks and "Offline-Oracle" in args.methods:
        diagnostic_scheduler = BatchScheduler()
        coflow = diagnostic_scheduler.schedule("COFLOW", initial_tasks, load_replicas(config))
        oracle = diagnostic_scheduler.schedule("Offline-Oracle", initial_tasks, load_replicas(config))
        optimization.update({
            "coflow_initial_utility_s": coflow.predicted_utility_s,
            "oracle_initial_utility_s": oracle.predicted_utility_s,
            "coflow_initial_gap_to_oracle_pct": (
                100.0 * (oracle.predicted_utility_s - coflow.predicted_utility_s) / oracle.predicted_utility_s
                if oracle.predicted_utility_s > 0 else None
            ),
        })
    elif "Offline-Oracle" not in args.methods:
        optimization["skipped"] = "Offline-Oracle omitted: exact MILP is intentionally excluded from this run."
    write_json(args.output / "report.json", {"runs": reports, "paired": paired, "optimization": optimization})
    write_json(args.output / "manifest.json", {
        "mode": args.mode, "methods": args.methods, "batch_size": args.batch_size,
        "limit": args.limit, "rounds": args.rounds, "seed": args.seed, "formal": args.formal,
        "config": {key: value for key, value in config.items() if key != "api_key"},
    })
    print(json.dumps({"runs": reports, "paired": paired, "optimization": optimization}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
