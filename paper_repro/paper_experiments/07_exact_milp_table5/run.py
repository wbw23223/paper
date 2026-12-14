from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from paper_repro.batch.io import load_replicas, load_tasks
from paper_repro.batch.scheduler import BatchScheduler


def main() -> int:
    parser = argparse.ArgumentParser(description="Table V exact per-round comparison")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--tasks", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    tasks = load_tasks(args.tasks, float(config.get("quality_slack", 0.0)))
    replicas = load_replicas(config)
    scheduler = BatchScheduler()
    runs = {}
    for method in ("COFLOW", "Option-First", "Offline-Oracle"):
        started = time.perf_counter()
        schedule = scheduler.schedule(method, tasks, replicas)
        runs[method] = {"utility_s": schedule.predicted_utility_s,
                        "solve_time_ms": (time.perf_counter() - started) * 1000,
                        "selected": len(schedule.selected)}
    optimum = runs["Offline-Oracle"]["utility_s"]
    for name in ("COFLOW", "Option-First"):
        runs[name]["gap_pct"] = 100.0 * (optimum - runs[name]["utility_s"]) / max(abs(optimum), 1e-12)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"tasks": len(tasks), "replicas": len(replicas), "runs": runs}, indent=2) + "\n")
    print(json.dumps(runs, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
