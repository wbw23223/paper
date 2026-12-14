from __future__ import annotations

import argparse
import json
from pathlib import Path

from paper_repro.batch.dynamic_runner import read_workflows, run_dynamic
from paper_repro.batch.io import load_replicas, write_json

OPTIONS = ("C1_append_only", "C2_stable_prefix", "C3_reorder", "C4_rewrite")


def main() -> int:
    p = argparse.ArgumentParser(description="Run real Table III forced-option measurements")
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--dataset", required=True, choices=("math", "humaneval", "pubmedqa"))
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--scheduler", default="COFLOW", choices=("Option-First", "Replica-First", "COFLOW"))
    p.add_argument("--repetitions", type=int, default=3)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--options", nargs="+", choices=OPTIONS, default=list(OPTIONS))
    args = p.parse_args()
    base = json.loads(args.config.read_text(encoding="utf-8"))
    rows = read_workflows(args.manifest)
    args.output.mkdir(parents=True, exist_ok=True)
    plan = {"dataset": args.dataset, "samples": len(rows), "scheduler": args.scheduler,
            "options": args.options, "repetitions": args.repetitions, "seed": args.seed}
    write_json(args.output / "plan.json", plan)
    for option in args.options:
        for repetition in range(args.repetitions):
            config = dict(base)
            config["force_option"] = option
            config["workflow_label"] = args.dataset.upper()
            measured, report = run_dynamic(rows, load_replicas(config), args.scheduler, config, args.seed + repetition)
            run_dir = args.output / option / f"rep_{repetition:02d}"
            run_dir.mkdir(parents=True, exist_ok=True)
            with (run_dir / "raw.jsonl").open("w", encoding="utf-8") as stream:
                for row in measured:
                    stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            write_json(run_dir / "report.json", report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
