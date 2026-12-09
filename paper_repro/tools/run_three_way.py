from __future__ import annotations

import argparse
import json
from pathlib import Path

from paper_repro.real_workload import load_menu
from paper_repro.three_way import run_three_way


def main() -> int:
    parser = argparse.ArgumentParser(description="Paired Option-First vs Replica-First vs Joint experiment")
    parser.add_argument("--backend-config", required=True, type=Path)
    parser.add_argument("--menu", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dataset", default="MATH")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2031)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()
    backend = json.loads(args.backend_config.read_text(encoding="utf-8"))
    workflows = load_menu(args.menu, args.dataset)
    report = run_three_way(workflows, backend, args.output, args.rounds, args.limit, args.seed, 0.0, args.warmup)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 3 if report["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
