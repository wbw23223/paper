from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from .experiments import REGISTRY
from .io import write_manifest, write_outputs
from .statistics import summarize
from .real_runner import doctor, run_real
from .real_workload import load_menu
from .quick_joint import run_quick_joint


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {"datasets", "methods", "seeds", "workers", "concurrency", "service", "options", "quality_slack"}
    missing = required - config.keys()
    if missing:
        raise ValueError("missing config keys: " + ", ".join(sorted(missing)))
    return config


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="CoFlow paper experiment reproduction")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    doctor_parser = sub.add_parser("doctor", help="check vLLM/SGLang endpoints")
    doctor_parser.add_argument("--backend-config", required=True, type=Path)
    real_parser = sub.add_parser("run-real", help="run a JSONL menu against real endpoints")
    real_parser.add_argument("--backend-config", required=True, type=Path)
    real_parser.add_argument("--menu", required=True, type=Path)
    real_parser.add_argument("--dataset", required=True)
    real_parser.add_argument("--method", choices=["Static", "DyFlow", "KVFlow", "DualMap", "CoFlow-Sequential", "CoFlow-Replica-First", "CoFlow"], default="CoFlow")
    real_parser.add_argument("--seed", type=int, default=11)
    real_parser.add_argument("--quality-slack", type=float, default=0.02)
    real_parser.add_argument("--output", required=True, type=Path)
    quick_joint = sub.add_parser("quick-joint-real", help="fast paired Sequential vs Joint experiment on real endpoints")
    quick_joint.add_argument("--backend-config", required=True, type=Path)
    quick_joint.add_argument("--menu", required=True, type=Path)
    quick_joint.add_argument("--dataset", required=True)
    quick_joint.add_argument("--output", required=True, type=Path)
    quick_joint.add_argument("--rounds", type=int, default=3)
    quick_joint.add_argument("--limit", type=int, default=24)
    quick_joint.add_argument("--seed", type=int, default=11)
    quick_joint.add_argument("--warmup", type=int, default=1)
    quick_joint.add_argument("--quality-slack", type=float, default=0.02)
    for command in ("run", "run-all"):
        p = sub.add_parser(command)
        if command == "run":
            p.add_argument("experiment", choices=REGISTRY)
        p.add_argument("--config", type=Path, default=Path(__file__).parent / "configs" / "default.json")
        p.add_argument("--output", type=Path)
        p.add_argument("--quick", action="store_true")
    return ap


def main() -> int:
    args = parser().parse_args()
    if args.command == "list":
        for name in REGISTRY:
            print(name)
        return 0
    if args.command == "doctor":
        backend_config = json.loads(args.backend_config.read_text(encoding="utf-8"))
        reports = doctor(backend_config)
        print(json.dumps(reports, indent=2, sort_keys=True))
        return 0 if all(x["ok"] for x in reports) else 2
    if args.command == "run-real":
        backend_config = json.loads(args.backend_config.read_text(encoding="utf-8"))
        workflows = load_menu(args.menu, args.dataset)
        results = run_real(workflows, args.method, args.seed, backend_config, args.quality_slack)
        failed = [x for x in results if x.error]
        args.output.mkdir(parents=True, exist_ok=True)
        write_manifest(args.output, {"backend": backend_config, "menu": str(args.menu), "method": args.method, "seed": args.seed}, ["real"])
        write_outputs(args.output, "real", results, summarize(results))
        print(f"[done] real: {len(results)} rows, {len(failed)} failures -> {args.output / 'real'}")
        return 3 if failed else 0
    if args.command == "quick-joint-real":
        backend_config = json.loads(args.backend_config.read_text(encoding="utf-8"))
        workflows = load_menu(args.menu, args.dataset)
        report = run_quick_joint(workflows, backend_config, args.output, args.rounds, args.limit, args.seed, args.quality_slack, args.warmup)
        print(json.dumps(report, indent=2, sort_keys=True))
        print(f"[done] quick joint report -> {args.output / 'report.md'}")
        return 3 if report["failures"] else 0
    config = load_config(args.config)
    selected = [args.experiment] if args.command == "run" else list(REGISTRY)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = args.output or Path(__file__).parent / "outputs" / stamp
    root.mkdir(parents=True, exist_ok=True)
    write_manifest(root, config, selected)
    for name in selected:
        results = REGISTRY[name](config, args.quick)
        summary = summarize(results)
        write_outputs(root, name, results, summary)
        print(f"[done] {name}: {len(results)} rows -> {root / name}")
    print(f"[done] manifest -> {root / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

