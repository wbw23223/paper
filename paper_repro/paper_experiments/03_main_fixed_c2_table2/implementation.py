from __future__ import annotations

import argparse
import json
from pathlib import Path

from paper_repro.batch.dynamic_runner import read_workflows, run_dynamic
from paper_repro.batch.io import load_replicas


DATASETS = ("math", "humaneval", "pubmedqa")
METHODS = ("Static", "DyFlow", "KVFlow", "DualMap", "COFLOW")
SEEDS = (11, 22, 33)


def run_one(root: Path, output: Path, dataset: str, method: str, seed: int) -> dict:
    here = Path(__file__).resolve().parent
    manifest = root / "data/system96" / f"{dataset}.jsonl"
    config_path = here / "configs" / f"{dataset}.server.json"
    rows = read_workflows(manifest)
    if len(rows) != 96:
        raise ValueError(f"{manifest} must contain exactly 96 workflows, got {len(rows)}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("force_option") != "C2_stable_prefix":
        raise ValueError(f"{config_path}: Table II requires force_option=C2_stable_prefix")
    if int(config.get("closed_loop_concurrency", 0)) != 24:
        raise ValueError(f"{config_path}: Table II requires closed_loop_concurrency=24")
    config["enable_kv_priority"] = method == "COFLOW"
    raw, report = run_dynamic(rows, load_replicas(config), method, config, seed)
    if report["workflows"] != 96 or report["failures"] != 0:
        raise RuntimeError(f"incomplete condition {dataset}.{method}.seed{seed}: {report}")
    output.mkdir(parents=True, exist_ok=True)
    condition_id = f"{dataset}.{method}.seed{seed}"
    raw_path = output / f"{condition_id}.raw.jsonl"
    raw_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in raw), encoding="utf-8")
    return {
        "condition_id": condition_id,
        "condition": {"dataset": dataset, "method": method, "seed": seed},
        "metrics": report,
        "protocol": {
            "option": "C2_stable_prefix",
            "closed_loop_concurrency": 24,
            "requests": 96,
            "workers": 8,
        },
        "raw_path": str(raw_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run paper Table II on the real SGLang deployment")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result_path = args.output / "results.jsonl"
    finished = {}
    if result_path.exists():
        for line in result_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            finished[row["condition_id"]] = row
    # Complete one full paper round across all three datasets before starting
    # the next seed, so each round can be reported as soon as it is complete.
    for seed in args.seeds:
        for dataset in args.datasets:
            for method in args.methods:
                key = f"{dataset}.{method}.seed{seed}"
                if key in finished:
                    print(f"SKIP {key}", flush=True)
                    continue
                print(f"START {key}", flush=True)
                row = run_one(args.root, args.output, dataset, method, seed)
                with result_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                print(f"DONE {key} JCT={row['metrics']['mean_jct_s']:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
