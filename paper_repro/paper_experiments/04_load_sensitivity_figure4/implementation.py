from __future__ import annotations

import argparse
import json
from pathlib import Path

from paper_repro.batch.dynamic_runner import read_workflows, run_dynamic
from paper_repro.batch.io import load_replicas


DATASETS = ("math", "humaneval", "pubmedqa")
METHODS = ("DyFlow", "KVFlow", "DualMap", "COFLOW")
CONCURRENCIES = (48, 32, 16, 4)
SEEDS = (11, 22, 33)


def run_one(
    root: Path,
    output: Path,
    dataset: str,
    method: str,
    concurrency: int,
    seed: int,
) -> dict:
    exp_root = Path(__file__).resolve().parents[1] / "03_main_fixed_c2_table2"
    rows = read_workflows(root / "data/system96" / f"{dataset}.jsonl")
    if len(rows) != 96:
        raise ValueError(f"{dataset}: expected 96 workflows, got {len(rows)}")
    config = json.loads(
        (exp_root / "configs" / f"{dataset}.server.json").read_text(encoding="utf-8")
    )
    config["closed_loop_concurrency"] = concurrency
    config["enable_kv_priority"] = method == "COFLOW"
    if config.get("force_option") != "C2_stable_prefix":
        raise ValueError("Figure 4 requires fixed C2")
    raw, report = run_dynamic(rows, load_replicas(config), method, config, seed)
    if report["workflows"] != 96 or report["failures"] != 0:
        raise RuntimeError(f"incomplete {dataset}.{method}.c{concurrency}: {report}")
    condition_id = f"{dataset}.{method}.c{concurrency}.seed{seed}"
    output.mkdir(parents=True, exist_ok=True)
    raw_path = output / f"{condition_id}.raw.jsonl"
    raw_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in raw),
        encoding="utf-8",
    )
    return {
        "condition_id": condition_id,
        "condition": {
            "dataset": dataset,
            "method": method,
            "concurrency": concurrency,
            "seed": seed,
        },
        "metrics": report,
        "protocol": {
            "option": "C2_stable_prefix",
            "closed_loop_concurrency": concurrency,
            "requests": 96,
            "workers": 8,
        },
        "raw_path": str(raw_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Section V-D / Figure 4")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--methods", nargs="+", choices=METHODS + ("Static",), default=list(METHODS))
    parser.add_argument(
        "--concurrencies", nargs="+", type=int, choices=CONCURRENCIES,
        default=list(CONCURRENCIES),
    )
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=[11])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result_path = args.output / "results.jsonl"
    finished = {}
    if result_path.exists():
        for line in result_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            finished[row["condition_id"]] = row
    for seed in args.seeds:
        for dataset in args.datasets:
            for concurrency in args.concurrencies:
                for method in args.methods:
                    key = f"{dataset}.{method}.c{concurrency}.seed{seed}"
                    if key in finished:
                        print(f"SKIP {key}", flush=True)
                        continue
                    print(f"START {key}", flush=True)
                    row = run_one(
                        args.root, args.output, dataset, method, concurrency, seed
                    )
                    with result_path.open("a", encoding="utf-8") as stream:
                        stream.write(
                            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                        )
                    print(
                        f"DONE {key} JCT={row['metrics']['mean_jct_s']:.4f}",
                        flush=True,
                    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
