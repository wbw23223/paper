from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

from paper_repro.batch.dynamic_runner import read_workflows, run_dynamic
from paper_repro.batch.io import load_replicas
from paper_repro.tools.evaluate_math import normalize


METHODS = ("Direct", "Static", "DyFlow", "KVFlow", "DualMap", "COFLOW")
DATASETS = ("math", "humaneval", "pubmedqa")
DIRECT_INSTRUCTIONS = {
    "math": ("finalize", 1536, r"Solve the problem carefully. Finish with exactly FINAL_ANSWER: \boxed{...}."),
    "humaneval": ("finalize", 1536, "Return only a complete executable Python implementation of the requested function. No Markdown."),
    "pubmedqa": ("finalize", 128, "Answer from the evidence. Return exactly FINAL_ANSWER: yes, no, or maybe."),
}


def verdict(dataset: str, output: str, gold: str) -> bool:
    if dataset == "math":
        return normalize(output) == normalize(gold) and normalize(output) is not None
    if dataset == "pubmedqa":
        match = re.search(r"FINAL_ANSWER\s*:\s*(yes|no|maybe)\b", output, re.I)
        return bool(match and match.group(1).lower() == gold.strip().lower())
    test, entry = gold.rsplit("\n", 1)
    code = re.sub(r"^\s*```(?:python)?\s*|\s*```\s*$", "", output.strip(), flags=re.I)
    program = code + "\n" + test + "\ncheck(" + entry.strip() + ")\n"
    try:
        completed = subprocess.run(
            ["bwrap", "--unshare-all", "--ro-bind", "/usr", "/usr",
             "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64",
             "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
             "--chdir", "/tmp", "/usr/bin/python3", "-I", "-c", program],
            capture_output=True, text=True,
            timeout=3, cwd="/tmp", env={"PYTHONNOUSERSITE": "1"})
        return completed.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


def wilson(correct: int, total: int) -> tuple[float, float]:
    z = 1.959963984540054
    p = correct / total
    den = 1 + z * z / total
    center = (p + z * z / (2 * total)) / den
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / den
    return center - radius, center + radius


def run_one(dataset: str, method: str, root: Path, output: Path, seed: int, limit: int | None = None) -> dict:
    manifest = root / "data/table3" / f"{dataset}_formal.jsonl"
    config_path = root / "outputs" / f"table3.{dataset}.formal.server.json"
    rows = read_workflows(manifest)[:limit]
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["workflow_label"] = dataset.upper()
    config.pop("force_option", None)
    config["enable_kv_priority"] = method == "COFLOW"
    if method == "Direct":
        config["stage_specs"] = [DIRECT_INSTRUCTIONS[dataset]]
        config["force_option"] = "C2_stable_prefix"
    elif method in ("Static", "KVFlow", "DualMap"):
        config["force_option"] = "C2_stable_prefix"
    else:
        for row in rows:
            row["quality_target"] = 0.90
    selected_method = "Static" if method == "Direct" else method
    raw, report = run_dynamic(rows, load_replicas(config), selected_method, config, seed)
    final = [row for row in raw if row["is_final"]]
    gold = {row["workflow_id"]: row["gold"] for row in rows}
    assert len(final) == len(rows) and report["failures"] == 0
    correct = sum(verdict(dataset, row["output_text"], gold[row["workflow_id"]]) for row in final)
    lo, hi = wilson(correct, len(final))
    chosen = {}
    for row in raw:
        chosen[row["option"]] = chosen.get(row["option"], 0) + 1
    output.mkdir(parents=True, exist_ok=True)
    raw_path = output / f"{dataset}.{method}.raw.jsonl"
    raw_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in raw), encoding="utf-8")
    result = {
        "condition_id": f"{dataset}.{method}",
        "condition": {"dataset": dataset, "method": method},
        "metrics": {
            "quality": correct / len(final),
            "quality_correct": correct,
            "quality_n": len(final),
            "wilson_95_low": lo,
            "wilson_95_high": hi,
            "mean_jct_s": report["mean_jct_s"],
            "p95_jct_s": report["p95_jct_s"],
            "mean_ttft_s": report["mean_ttft_s"],
            "model_calls": report["model_calls"],
            "failures": report["failures"],
        },
        "option_counts": chosen,
        "raw_path": str(raw_path),
        "protocol": "native-option" if method in ("DyFlow", "COFLOW") else "fixed-option-adapter",
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result_path = args.output / "results.jsonl"
    finished = {}
    if result_path.exists():
        for line in result_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            finished[row["condition_id"]] = row
    for dataset in args.datasets:
        for method in args.methods:
            key = f"{dataset}.{method}"
            if key in finished:
                print(f"SKIP {key}", flush=True)
                continue
            print(f"START {key}", flush=True)
            row = run_one(dataset, method, args.root, args.output, args.seed, args.limit)
            with result_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            print(f"DONE {key} quality={row['metrics']['quality']:.3f} JCT={row['metrics']['mean_jct_s']:.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
