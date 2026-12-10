from __future__ import annotations

import argparse
import json
import random
import re
import string
from collections import defaultdict
from pathlib import Path


def normalize(text: str) -> str:
    match = re.search(r"\\boxed\{(.*?)\}", text, re.DOTALL)
    if match:
        text = match.group(1)
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def base_id(workflow_id: str) -> str:
    task_id = workflow_id.split(":", 1)[-1]
    for prefix in ("squadmix_", "wikimix_"):
        if task_id.startswith(prefix):
            return task_id[len(prefix) :]
    return task_id


def ci95(values: list[float], seed: int = 2203) -> tuple[float, float]:
    rng = random.Random(seed)
    means = []
    for _ in range(10_000):
        means.append(sum(rng.choice(values) for _ in values) / len(values))
    means.sort()
    return means[250], means[9749]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--gold", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    gold: dict[str, list[str]] = {}
    for path in args.gold:
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            gold[row["task_id"]] = [normalize(x) for x in row["answers"]]

    groups = defaultdict(dict)
    for line in args.raw.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        groups[row["workflow_id"]][row["method"]] = row

    methods = ("CoFlow", "CoFlow-Replica-First", "CoFlow-Sequential")
    kept = []
    accuracy = {method: 0 for method in methods}
    for workflow_id, rows in groups.items():
        answers = gold.get(base_id(workflow_id), [])
        correct = {}
        for method in methods:
            prediction = normalize(rows[method]["output_text"])
            correct[method] = any(prediction == answer for answer in answers)
            accuracy[method] += int(correct[method])
        if all(correct.values()):
            kept.append(rows)

    report = {
        "groups": len(kept),
        "excluded_groups": len(groups) - len(kept),
        "methods": {},
    }
    for method in methods:
        report["methods"][method] = {
            "accuracy_pct": 100 * accuracy[method] / len(groups),
            "mean_jct_s": sum(x[method]["jct_s"] for x in kept) / len(kept),
        }
    for baseline in methods[1:]:
        values = [100 * (x[baseline]["jct_s"] - x["CoFlow"]["jct_s"]) / x[baseline]["jct_s"] for x in kept]
        low, high = ci95(values)
        report[f"joint_vs_{baseline}"] = {
            "mean_jct_improvement_pct": sum(values) / len(values),
            "ci95_low_pct": low,
            "ci95_high_pct": high,
            "win_rate_pct": 100 * sum(value > 0 for value in values) / len(values),
        }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
