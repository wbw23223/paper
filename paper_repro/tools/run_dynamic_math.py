from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from paper_repro.batch.dynamic_runner import read_workflows, run_dynamic
from paper_repro.batch.io import load_replicas, write_json
from paper_repro.tools.evaluate_math import normalize
from paper_repro.tools.prepare_math import last_boxed


METHODS = ("Option-First", "Replica-First", "COFLOW", "COFLOW_Pub")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--workflows", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    workflows = read_workflows(args.workflows)
    answer_type = str(config.get("answer_type", "math"))
    if answer_type == "pubmedqa":
        gold = {row["workflow_id"]: str(row["gold"]).strip().lower() for row in workflows}

        def predicted_answer(text: str) -> str:
            tail = text.split("FINAL_ANSWER:")[-1].lower()
            match = re.search(r"\b(yes|no|maybe)\b", tail)
            return match.group(1) if match else ""
    else:
        gold = {row["workflow_id"]: normalize(row["gold"]) for row in workflows}

        def predicted_answer(text: str) -> str:
            return normalize(last_boxed(text) or text)
    args.output.mkdir(parents=True, exist_ok=True)
    all_rows, reports, accuracy = [], [], {}
    for method in args.methods:
        rows, report = run_dynamic(workflows, load_replicas(config), method, config, args.seed)
        all_rows.extend(rows)
        finals = [row for row in rows if row["is_final"]]
        correct = sum(predicted_answer(row["output_text"]) == gold[row["workflow_id"]] for row in finals)
        accuracy[method] = {"samples": len(finals), "correct": correct, "accuracy_pct": 100.0 * correct / len(finals)}
        report["accuracy_pct"] = accuracy[method]["accuracy_pct"]
        reports.append(report)
        write_json(args.output / "progress.json", {"completed_methods": [item["method"] for item in reports], "runs": reports, "accuracy": accuracy})
    with (args.output / "raw.jsonl").open("w", encoding="utf-8") as stream:
        for row in all_rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    write_json(args.output / "accuracy.json", accuracy)
    write_json(args.output / "report.json", {"runs": reports, "accuracy": accuracy, "protocol": config.get("dynamic_protocol", {})})
    print(json.dumps({"runs": reports, "accuracy": accuracy}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
