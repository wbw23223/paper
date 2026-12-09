from __future__ import annotations

import argparse
import json
from pathlib import Path

from paper_repro.models import Workflow
from paper_repro.real_runner import doctor, run_real
from paper_repro.real_workload import load_menu
from paper_repro.tools.evaluate_math import normalize


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def profile(menu_path: Path, gold_path: Path, backend_config: dict, output_dir: Path, limit: int, seed: int) -> dict:
    reports = doctor(backend_config)
    if not all(item["ok"] for item in reports):
        raise RuntimeError("backend preflight failed: " + json.dumps(reports))
    workflows = load_menu(menu_path, "MATH")[:limit]
    gold = {str(row["task_id"]): normalize(row["gold"]) for row in load_jsonl(gold_path)}
    expanded = []
    for workflow in workflows:
        for option in workflow.options:
            expanded.append(Workflow(f"{workflow.workflow_id}::{option.name}", workflow.dataset, workflow.arrival_s, (option,)))
    results = run_real(expanded, "Static", seed, backend_config, quality_slack=0.0)

    profile_rows = []
    correct = {}
    for result in results:
        task_id, option_name = result.workflow_id.rsplit("::", 1)
        prediction = normalize(result.output_text)
        is_correct = result.error is None and prediction is not None and prediction == gold.get(task_id)
        correct[(task_id, option_name)] = is_correct
        profile_rows.append({
            "task_id": task_id, "candidate_id": option_name, "correct": is_correct,
            "prediction": prediction, "gold": gold.get(task_id), "error": result.error,
            "jct_s": result.jct_s, "ttft_s": result.ttft_s,
            "prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens,
            "cached_tokens": result.cached_tokens, "replica": result.replica,
        })

    raw_menu = {str(row["task_id"]): row for row in load_jsonl(menu_path)}
    feasible_rows = []
    skipped = []
    for workflow in workflows:
        source = raw_menu[workflow.workflow_id]
        feasible = {
            name: {**candidate, "predicted_quality": 1.0, "profile_correct": True}
            for name, candidate in source["candidates"].items()
            if correct.get((workflow.workflow_id, name), False)
        }
        if len(feasible) >= 2:
            feasible_rows.append({**source, "candidates": feasible, "quality_profile_seed": seed})
        else:
            skipped.append({"task_id": workflow.workflow_id, "feasible_options": sorted(feasible)})

    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "option_profile.jsonl", profile_rows)
    write_jsonl(output_dir / "feasible_menu.jsonl", feasible_rows)
    write_jsonl(output_dir / "skipped_tasks.jsonl", skipped)
    summary = {
        "tasks_profiled": len(workflows), "option_requests": len(results),
        "request_failures": sum(result.error is not None for result in results),
        "correct_option_outputs": sum(row["correct"] for row in profile_rows),
        "tasks_with_at_least_two_feasible_options": len(feasible_rows),
        "tasks_skipped": len(skipped), "seed": seed,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile every MATH option and build a task-specific quality-feasible menu")
    parser.add_argument("--backend-config", required=True, type=Path)
    parser.add_argument("--menu", required=True, type=Path)
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()
    backend = json.loads(args.backend_config.read_text(encoding="utf-8"))
    print(json.dumps(profile(args.menu, args.gold, backend, args.output_dir, args.limit, args.seed), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
