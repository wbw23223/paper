from __future__ import annotations

import argparse
import json
import re
import string
from pathlib import Path

from paper_repro.models import Workflow
from paper_repro.real_runner import doctor, run_real
from paper_repro.real_workload import load_menu
from paper_repro.tools.evaluate_math import last_boxed


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def normalize(text: str | None) -> str:
    value = last_boxed(text or "") or (text or "")
    value = value.lower().translate(str.maketrans("", "", string.punctuation))
    value = re.sub(r"\b(a|an|the)\b", " ", value)
    return " ".join(value.split())


def write(path: Path, data: list[dict]) -> None:
    path.write_text("".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in data), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend-config", required=True, type=Path)
    parser.add_argument("--menu", required=True, type=Path)
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=2060)
    parser.add_argument("--dataset", default="SQuAD-v1.1")
    args = parser.parse_args()
    backend = json.loads(args.backend_config.read_text(encoding="utf-8"))
    health = doctor(backend)
    if not all(item["ok"] for item in health): raise RuntimeError(health)
    workflows = load_menu(args.menu, args.dataset)
    answers = {item["task_id"]: {normalize(answer) for answer in item["answers"]} for item in rows(args.gold)}
    expanded = [Workflow(f"{w.workflow_id}::{o.name}", w.dataset, w.arrival_s, (o,)) for w in workflows for o in w.options]
    results = run_real(expanded, "Static", args.seed, backend, 0.0)
    correct, profile = {}, []
    for result in results:
        task_id, option = result.workflow_id.rsplit("::", 1)
        prediction = normalize(result.output_text)
        ok = not result.error and prediction in answers[task_id]
        correct[(task_id, option)] = ok
        profile.append({"task_id": task_id, "candidate_id": option, "correct": ok, "prediction": prediction, "answers": sorted(answers[task_id]), "jct_s": result.jct_s, "ttft_s": result.ttft_s, "prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens, "replica": result.replica, "error": result.error})
    source = {item["task_id"]: item for item in rows(args.menu)}
    feasible, skipped = [], []
    for workflow in workflows:
        row = source[workflow.workflow_id]
        candidates = {name: {**candidate, "profile_correct": True} for name, candidate in row["candidates"].items() if correct.get((workflow.workflow_id, name))}
        if len(candidates) >= 2: feasible.append({**row, "candidates": candidates})
        else: skipped.append({"task_id": workflow.workflow_id, "feasible_options": sorted(candidates)})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write(args.output_dir / "option_profile.jsonl", profile); write(args.output_dir / "feasible_menu.jsonl", feasible); write(args.output_dir / "skipped_tasks.jsonl", skipped)
    summary = {"tasks_profiled": len(workflows), "option_requests": len(results), "correct_option_outputs": sum(item["correct"] for item in profile), "tasks_with_two_feasible_options": len(feasible), "tasks_skipped": len(skipped), "request_failures": sum(bool(result.error) for result in results)}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
