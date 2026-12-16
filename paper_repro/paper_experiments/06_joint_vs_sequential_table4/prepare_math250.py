from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from paper_repro.batch.dynamic_runner import Workflow, materialize


def main() -> int:
    parser = argparse.ArgumentParser(description="Freeze 250 four-stage MATH replay tasks")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quality-target", type=float, default=0.95)
    args = parser.parse_args()

    profile = json.loads(
        (args.root / "data/replay_frozen/measured_profile.json").read_text(encoding="utf-8")
    )
    measured = profile["dataset_profiles"]["math"]
    histories = json.loads(
        (args.root / "data/replay_frozen/math250.histories.json").read_text(encoding="utf-8")
    )
    gold = [
        json.loads(line)
        for line in (args.root / "prepared/math250_full_gold.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(histories) != 250 or len(gold) != 250:
        raise ValueError(f"expected 250 histories and problems; got {len(histories)}, {len(gold)}")

    tokenizer = AutoTokenizer.from_pretrained(profile["model"], trust_remote_code=True)
    rows = []
    for problem in gold:
        workflow_id = problem["task_id"]
        history = histories[workflow_id]
        if len(history) != 4:
            raise ValueError(f"{workflow_id}: expected four frozen stage outputs")
        for stage in range(4):
            view = Workflow(
                workflow_id,
                problem["problem"],
                problem["gold"],
                0.0,
                args.quality_target,
                "math",
                stage,
                list(history[:stage]),
            )
            task = materialize(
                view,
                tokenizer,
                measured["stage_specs"],
                measured["profiled_decode_tokens"],
                measured["profiled_service_s"],
                workflow_label=measured["workflow_label"],
            )
            rows.append({
                "task_id": task.task_id,
                "workflow_id": workflow_id,
                "dataset": "math",
                "source_dataset": "math",
                "arrival_s": 0.0,
                "stage": stage,
                "quality_target": args.quality_target,
                "reference_jct_s": task.reference_jct_s,
                "deferral_cost_s": task.deferral_cost_s,
                "options": [
                    {
                        "name": option.name,
                        "prompt": option.prompt,
                        "prompt_tokens": option.prompt_tokens,
                        "decode_tokens": option.decode_tokens,
                        "predicted_quality": option.predicted_quality,
                        "post_jct_s": option.post_jct_s,
                        "decode_time_s": option.decode_time_s,
                        "prompt_ids": list(option.metadata["prompt_ids"]),
                        "stage": stage,
                    }
                    for option in task.options
                ],
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    print(json.dumps({"workflows": len(gold), "stage_tasks": len(rows)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
