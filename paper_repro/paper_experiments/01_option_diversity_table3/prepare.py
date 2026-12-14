from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def read_rows(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    value = json.loads(path.read_text(encoding="utf-8"))
    return value if isinstance(value, list) else list(value.get("data", []))


def canonical(row: dict, dataset: str, index: int) -> dict:
    dataset = dataset.lower()
    if dataset == "math":
        problem, gold = row.get("problem"), row.get("gold", row.get("solution"))
    elif dataset == "humaneval":
        problem = row.get("prompt")
        gold = row.get("test", "") + "\n" + row.get("entry_point", "")
    elif dataset == "pubmedqa":
        if row.get("problem"):
            problem = row["problem"]
        else:
            context = row.get("context", row.get("contexts", ""))
            if isinstance(context, dict):
                context = context.get("contexts", context.get("sentences", []))
            if isinstance(context, list):
                context = "\n".join(map(str, context))
            problem = f"CONTEXT: {context}\nQUESTION: {row.get('question', '')}"
        if not str(problem).strip() or str(problem).strip() == "CONTEXT: \nQUESTION:":
            raise ValueError(f"row {index} has an empty PubMedQA question/context")
        gold = row.get("final_decision", row.get("label", row.get("gold")))
    else:
        raise ValueError(f"unsupported dataset: {dataset}")
    if problem is None or gold is None:
        raise ValueError(f"row {index} lacks problem/gold fields for {dataset}")
    sample_id = str(row.get("workflow_id", row.get("task_id", row.get("task_id", f"{dataset}_{index:05d}"))))
    return {"workflow_id": sample_id, "problem": str(problem), "gold": str(gold),
            "arrival_s": 0.0, "quality_target": 0.0, "dataset": dataset}


def main() -> int:
    p = argparse.ArgumentParser(description="Create deterministic, ID-only-splittable Table III manifests")
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--dataset", required=True, choices=("math", "humaneval", "pubmedqa"))
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--count", required=True, type=int)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--exclude-ids", type=Path)
    args = p.parse_args()
    rows = [canonical(row, args.dataset, i) for i, row in enumerate(read_rows(args.input))]
    excluded = set()
    if args.exclude_ids:
        excluded = {line.strip() for line in args.exclude_ids.read_text(encoding="utf-8").splitlines() if line.strip()}
    rows = [row for row in rows if row["workflow_id"] not in excluded]
    random.Random(args.seed).shuffle(rows)
    if len(rows) < args.count:
        raise ValueError(f"requested {args.count} rows, only {len(rows)} available")
    selected = rows[:args.count]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in selected), encoding="utf-8")
    print(json.dumps({"dataset": args.dataset, "count": len(selected), "seed": args.seed, "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
