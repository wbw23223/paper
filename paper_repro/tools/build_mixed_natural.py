from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def candidate(row: dict, names: list[str], max_prompt_tokens: int | None = None) -> dict:
    for name in names:
        if name in row["candidates"]:
            item = row["candidates"][name]
            if max_prompt_tokens is None or int(item.get("prompt_tokens", 0)) <= max_prompt_tokens:
                return dict(item)
    raise KeyError(f"none of {names} in {row['task_id']}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a balanced natural SQuAD/2Wiki cache-coupled menu")
    parser.add_argument("--squad", required=True, type=Path)
    parser.add_argument("--wiki", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--per-dataset", type=int, default=6)
    parser.add_argument("--seed", type=int, default=2201)
    parser.add_argument("--exclude-menu", type=Path)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    excluded = set()
    if args.exclude_menu:
        for row in rows(args.exclude_menu):
            task_id = row["task_id"]
            for prefix in ("squadmix_", "wikimix_"):
                if task_id.startswith(prefix): task_id = task_id[len(prefix):]
            excluded.add(task_id)
    squad = [row for row in rows(args.squad) if row["task_id"] not in excluded and any(name.startswith("context_first") for name in row["candidates"]) and any(name.startswith("question_first") for name in row["candidates"])]
    wiki = [row for row in rows(args.wiki) if row["task_id"] not in excluded and "support_only" in row["candidates"] and any(name in row["candidates"] for name in ("full_context", "support_reverse"))]
    if len(squad) < args.per_dataset or len(wiki) < args.per_dataset:
        raise ValueError(f"insufficient compatible tasks: squad={len(squad)}, wiki={len(wiki)}, requested={args.per_dataset}")
    rng.shuffle(squad); rng.shuffle(wiki)
    output = []
    for row in squad[:args.per_dataset]:
        a = candidate(row, [name for name in row["candidates"] if name.startswith("context_first")])
        b = candidate(row, [name for name in row["candidates"] if name.startswith("question_first")])
        a["prefix_stability"] = 0.90; b["prefix_stability"] = 0.10
        output.append({**row, "task_id": "squadmix_" + row["task_id"], "source_dataset": "SQuAD-v1.1", "candidates": {"cache_A": a, "cache_B": b}})
    for row in wiki[:args.per_dataset]:
        a = candidate(row, ["support_only"])
        b = candidate(row, ["full_context", "support_reverse"], max_prompt_tokens=3000)
        a["prefix_stability"] = 0.65; b["prefix_stability"] = 0.90
        output.append({**row, "task_id": "wikimix_" + row["task_id"], "source_dataset": "2WikiMultiHopQA", "candidates": {"cache_A": a, "cache_B": b}})
    rng.shuffle(output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in output), encoding="utf-8")
    print(json.dumps({"tasks": len(output), "squad": args.per_dataset, "wiki": args.per_dataset, "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
