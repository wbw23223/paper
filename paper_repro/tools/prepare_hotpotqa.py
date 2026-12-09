from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def render(titles: list[str], sentences: list[list[str]], selected: set[str] | None = None) -> str:
    blocks = []
    for title, lines in zip(titles, sentences):
        if selected is None or title in selected:
            blocks.append(f"[{title}]\n{''.join(lines).strip()}")
    return "\n\n".join(blocks)


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare natural two-option HotpotQA prompts")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--menu", required=True, type=Path)
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=12)
    args = parser.parse_args()
    rows = pq.read_table(args.input).to_pylist()
    menu, gold = [], []
    for item in rows:
        answer = item["answer"].strip()
        if len(answer.split()) > 12:
            continue
        titles, sentences = item["context"]["title"], item["context"]["sentences"]
        support_titles = set(item["supporting_facts"]["title"])
        if len(support_titles) < 2 or not support_titles.issubset(set(titles)):
            continue
        instruction = "Answer the multi-hop question using the supplied Wikipedia evidence. Return exactly: FINAL_ANSWER: \\boxed{answer}."
        question = item["question"].strip()
        compact = f"{instruction}\n\nEVIDENCE:\n{render(titles, sentences, support_titles)}\n\nQUESTION:\n{question}"
        full = f"{instruction}\n\nEVIDENCE:\n{render(titles, sentences)}\n\nQUESTION:\n{question}"
        task_id = "hotpot_" + item["id"]
        menu.append({
            "task_id": task_id, "dataset": "HotpotQA-distractor", "level": item["level"], "type": item["type"],
            "candidates": {
                "support_only": {"prompt_text": compact, "prompt_tokens": len(compact.split()), "predicted_decode_tokens": 32, "prefix_stability": 0.7, "predicted_quality": 1.0},
                "full_context": {"prompt_text": full, "prompt_tokens": len(full.split()), "predicted_decode_tokens": 32, "prefix_stability": 0.9, "predicted_quality": 1.0},
            },
        })
        gold.append({"task_id": task_id, "answers": [answer]})
        if len(menu) >= args.limit:
            break
    write_jsonl(args.menu, menu); write_jsonl(args.gold, gold)
    print(json.dumps({"tasks": len(menu), "menu": str(args.menu), "gold": str(args.gold)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
