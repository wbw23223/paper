from __future__ import annotations

import argparse
import json
from pathlib import Path


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def render(context: list[list], selected: set[str] | None = None, reverse: bool = False) -> str:
    blocks = [(title, lines) for title, lines in context if selected is None or title in selected]
    if reverse:
        blocks.reverse()
    return "\n\n".join(f"[{title}]\n{''.join(lines).strip()}" for title, lines in blocks)


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare natural 2WikiMultiHopQA options")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--menu", required=True, type=Path)
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=12)
    args = parser.parse_args()
    source = json.loads(args.input.read_text(encoding="utf-8"))
    menu, gold = [], []
    for item in source:
        answer = item["answer"].strip()
        support = {title for title, _ in item["supporting_facts"]}
        if len(support) < 2 or len(answer.split()) > 12:
            continue
        instruction = "Answer the multi-hop question using the supplied Wikipedia evidence. Return exactly: FINAL_ANSWER: \\boxed{answer}."
        question = item["question"].strip()
        short = f"{instruction}\n\nEVIDENCE:\n{render(item['context'], support)}\n\nQUESTION:\n{question}"
        full = f"{instruction}\n\nEVIDENCE:\n{render(item['context'])}\n\nQUESTION:\n{question}"
        reverse = f"{instruction}\n\nEVIDENCE:\n{render(item['context'], support, True)}\n\nQUESTION:\n{question}"
        task_id = "2wiki_" + item["_id"]
        menu.append({
            "task_id": task_id, "dataset": "2WikiMultiHopQA", "type": item["type"],
            "candidates": {
                "support_only": {"prompt_text": short, "prompt_tokens": len(short.split()), "predicted_decode_tokens": 32, "prefix_stability": 0.7, "predicted_quality": 1.0},
                "support_reverse": {"prompt_text": reverse, "prompt_tokens": len(reverse.split()), "predicted_decode_tokens": 32, "prefix_stability": 0.7, "predicted_quality": 1.0},
                "full_context": {"prompt_text": full, "prompt_tokens": len(full.split()), "predicted_decode_tokens": 32, "prefix_stability": 0.9, "predicted_quality": 1.0}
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
