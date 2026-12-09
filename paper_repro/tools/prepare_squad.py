from __future__ import annotations

import argparse
import json
from pathlib import Path


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare a paragraph-clustered SQuAD workload")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--menu", required=True, type=Path)
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--paragraphs", type=int, default=3)
    parser.add_argument("--questions-per-paragraph", type=int, default=4)
    parser.add_argument("--selection", choices=("first", "longest"), default="first")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))["data"]
    menu, gold = [], []
    paragraphs = [
        paragraph for article in data for paragraph in article["paragraphs"]
        if len(paragraph["qas"]) >= args.questions_per_paragraph
        and 90 <= len(paragraph["context"].split()) <= 700
    ]
    if args.selection == "longest":
        paragraphs.sort(key=lambda item: len(item["context"].split()), reverse=True)
    cluster = 0
    for paragraph in paragraphs:
            context, qas = paragraph["context"].strip(), paragraph["qas"]
            words = len(context.split())
            if len(qas) < args.questions_per_paragraph or not 90 <= words <= 700:
                continue
            for qa in qas[:args.questions_per_paragraph]:
                question = qa["question"].strip()
                common = "Answer using only the supplied Wikipedia passage. Return exactly: FINAL_ANSWER: \\boxed{answer}."
                context_first = f"{common}\n\nPASSAGE:\n{context}\n\nQUESTION:\n{question}"
                question_first = f"{common}\n\nQUESTION:\n{question}\n\nPASSAGE:\n{context}"
                task_id = "squad_" + qa["id"]
                menu.append({
                    "task_id": task_id, "dataset": "SQuAD-v1.1", "cluster_id": f"paragraph_{cluster}",
                    "candidates": {
                        f"context_first_p{cluster}": {"prompt_text": context_first, "prompt_tokens": len(context_first.split()), "predicted_decode_tokens": 32, "prefix_stability": 0.9, "predicted_quality": 1.0},
                        f"question_first_p{cluster}": {"prompt_text": question_first, "prompt_tokens": len(question_first.split()), "predicted_decode_tokens": 32, "prefix_stability": 0.1, "predicted_quality": 1.0},
                    },
                })
                gold.append({"task_id": task_id, "answers": [item["text"] for item in qa["answers"]]})
            cluster += 1
            if cluster >= args.paragraphs:
                write_jsonl(args.menu, menu); write_jsonl(args.gold, gold)
                print(json.dumps({"paragraphs": cluster, "tasks": len(menu), "menu": str(args.menu), "gold": str(args.gold)}, indent=2))
                return 0
    raise RuntimeError("not enough suitable paragraphs")


if __name__ == "__main__":
    raise SystemExit(main())
