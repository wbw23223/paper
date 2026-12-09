from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def last_boxed(text: str) -> str | None:
    marker = r"\boxed{"
    found = []
    start = 0
    while True:
        pos = text.find(marker, start)
        if pos < 0:
            break
        left = pos + len(marker)
        depth = 1
        index = left
        while index < len(text) and depth:
            if text[index] == "{": depth += 1
            elif text[index] == "}": depth -= 1
            index += 1
        if depth == 0:
            found.append(text[left:index - 1].strip())
        start = left
    return found[-1] if found else None


def prompts(problem: str) -> dict[str, str]:
    contract = "Give the final answer exactly as FINAL_ANSWER: \\boxed{...}."
    return {
        "C1_append_only": f"Solve this mathematics problem carefully.\n\n{problem}\n\n{contract}",
        "C2_stable_prefix": f"You are a rigorous mathematics solver. Show concise reasoning, verify the result, and obey the output contract.\n\nProblem:\n{problem}\n\n{contract}",
        "C3_reorder": f"Problem:\n{problem}\n\nFirst solve it, then independently check the answer. {contract}",
        "C4_rewrite": f"Find the answer efficiently. {problem}\n{contract}",
    }


def prepare(source: Path, menu: Path, gold: Path, limit: int, seed: int) -> dict:
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    rng = random.Random(seed); rng.shuffle(rows)
    if limit > 0: rows = rows[:limit]
    menu.parent.mkdir(parents=True, exist_ok=True); gold.parent.mkdir(parents=True, exist_ok=True)
    kept = skipped = corrected = 0
    with menu.open("w", encoding="utf-8") as menu_out, gold.open("w", encoding="utf-8") as gold_out:
        for row in rows:
            answer = last_boxed(row.get("raw_solution", "")) or row.get("gold")
            problem = row.get("raw_problem") or row.get("problem")
            if not answer or not problem:
                skipped += 1; continue
            if str(answer).strip() != str(row.get("gold", "")).strip(): corrected += 1
            candidates = {}
            for name, prompt in prompts(problem).items():
                candidates[name] = {
                    "prompt_text": prompt,
                    "prompt_tokens": max(1, len(prompt.split())),
                    "predicted_decode_tokens": 192,
                    "prefix_stability": 0.75 if name == "C2_stable_prefix" else (0.45 if name == "C1_append_only" else 0.1),
                    "predicted_quality": 1.0
                }
            task_id = str(row.get("task_id", kept))
            menu_out.write(json.dumps({"task_id": task_id, "dataset": "MATH", "candidates": candidates}, ensure_ascii=False) + "\n")
            gold_out.write(json.dumps({"task_id": task_id, "gold": answer, "problem": problem, "raw_solution": row.get("raw_solution", "")}, ensure_ascii=False) + "\n")
            kept += 1
    return {"source_rows": len(rows), "kept": kept, "skipped": skipped, "corrected_gold": corrected, "menu": str(menu), "gold": str(gold)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--menu", required=True, type=Path)
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=48)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    print(json.dumps(prepare(args.input, args.menu, args.gold, args.limit, args.seed), indent=2))
    return 0


if __name__ == "__main__": raise SystemExit(main())
