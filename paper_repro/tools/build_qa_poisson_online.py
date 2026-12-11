from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def examples() -> str:
    return "\n".join((
        "Example passage: Ada was born in London. Question: Where was Ada born? Answer: FINAL_ANSWER: \\boxed{London}.",
        "Example passage: The bridge opened in 1984. Question: When did it open? Answer: FINAL_ANSWER: \\boxed{1984}.",
        "Example passage: A wrote B, and B was published in Paris. Question: Where was B published? Answer: FINAL_ANSWER: \\boxed{Paris}.",
    ))


INSTRUCTIONS = {
    "Direct": "Answer the question from the evidence. Be concise. Finish with FINAL_ANSWER: \\boxed{answer}.",
    "CoT": "Read the evidence, connect the relevant facts, reason briefly, and finish with FINAL_ANSWER: \\boxed{answer}.",
    "FewShot": "Follow these examples, then answer the target question.\n" + examples() + "\nFinish with FINAL_ANSWER: \\boxed{answer}.",
    "Verify": "Find an answer in the evidence, check it against the question and source text, then finish with FINAL_ANSWER: \\boxed{answer}.",
}


def squad_rows(path: Path, limit: int) -> list[tuple[str, str, str, list[str]]]:
    data = json.loads(path.read_text(encoding="utf-8"))["data"]
    selected = []
    for article in data:
        for paragraph in article["paragraphs"]:
            context = paragraph["context"].strip()
            if not 80 <= len(context.split()) <= 500:
                continue
            for qa in paragraph["qas"][:4]:
                answers = list(dict.fromkeys(answer["text"].strip() for answer in qa.get("answers", []) if answer["text"].strip()))
                if answers:
                    selected.append(("squad_" + qa["id"], context, qa["question"].strip(), answers))
                    if len(selected) == limit:
                        return selected
    raise ValueError(f"only {len(selected)} suitable SQuAD rows")


def wiki_rows(path: Path, limit: int) -> list[tuple[str, str, str, list[str]]]:
    selected = []
    for item in json.loads(path.read_text(encoding="utf-8")):
        answer = item.get("answer", "").strip()
        if not answer or len(answer.split()) > 12:
            continue
        evidence = "\n\n".join(
            f"[{title}] " + " ".join(sentences)
            for title, sentences in item["context"]
        )
        if not 50 <= len(evidence.split()) <= 1200:
            continue
        selected.append(("2wiki_" + item["_id"], evidence, item["question"].strip(), [answer]))
        if len(selected) == limit:
            return selected
    raise ValueError(f"only {len(selected)} suitable 2Wiki rows")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build cold-start Poisson QA trace with four options per question")
    parser.add_argument("--dataset", choices=("squad", "2wiki"), required=True)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--backend-config", required=True, type=Path)
    parser.add_argument("--output-menu", required=True, type=Path)
    parser.add_argument("--output-gold", required=True, type=Path)
    parser.add_argument("--output-config", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=250)
    parser.add_argument("--replicas", type=int, default=8)
    parser.add_argument("--arrival-rate", type=float, default=1.6)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()
    source = squad_rows(args.input, args.limit) if args.dataset == "squad" else wiki_rows(args.input, args.limit)
    rng = random.Random(args.seed)
    arrivals = []
    elapsed = 0.0
    for index in range(len(source)):
        if index:
            elapsed += rng.expovariate(args.arrival_rate)
        arrivals.append(round(elapsed, 6))
    menu, gold = [], []
    for (task_id, evidence, question, answers), arrival in zip(source, arrivals):
        candidates = {}
        for name, instruction in INSTRUCTIONS.items():
            # Shared instruction/evidence are before the question.  SQuAD's
            # paragraph clusters can thereby build physical prefix cache.
            prompt = instruction + "\n\nEVIDENCE:\n" + evidence + "\n\nQUESTION:\n" + question
            candidates[name] = {
                "prompt_text": prompt, "prompt_tokens": len(prompt.split()),
                "predicted_decode_tokens": 48, "decode_time_s": 0.96,
                "predicted_quality": 1.0, "post_jct_s": 0.0,
                # Option-wide cache state must not claim that one paragraph
                # makes a different paragraph's evidence reusable.
                "cache_prefix_tokens": len(instruction.split()),
            }
        menu.append({
            "task_id": task_id, "workflow_id": task_id, "dataset": args.dataset,
            "arrival_s": arrival, "reference_jct_s": 30.0, "deferral_cost_s": 0.1,
            "quality_target": 0.0, "candidates": candidates,
        })
        gold.append({"task_id": task_id, "answers": answers})
    config = json.loads(args.backend_config.read_text(encoding="utf-8"))
    endpoints = config["endpoints"][:args.replicas]
    if len(endpoints) != args.replicas:
        raise ValueError("not enough backend endpoints")
    config.update({
        "endpoints": endpoints, "workers": args.replicas,
        "replicas": [{"queue_wait_s": 0.0, "service_budget_s": 4.8, "cached_prefix_tokens": {}} for _ in endpoints],
        "service_budget_s": 4.8, "prefill_s_per_token": 0.001,
        "admission_margin_s": 0.01, "allow_empty_cache_state": True,
        "cache_prewarm_prompts": [], "reset_cache_per_method": True,
        "background_load": [], "max_tokens": 128,
        "online_poisson": {"dataset": args.dataset, "arrival_rate_rps": args.arrival_rate,
                           "seed": args.seed, "tasks": len(menu), "initial_cache": "empty",
                           "natural_cache_only": True, "global_barrier": False},
    })
    write_jsonl(args.output_menu, menu)
    write_jsonl(args.output_gold, gold)
    args.output_config.parent.mkdir(parents=True, exist_ok=True)
    args.output_config.write_text(json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"dataset": args.dataset, "tasks": len(menu), "trace_duration_s": elapsed,
                      "replicas": args.replicas, "options_per_task": len(INSTRUCTIONS)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
