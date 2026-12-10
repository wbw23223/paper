from __future__ import annotations

import argparse
import json
import queue
import statistics
import threading
from pathlib import Path

from paper_repro.backends import GenerationRequest, create_backend
from paper_repro.tools.evaluate_math import normalize


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, values: list[dict]) -> None:
    path.write_text("".join(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n" for value in values), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-seed quality profiling for shared-prefix MATH options")
    parser.add_argument("--backend-config", required=True, type=Path)
    parser.add_argument("--menu", required=True, type=Path)
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--prefixes", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103])
    parser.add_argument("--max-tokens", type=int, default=1024)
    args = parser.parse_args()
    cfg = json.loads(args.backend_config.read_text(encoding="utf-8"))
    menu = rows(args.menu)
    gold = {row["task_id"]: normalize(row["gold"]) for row in rows(args.gold)}
    prefix_data = json.loads(args.prefixes.read_text(encoding="utf-8"))
    families = sorted(prefix_data["prefixes"])
    endpoints = cfg["endpoints"]
    backends = [create_backend(
        cfg["kind"], endpoint, cfg.get("api_key", "EMPTY"), cfg.get("timeout_s", 600), cfg.get("retries", 1),
        chat_template_kwargs=cfg.get("chat_template_kwargs"),
    ) for endpoint in endpoints]
    prefix_tokens = {}
    for index, backend in enumerate(backends):
        backend.flush_cache()
        family = families[index % len(families)]
        result = backend.generate(GenerationRequest(
            prompt=prefix_data["prefixes"][family], model=cfg["model"], max_tokens=1,
            temperature=0.0, top_p=1.0, seed=args.seeds[0], stream=cfg.get("stream", True),
        ))
        prefix_tokens.setdefault(family, []).append(int(result.prompt_tokens or 0))

    jobs: queue.Queue = queue.Queue()
    for task in menu:
        for family, option in task["candidates"].items():
            for seed in args.seeds:
                jobs.put((task, family, option, seed))
    profile = []
    lock = threading.Lock()

    def worker(replica_id: int) -> None:
        backend = backends[replica_id]
        while True:
            try:
                task, family, option, seed = jobs.get_nowait()
            except queue.Empty:
                return
            try:
                result = backend.generate(GenerationRequest(
                    prompt=option["prompt_text"], model=cfg["model"], max_tokens=args.max_tokens,
                    temperature=0.0, top_p=1.0, seed=seed, stream=cfg.get("stream", True),
                ))
                prediction = normalize(result.text)
                correct = prediction == gold.get(task["task_id"])
                row = {
                    "task_id": task["task_id"], "candidate_id": family, "seed": seed,
                    "correct": correct, "prediction": prediction, "gold": gold.get(task["task_id"]),
                    "jct_s": result.latency_s, "ttft_s": result.ttft_s,
                    "prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens,
                    "cached_tokens": result.cached_tokens, "replica": replica_id, "error": None,
                }
            except Exception as exc:
                row = {"task_id": task["task_id"], "candidate_id": family, "seed": seed, "correct": False, "error": repr(exc), "replica": replica_id}
            with lock:
                profile.append(row)
            jobs.task_done()

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(len(backends))]
    for thread in threads: thread.start()
    for thread in threads: thread.join()

    grouped = {}
    for row in profile:
        grouped.setdefault((row["task_id"], row["candidate_id"]), []).append(row)
    feasible = []
    for task in menu:
        candidates = {}
        for family, option in task["candidates"].items():
            samples = grouped.get((task["task_id"], family), [])
            if len(samples) == len(args.seeds) and all(sample["correct"] for sample in samples):
                successful = [sample for sample in samples if not sample.get("error")]
                completion = statistics.median(max(1, int(sample["completion_tokens"] or 1)) for sample in successful)
                decode_time = statistics.median(max(0.001, sample["jct_s"] - (sample["ttft_s"] or 0.0)) for sample in successful)
                candidates[family] = {
                    **option,
                    "predicted_decode_tokens": round(completion),
                    "decode_time_s": decode_time,
                    "stable_quality_seeds": args.seeds,
                }
        if len(candidates) >= 2:
            reference = statistics.median(
                sample["jct_s"] for family in candidates for sample in grouped[(task["task_id"], family)]
            )
            feasible.append({**task, "reference_jct_s": reference, "candidates": candidates})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "profile.jsonl", sorted(profile, key=lambda row: (row["task_id"], row["candidate_id"], row["seed"])))
    write_jsonl(args.output_dir / "feasible_menu.jsonl", feasible)
    summary = {
        "candidate_tasks": len(menu), "stable_tasks": len(feasible), "requests": len(profile),
        "correct_requests": sum(row["correct"] for row in profile), "seeds": args.seeds,
        "prefix_tokens": {family: round(statistics.median(values)) for family, values in prefix_tokens.items()},
        "families": families,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
