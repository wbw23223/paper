from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from paper_repro.backends import GenerationRequest, create_backend


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def fit(points: list[tuple[float, float]]) -> tuple[float, float]:
    if len(points) < 2:
        return (statistics.fmean(y for _, y in points), 0.0)
    # Collapse repeated measurements at the same prompt length before fitting so
    # that one noisy task/repeat cannot dominate the latency curve.
    by_x: dict[float, list[float]] = defaultdict(list)
    for x, y in points:
        by_x[x].append(y)
    collapsed = [(x, statistics.median(ys)) for x, ys in sorted(by_x.items())]
    if len(collapsed) < 2:
        return (collapsed[0][1], 0.0)
    xb = statistics.fmean(x for x, _ in collapsed)
    yb = statistics.fmean(y for _, y in collapsed)
    denom = sum((x - xb) ** 2 for x, _ in collapsed)
    slope = sum((x - xb) * (y - yb) for x, y in collapsed) / denom if denom else 0.0
    if slope <= 0.0:
        # A non-negative slope constrained fit has its optimum at slope=0.  Its
        # intercept must then be recomputed as mean(y); retaining the
        # unconstrained negative-slope intercept systematically overestimates
        # service time for every evaluation prompt.
        return (yb, 0.0)
    return max(0.0, yb - slope * xb), slope


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure cold/warm option TTFT on an independent calibration split")
    parser.add_argument("--backend-config", required=True, type=Path)
    parser.add_argument("--calibration-menu", required=True, type=Path)
    parser.add_argument("--evaluation-menu", required=True, type=Path)
    parser.add_argument("--output-menu", required=True, type=Path)
    parser.add_argument("--output-profile", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    cfg = json.loads(args.backend_config.read_text(encoding="utf-8"))
    backend = create_backend(cfg["kind"], cfg["endpoints"][0], cfg.get("api_key", "EMPTY"), cfg.get("timeout_s", 600), cfg.get("retries", 1), chat_template_kwargs=cfg.get("chat_template_kwargs"))
    measured, grouped = [], defaultdict(lambda: {"cold": [], "warm": []})
    for task in rows(args.calibration_menu):
        dataset = task.get("source_dataset", task.get("dataset", "unknown"))
        for name, option in task["candidates"].items():
            prompt = option["prompt_text"]; tokens = int(option["prompt_tokens"])
            for repeat in range(args.repeats):
                backend.flush_cache()
                req = GenerationRequest(prompt=prompt, model=cfg["model"], max_tokens=1, temperature=0.0, top_p=1.0, seed=2301 + repeat, stream=True)
                cold = backend.generate(req); warm = backend.generate(req)
                cold_s = cold.ttft_s if cold.ttft_s is not None else cold.latency_s
                warm_s = warm.ttft_s if warm.ttft_s is not None else warm.latency_s
                grouped[(dataset, name)]["cold"].append((tokens, cold_s)); grouped[(dataset, name)]["warm"].append((tokens, warm_s))
                measured.append({"task_id": task["task_id"], "dataset": dataset, "candidate_id": name, "prompt_tokens": tokens, "repeat": repeat, "cold_ttft_s": cold_s, "warm_ttft_s": warm_s})
    models = {}
    for key, values in grouped.items():
        cold_base, cold_slope = fit(values["cold"]); warm_base, warm_slope = fit(values["warm"])
        models[key] = {"cold_base_s": cold_base, "cold_per_token_s": cold_slope, "warm_base_s": warm_base, "warm_per_token_s": warm_slope, "samples": len(values["cold"])}
    evaluation = rows(args.evaluation_menu)
    for task in evaluation:
        dataset = task.get("source_dataset", task.get("dataset", "unknown"))
        for name, option in task["candidates"].items():
            model = models[(dataset, name)]; tokens = int(option["prompt_tokens"])
            option["uncached_service_s"] = model["cold_base_s"] + model["cold_per_token_s"] * tokens
            option["cached_service_s"] = model["warm_base_s"] + model["warm_per_token_s"] * tokens
    args.output_menu.parent.mkdir(parents=True, exist_ok=True)
    args.output_menu.write_text("".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in evaluation), encoding="utf-8")
    args.output_profile.parent.mkdir(parents=True, exist_ok=True)
    args.output_profile.write_text(json.dumps({"models": {"|".join(k): v for k, v in models.items()}, "measurements": measured}, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"calibration_tasks": len(rows(args.calibration_menu)), "measurements": len(measured), "models": {"|".join(k): v for k, v in models.items()}}, indent=2))
    return 0


if __name__ == "__main__": raise SystemExit(main())
