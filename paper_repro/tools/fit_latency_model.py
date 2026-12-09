from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def fit(points: list[tuple[float, float]]) -> tuple[float, float]:
    xbar = statistics.fmean(x for x, _ in points); ybar = statistics.fmean(y for _, y in points)
    denom = sum((x - xbar) ** 2 for x, _ in points)
    slope = sum((x - xbar) * (y - ybar) for x, y in points) / denom if denom else 0.0
    return max(0.0, ybar - slope * xbar), max(0.0, slope)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit independent cached/uncached latency estimates")
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--menu", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    profile = rows(args.profile)
    source = rows(args.menu)
    by_candidate = {(x["task_id"], x["candidate_id"]): x for x in profile if x.get("correct")}
    points = [(float(x.get("prompt_tokens") or 0), float(x["jct_s"])) for x in profile if x.get("correct")]
    base, per_token = fit(points)
    for task in source:
        for name, option in task["candidates"].items():
            measured = by_candidate.get((task["task_id"], name))
            uncached = float(measured["jct_s"]) if measured else base + per_token * option["prompt_tokens"]
            # Prefix-stability is the independently declared reusable share;
            # retain measured fixed overhead and scale only the token term.
            reuse = float(option.get("prefix_stability", 0.0))
            option["uncached_service_s"] = uncached
            option["cached_service_s"] = base + per_token * option["prompt_tokens"] * (1.0 - reuse)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in source), encoding="utf-8")
    print(json.dumps({"base_s": base, "per_token_s": per_token, "points": len(points), "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
