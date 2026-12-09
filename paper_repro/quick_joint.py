from __future__ import annotations

import json
import random
import statistics
from dataclasses import replace
from pathlib import Path

from .backends import GenerationRequest, create_backend
from .models import Result, Workflow
from .real_runner import doctor, run_real


METHODS = ("CoFlow-Sequential", "CoFlow")


def validate(workflows: list[Workflow], backend_config: dict) -> None:
    if len(backend_config.get("endpoints", [])) < 2:
        raise ValueError("joint-benefit experiment needs at least two replica endpoints")
    if not workflows:
        raise ValueError("workload is empty")
    bad = [w.workflow_id for w in workflows if len(w.options) < 2]
    if bad:
        raise ValueError(f"every workflow needs >=2 options; first invalid id: {bad[0]}")
    if backend_config.get("temperature", 0.0) != 0.0:
        raise ValueError("use temperature=0 for a paired latency comparison")


def warm_up(backend_config: dict, count: int) -> None:
    if count <= 0:
        return
    request = GenerationRequest(
        prompt="Warm-up request. Reply with OK.", model=backend_config["model"],
        max_tokens=8, temperature=0.0, top_p=1.0,
        stream=backend_config.get("stream", True),
    )
    for endpoint in backend_config["endpoints"]:
        backend = create_backend(
            backend_config["kind"], endpoint, backend_config.get("api_key", "EMPTY"),
            backend_config.get("timeout_s", 600), backend_config.get("retries", 2),
            chat_template_kwargs=backend_config.get("chat_template_kwargs"),
        )
        for _ in range(count):
            backend.generate(request)


def run_quick_joint(workflows: list[Workflow], backend_config: dict, output: Path, rounds: int = 3, limit: int = 24, seed: int = 11, quality_slack: float = 0.02, warmup: int = 1) -> dict:
    validate(workflows, backend_config)
    reports = doctor(backend_config)
    if not all(x["ok"] for x in reports):
        raise RuntimeError("backend preflight failed: " + json.dumps(reports))
    warm_up(backend_config, warmup)
    output.mkdir(parents=True, exist_ok=True)

    selected = list(workflows[:limit])
    all_rows: list[Result] = []
    for round_index in range(rounds):
        rng = random.Random(seed + round_index)
        trace = list(selected)
        rng.shuffle(trace)
        # AB/BA crossover counters gradual thermal/cache drift.
        order = METHODS if round_index % 2 == 0 else tuple(reversed(METHODS))
        for method in order:
            rows = run_real(trace, method, seed + round_index, backend_config, quality_slack)
            all_rows.extend(replace(row, experiment="quick_joint_real", workflow_id=f"r{round_index}:{row.workflow_id}") for row in rows)

    report = paired_report(all_rows, seed)
    write_quick_outputs(output, all_rows, report, backend_config, rounds, limit, seed)
    return report


def paired_report(rows: list[Result], seed: int) -> dict:
    valid = [r for r in rows if not r.error]
    failures = len(rows) - len(valid)
    by_key = {(r.workflow_id, r.method): r for r in valid}
    pairs = []
    for workflow_id in sorted({r.workflow_id for r in valid}):
        seq = by_key.get((workflow_id, "CoFlow-Sequential"))
        joint = by_key.get((workflow_id, "CoFlow"))
        if seq and joint:
            pairs.append((seq, joint))
    if not pairs:
        raise RuntimeError("no complete Sequential/Joint pairs")

    jct_gain = [100.0 * (s.jct_s - j.jct_s) / s.jct_s for s, j in pairs if s.jct_s > 0]
    ttft_gain = [100.0 * (s.ttft_s - j.ttft_s) / s.ttft_s for s, j in pairs if s.ttft_s > 0]
    option_diff = [s.option != j.option for s, j in pairs]
    replica_diff = [s.replica != j.replica for s, j in pairs]
    low, high = bootstrap_ci(jct_gain, seed)
    return {
        "pairs": len(pairs), "failures": failures,
        "sequential_mean_jct_s": statistics.fmean(s.jct_s for s, _ in pairs),
        "joint_mean_jct_s": statistics.fmean(j.jct_s for _, j in pairs),
        "mean_jct_improvement_pct": statistics.fmean(jct_gain),
        "jct_improvement_ci95_low_pct": low,
        "jct_improvement_ci95_high_pct": high,
        "joint_jct_win_rate_pct": 100.0 * sum(j.jct_s < s.jct_s for s, j in pairs) / len(pairs),
        "mean_ttft_improvement_pct": statistics.fmean(ttft_gain),
        "option_selection_diff_pct": 100.0 * sum(option_diff) / len(option_diff),
        "replica_selection_diff_pct": 100.0 * sum(replica_diff) / len(replica_diff),
        "sequential_mean_scheduler_ms": statistics.fmean(s.scheduler_overhead_ms for s, _ in pairs),
        "joint_mean_scheduler_ms": statistics.fmean(j.scheduler_overhead_ms for _, j in pairs),
    }


def bootstrap_ci(values: list[float], seed: int, samples: int = 2000) -> tuple[float, float]:
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choice(values) for _ in values) for _ in range(samples))
    return means[int(0.025 * samples)], means[int(0.975 * samples)]


def write_quick_outputs(output: Path, rows: list[Result], report: dict, backend_config: dict, rounds: int, limit: int, seed: int) -> None:
    with (output / "raw.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row.asdict(), sort_keys=True) + "\n")
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    lines = ["# Quick real-system joint-decision experiment", ""]
    for key, value in report.items():
        lines.append(f"- {key}: `{value:.4f}`" if isinstance(value, float) else f"- {key}: `{value}`")
    lines += ["", "Positive improvement means Joint is faster than Sequential.", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    safe_backend = {k: v for k, v in backend_config.items() if k != "api_key"}
    manifest = {"backend": safe_backend, "rounds": rounds, "limit": limit, "seed": seed, "methods": METHODS}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

