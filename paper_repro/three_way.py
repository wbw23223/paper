from __future__ import annotations

import json
import random
import statistics
from dataclasses import replace
from pathlib import Path

from .models import Result, Workflow
from .backends import GenerationRequest, create_backend
from .quick_joint import bootstrap_ci, validate, warm_up
from .real_runner import doctor, run_real


METHODS = ("CoFlow-Sequential", "CoFlow-Replica-First", "CoFlow")


def prepare_asymmetric_cache(workflows: list[Workflow], backend_config: dict) -> None:
    mapping = backend_config.get("cache_prewarm_options")
    if not mapping:
        return
    for endpoint_index, option_name in enumerate(mapping):
        if endpoint_index >= len(backend_config["endpoints"]) or not option_name:
            continue
        backend = create_backend(
            backend_config["kind"], backend_config["endpoints"][endpoint_index],
            backend_config.get("api_key", "EMPTY"), backend_config.get("timeout_s", 600),
            backend_config.get("retries", 1), chat_template_kwargs=backend_config.get("chat_template_kwargs"),
        )
        backend.flush_cache()
        option = next((item for workflow in workflows for item in workflow.options if item.name == option_name), None)
        if option is None:
            continue
        prefix = option.prompt.split("\nCACHE_BOUNDARY\n", 1)[0]
        backend.generate(GenerationRequest(
            prompt=prefix, model=backend_config["model"], max_tokens=1,
            temperature=0.0, top_p=1.0, stream=backend_config.get("stream", True),
        ))


def run_three_way(workflows: list[Workflow], backend_config: dict, output: Path,
                  rounds: int = 5, limit: int = 12, seed: int = 2031,
                  quality_slack: float = 0.0, warmup: int = 1) -> dict:
    validate(workflows, backend_config)
    reports = doctor(backend_config)
    if not all(item["ok"] for item in reports):
        raise RuntimeError("backend preflight failed: " + json.dumps(reports))
    warm_up(backend_config, warmup)
    selected = list(workflows[:limit])
    rows: list[Result] = []
    for round_index in range(rounds):
        trace = list(selected)
        if not backend_config.get("preserve_workflow_order", False):
            random.Random(seed + round_index).shuffle(trace)
        # Rotate policy order to balance cache and thermal drift across methods.
        order = METHODS[round_index % len(METHODS):] + METHODS[:round_index % len(METHODS)]
        for method in order:
            if backend_config.get("reset_cache_per_workflow", False):
                batch = []
                for workflow in trace:
                    prepare_asymmetric_cache([workflow], backend_config)
                    batch.extend(run_real([workflow], method, seed + round_index, backend_config, quality_slack))
            else:
                prepare_asymmetric_cache(trace, backend_config)
                batch = run_real(trace, method, seed + round_index, backend_config, quality_slack)
            rows.extend(replace(row, experiment="three_way_real", workflow_id=f"r{round_index}:{row.workflow_id}") for row in batch)
    report = summarize(rows, seed)
    write_outputs(output, rows, report, backend_config, rounds, limit, seed)
    return report


def summarize(rows: list[Result], seed: int) -> dict:
    valid = [row for row in rows if not row.error]
    by_key = {(row.workflow_id, row.method): row for row in valid}
    complete = []
    for workflow_id in sorted({row.workflow_id for row in valid}):
        group = {method: by_key.get((workflow_id, method)) for method in METHODS}
        if all(group.values()):
            complete.append(group)
    if not complete:
        raise RuntimeError("no complete three-way groups")
    report: dict = {"groups": len(complete), "failures": len(rows) - len(valid), "methods": {}}
    for method in METHODS:
        values = [group[method].jct_s for group in complete]
        report["methods"][method] = {
            "mean_jct_s": statistics.fmean(values),
            "mean_ttft_s": statistics.fmean(group[method].ttft_s for group in complete),
            "mean_scheduler_ms": statistics.fmean(group[method].scheduler_overhead_ms for group in complete),
        }
    joint = "CoFlow"
    for baseline in METHODS[:-1]:
        gains = [100.0 * (group[baseline].jct_s - group[joint].jct_s) / group[baseline].jct_s for group in complete]
        low, high = bootstrap_ci(gains, seed + len(baseline))
        report[f"joint_vs_{baseline}"] = {
            "mean_jct_improvement_pct": statistics.fmean(gains),
            "ci95_low_pct": low,
            "ci95_high_pct": high,
            "joint_win_rate_pct": 100.0 * sum(group[joint].jct_s < group[baseline].jct_s for group in complete) / len(complete),
            "option_diff_pct": 100.0 * sum(group[joint].option != group[baseline].option for group in complete) / len(complete),
            "replica_diff_pct": 100.0 * sum(group[joint].replica != group[baseline].replica for group in complete) / len(complete),
        }
    return report


def write_outputs(output: Path, rows: list[Result], report: dict, backend: dict,
                  rounds: int, limit: int, seed: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with (output / "raw.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row.asdict(), sort_keys=True) + "\n")
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    safe_backend = {key: value for key, value in backend.items() if key != "api_key"}
    manifest = {"backend": safe_backend, "rounds": rounds, "limit": limit, "seed": seed, "methods": METHODS}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
