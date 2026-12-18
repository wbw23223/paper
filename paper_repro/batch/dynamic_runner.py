from __future__ import annotations

import json
import math
import statistics
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

from transformers import AutoTokenizer

from paper_repro.backends import GenerationRequest, create_backend
from paper_repro.batch.live_state import RadixCacheMirror, scrape_sglang
from paper_repro.batch.models import BatchTask, ExecutionOption, Pair, ReplicaSnapshot
from paper_repro.batch.scheduler import BatchScheduler


STAGE_SPECS = (
    ("analyze", 192, "Identify the givens, constraints, and exact target. Give a concise plan; do not discuss these instructions."),
    ("solve", 1024, "Derive the solution carefully and preserve exact symbolic values. Do not discuss the request or these instructions."),
    ("verify", 512, "Check the derivation for algebra, domain, and edge-case errors and state a corrected result. Do not discuss these instructions."),
    ("finalize", 384, "Use the materialized work silently. Your entire response must be one line in the exact form FINAL_ANSWER: \\boxed{...}. Do not explain or discuss the request."),
)

# Offline profile from the real Qwen3.8-27B-FP8 quality-MATH50 run.
# These are conservative expected decode lengths, distinct from hard output limits.
PROFILED_DECODE_TOKENS = (190, 760, 510, 20)
# Wall-clock service profile measured from the real Qwen3.8-27B-FP8 pilot.
# Token counts remain output-length predictors; scheduling uses end-to-end service.
PROFILED_SERVICE_S = (20.0, 70.0, 61.0, 8.0)
# End-to-end JCT SLO slack. It must span at least one congested service round;
# otherwise Eq. (8) clips every placement to zero and loses replica ordering.
REFERENCE_SLO_SLACK_S = 180.0


@dataclass
class Workflow:
    task_id: str
    problem: str
    gold: str
    arrival_s: float
    quality_target: float = 0.0
    dataset: str = "math"
    stage: int = 0
    history: list[str] = field(default_factory=list)


def _history_text(workflow: Workflow) -> str:
    if not workflow.history:
        return "No intermediate result has been materialized."
    return "\n\n".join(f"STAGE {i + 1} OUTPUT\n{text}" for i, text in enumerate(workflow.history))


def materialize(workflow: Workflow, tokenizer, stage_specs=STAGE_SPECS,
                profiled_decode_tokens=PROFILED_DECODE_TOKENS,
                profiled_service_s=PROFILED_SERVICE_S,
                reference_slo_slack_s=REFERENCE_SLO_SLACK_S,
                workflow_label="MATH", option_service_profiles=None) -> BatchTask:
    stage_name, max_tokens, instruction = stage_specs[workflow.stage]
    history = _history_text(workflow)
    problem = workflow.problem
    stable = (
        f"STABLE-PREFIX FOUR-STAGE {workflow_label} WORKFLOW\n"
        "The four control points are ANALYZE, SOLVE, VERIFY, and FINALIZE.\n"
        f"ORIGINAL PROBLEM\n{problem}\n"
    )
    # C1 must be genuinely append-only: every later control point retains the
    # complete earlier user-side transcript as an exact token prefix.  The old
    # form inserted HISTORY before the previous control-point instruction, so
    # its prefix diverged immediately after the problem and could not reuse KV.
    append_parts = [
        f"APPEND-ONLY {workflow_label} WORKFLOW\n",
        f"ORIGINAL PROBLEM\n{problem}\n",
    ]
    for prior_stage, prior_output in enumerate(workflow.history):
        prior_name, _, prior_instruction = stage_specs[prior_stage]
        append_parts.append(
            f"\nAPPENDED CONTROL POINT {prior_stage + 1}: {prior_name.upper()}\n"
            f"{prior_instruction}\nSTAGE {prior_stage + 1} OUTPUT\n{prior_output}\n"
        )
    append_parts.append(
        f"\nAPPENDED CONTROL POINT {workflow.stage + 1}: {stage_name.upper()}\n{instruction}"
    )
    append_state = "".join(append_parts)
    stable_state = stable + f"\nMATERIALIZED WORKFLOW STATE\n{history}\n\nCURRENT CONTROL POINT: {stage_name.upper()}\n{instruction}"
    reorder_state = (
        f"CURRENT CONTROL POINT: {stage_name.upper()}\n{instruction}\n\n"
        f"LATEST WORKFLOW STATE\n{history}\n\nORIGINAL PROBLEM\n{problem}"
    )
    compact_history = workflow.history[-1][-1200:] if workflow.history else "none"
    rewrite_state = (
        "REWRITTEN COMPACT REQUEST\n"
        f"Problem: {problem}\nCurrent stage: {stage_name}.\n"
        f"Instruction: {instruction}\nLatest verified result: {compact_history}\n"
        f"Repeat the instruction now: {instruction}"
    )
    prompts = {
        "C1_append_only": append_state,
        "C2_stable_prefix": stable_state,
        "C3_reorder": reorder_state,
        "C4_rewrite": rewrite_state,
    }
    # The generator profiles current-call decode and the reference continuation.
    # C1--C3 use the same stage decode profile.  Their real cost difference is
    # prompt work and reusable KV, not an unmeasured option-specific decode bonus.
    multipliers = {"C1_append_only": 1.0, "C2_stable_prefix": 1.0, "C3_reorder": 1.0, "C4_rewrite": 0.65}
    qualities = {"C1_append_only": 0.98, "C2_stable_prefix": 1.0, "C3_reorder": 0.97, "C4_rewrite": 0.72}
    remaining = sum(profiled_service_s[workflow.stage + 1 :])
    options = []
    for name, prompt in prompts.items():
        encoded = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        # New Transformers returns BatchEncoding here. Iterating it yields the
        # two field names rather than token IDs, which previously made every
        # prompt appear to contain exactly two tokens and broke radix matching.
        if hasattr(encoded, "get"):
            encoded = encoded["input_ids"]
        if encoded and isinstance(encoded[0], list):
            encoded = encoded[0]
        prompt_ids = tuple(int(token_id) for token_id in encoded)
        predicted_decode = max(16, round(profiled_decode_tokens[workflow.stage] * multipliers[name]))
        option_profile = (option_service_profiles or {}).get(name)
        option_decode_time = (float(option_profile[workflow.stage])
                              if option_profile else profiled_service_s[workflow.stage] * multipliers[name])
        options.append(ExecutionOption(
            name=name,
            prompt=prompt,
            prompt_tokens=len(prompt_ids),
            decode_tokens=predicted_decode,
            predicted_quality=qualities[name],
            post_jct_s=remaining,
            decode_time_s=option_decode_time,
            metadata={
                "prompt_ids": prompt_ids,
                "stage": workflow.stage,
                "stage_name": stage_name,
                "stage_max_tokens": max_tokens,
                "option_family": name,
            },
        ))
    return BatchTask(
        task_id=f"{workflow.task_id}::stage{workflow.stage}",
        workflow_id=workflow.task_id,
        dataset=f"{workflow_label}-dynamic",
        arrival_s=workflow.arrival_s,
        reference_jct_s=profiled_service_s[workflow.stage] + remaining + reference_slo_slack_s,
        deferral_cost_s=0.1,
        options=tuple(options),
        quality_target=workflow.quality_target,
        deferral_age=0,
        metadata={"workflow_arrival_s": workflow.arrival_s, "stage": workflow.stage},
    )


def run_dynamic(workflow_rows: list[dict], replicas: list[ReplicaSnapshot], method: str, config: dict, seed: int):
    tokenizer = AutoTokenizer.from_pretrained(config["model"], trust_remote_code=True)
    scheduler = BatchScheduler()
    backends = [create_backend(config["kind"], r.endpoint or "", config.get("api_key", "EMPTY"), config.get("timeout_s", 600), config.get("retries", 1), chat_template_kwargs=config.get("chat_template_kwargs")) for r in replicas]
    for backend in backends:
        if not backend.health().get("ok"):
            raise RuntimeError("unhealthy SGLang worker")
        backend.flush_cache()
    workflows = {row["workflow_id"]: Workflow(row["workflow_id"], row["problem"], row["gold"], float(row["arrival_s"]), float(row.get("quality_target", 0.0)), str(row.get("dataset", "math")).lower()) for row in workflow_rows}
    ordered = sorted(workflows.values(), key=lambda item: (item.arrival_s, item.task_id))
    configured_specs = config.get("stage_specs")
    stage_specs = tuple(tuple(item) for item in configured_specs) if configured_specs else STAGE_SPECS
    profiled_decode_tokens = tuple(config.get("profiled_decode_tokens", PROFILED_DECODE_TOKENS))
    profiled_service_s = tuple(config.get("profiled_service_s", PROFILED_SERVICE_S))
    reference_slo_slack_s = float(config.get("reference_slo_slack_s", REFERENCE_SLO_SLACK_S))
    workflow_label = str(config.get("workflow_label", "MATH"))
    option_service_profiles = config.get("option_service_profiles_s") or {}
    frozen_histories = {}
    frozen_path = config.get("frozen_histories_path")
    if frozen_path:
        frozen_histories = json.loads(Path(frozen_path).read_text(encoding="utf-8"))

    def force_configured_option(task: BatchTask) -> BatchTask:
        """Restrict an experiment to one native option without changing construction."""
        forced = config.get("force_option")
        if not forced:
            return task
        selected = tuple(option for option in task.options if option.name == forced)
        if len(selected) != 1:
            available = ", ".join(option.name for option in task.options)
            raise ValueError(f"force_option={forced!r} not in [{available}]")
        return replace(task, options=selected, quality_target=min(task.quality_target, selected[0].predicted_quality))

    def materialize_ready(workflow: Workflow) -> BatchTask:
        history = frozen_histories.get(workflow.task_id)
        dataset_profile = (config.get("dataset_profiles") or {}).get(workflow.dataset, {})
        chosen_specs = tuple(tuple(item) for item in dataset_profile.get("stage_specs", stage_specs))
        chosen_decode = tuple(dataset_profile.get("profiled_decode_tokens", profiled_decode_tokens))
        chosen_service = tuple(dataset_profile.get("profiled_service_s", profiled_service_s))
        chosen_label = dataset_profile.get("workflow_label", workflow_label)
        if history is None:
            task = materialize(workflow, tokenizer, chosen_specs, chosen_decode, chosen_service, reference_slo_slack_s, chosen_label, option_service_profiles)
            return force_configured_option(task)
        # Freeze generator inputs for Table-IV-style policy isolation.  The
        # option constructor itself is unchanged; both policies receive the
        # identical materialized option set at every control point.
        view = replace(workflow, history=list(history[: workflow.stage]))
        task = materialize(view, tokenizer, chosen_specs, chosen_decode, chosen_service, reference_slo_slack_s, chosen_label, option_service_profiles)
        return force_configured_option(task)
    token_capacity = int(config.get("kv_token_capacity", 53779))
    mirrors = {r.replica_id: RadixCacheMirror(token_capacity) for r in replicas}
    base_budget = {r.replica_id: r.service_budget_s for r in replicas}
    active_by_replica: dict[int, list[tuple[float, float]]] = {r.replica_id: [] for r in replicas}
    active: dict[Future, tuple[Workflow, BatchTask, Pair, float, int, tuple[int, ...], tuple[float, float]]] = {}
    max_running = int(config.get("max_running_per_replica", 3))
    service_ewma = {r.replica_id: float(config.get("initial_service_ewma_s", 30.0)) for r in replicas}
    # Calibrate the external radix mirror against backend-reported hits.  The
    # mirror sees logical insertions, while the live backend may evict them
    # under concurrent active-token pressure.  COFLOW must value reuse using
    # measured realizability rather than treating every mirror match as a hit.
    reuse_predicted = {r.replica_id: 0 for r in replicas}
    reuse_actual = {r.replica_id: 0 for r in replicas}
    waiting: list[tuple[Workflow, BatchTask, float]] = []
    rows: list[dict] = []
    next_arrival = 0
    completed_workflows = 0
    # Table II uses a closed-loop concurrency protocol: admit the first N
    # workflows, then admit one replacement whenever a workflow completes.
    # Other experiments retain their timestamp-driven open-loop arrivals.
    closed_loop_concurrency = int(config.get("closed_loop_concurrency", 0))
    scheduler_total_s = 0.0
    scheduler_calls = 0
    started = time.perf_counter()

    def execute(workflow: Workflow, task: BatchTask, pair: Pair, dispatch_s: float, priority: int):
        option = next(item for item in task.options if item.name == pair.option_name)
        request_started = time.perf_counter()
        result = backends[pair.replica_id].generate(GenerationRequest(
            prompt=pair.prompt,
            model=config["model"],
            max_tokens=int(option.metadata["stage_max_tokens"]),
            temperature=0.0,
            top_p=1.0,
            seed=seed,
            stream=bool(config.get("stream", False)),
            extra={"priority": priority, "extra_key": f"coflow:{pair.option_name}"},
            kv_hint={"capacity_price_priority": priority, "method": method},
        ))
        return result, time.perf_counter() - request_started

    with ThreadPoolExecutor(max_workers=int(config.get("client_max_workers", 200))) as pool:
        while completed_workflows < len(workflows):
            now = time.perf_counter() - started
            while next_arrival < len(ordered) and (
                (closed_loop_concurrency > 0
                 and next_arrival - completed_workflows < closed_loop_concurrency)
                or (closed_loop_concurrency <= 0
                    and ordered[next_arrival].arrival_s <= now)
            ):
                workflow = ordered[next_arrival]
                if closed_loop_concurrency > 0:
                    workflow.arrival_s = now
                waiting.append((workflow, materialize_ready(workflow), now))
                next_arrival += 1

            for future in [item for item in active if item.done()]:
                workflow, task, pair, dispatch_s, priority, prompt_ids, active_marker, ready_at = active.pop(future)
                result, request_latency = future.result()
                active_by_replica[pair.replica_id].remove(active_marker)
                service_ewma[pair.replica_id] = 0.8 * service_ewma[pair.replica_id] + 0.2 * request_latency
                mirrors[pair.replica_id].observe_hit(prompt_ids, result.cached_tokens)
                if method in {"COFLOW", "COFLOW_Pub"} and pair.reused_tokens > 0 and result.cached_tokens is not None:
                    reuse_predicted[pair.replica_id] += int(pair.reused_tokens)
                    reuse_actual[pair.replica_id] += min(int(pair.reused_tokens), max(0, int(result.cached_tokens)))
                mirrors[pair.replica_id].insert(prompt_ids, priority)
                finish_s = time.perf_counter() - started
                workflow.history.append(result.text)
                is_final = workflow.stage == len(stage_specs) - 1
                rows.append({
                    "method": method, "task_id": workflow.task_id, "stage_task_id": task.task_id,
                    "workflow_id": workflow.task_id, "stage": workflow.stage,
                    "arrival_s": workflow.arrival_s, "dispatch_s": dispatch_s, "finish_s": finish_s,
                    "jct_s": finish_s - workflow.arrival_s if is_final else None,
                    "option": pair.option_name, "replica": pair.replica_id,
                    "predicted_service_s": pair.service_s, "predicted_finish_s": pair.finish_s,
                    "request_latency_s": request_latency, "ttft_s": result.ttft_s,
                    "prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens,
                    "cached_tokens": result.cached_tokens, "retention_priority": priority,
                    "queue_wait_s": max(0.0, dispatch_s - ready_at),
                    "predicted_reuse_tokens": pair.reused_tokens,
                    "output_text": result.text, "is_final": is_final, "error": None,
                })
                if is_final:
                    completed_workflows += 1
                else:
                    workflow.stage += 1
                    waiting.append((workflow, materialize_ready(workflow), finish_s))

            if waiting:
                scheduling_tasks = []
                task_to_workflow = {}
                ready_since = {}
                for workflow, task, ready_at in waiting:
                    age = max(0, int(now - ready_at))
                    staged = replace(task, deferral_age=age, deferral_cost_s=task.deferral_cost_s + max(0.0, now - ready_at))
                    scheduling_tasks.append(staged)
                    task_to_workflow[staged.task_id] = workflow
                    ready_since[staged.task_id] = ready_at
                snapshots = []
                for replica in replicas:
                    rid = replica.replica_id
                    inflight = active_by_replica[rid]
                    residuals = [
                        max(0.0, service_s - (now - admitted_s))
                        for admitted_s, service_s in inflight
                    ]
                    # An occupied slot is not queueing while another physical
                    # slot is free.  When all slots are busy, the next request
                    # waits only for the earliest slot to finish.
                    # Account for active work even when a replica still has a
                    # free slot.  The old zero residual made all partially
                    # occupied replicas look identical at low concurrency and
                    # caused COFLOW to concentrate requests.
                    # Keep the admission budget work-conserving.  Queue
                    # pressure is already included in the pair finish cost;
                    # subtracting active work from capacity here double counts
                    # pressure and hurts high concurrency.
                    residual = 0.0 if len(inflight) < max_running else min(residuals)
                    live = scrape_sglang(replica.endpoint or "")
                    # Eq. (7): combine the control-plane service ledger with the
                    # backend's actual running/waiting queue snapshot.
                    live_queue_wait = float(live.get("waiting", 0.0)) * service_ewma[rid]
                    queue_wait = max(residual, live_queue_wait)
                    cached = {}
                    for task in scheduling_tasks:
                        for option in task.feasible_options:
                            prompt_ids = tuple(option.metadata["prompt_ids"])
                            mirror_match = mirrors[rid].match(prompt_ids)
                            if method in {"COFLOW", "COFLOW_Pub"} and reuse_predicted[rid] > 0:
                                # Cumulative feedback is intentionally stable: a
                                # single miss cannot zero a replica, while repeated
                                # overprediction is corrected quickly.
                                hit_factor = reuse_actual[rid] / reuse_predicted[rid]
                                # Keep a conservative floor: backend reports
                                # only the prefix hit for the current request,
                                # while the mirror estimates reusable spans.
                                # A zero or tiny sample must not erase all KV
                                # value before enough observations accumulate.
                                hit_factor = max(0.35, min(1.0, hit_factor))
                                mirror_match = round(mirror_match * hit_factor)
                            cached[f"{task.task_id}::{option.name}"] = mirror_match
                    snapshots.append(replace(
                        replica,
                        queue_wait_s=queue_wait,
                        service_budget_s=max(0.0, base_budget[rid] - queue_wait),
                        cached_prefix_tokens=cached,
                        metadata={**replica.metadata, **live},
                    ))
                if snapshots:
                    scheduler_started = time.perf_counter()
                    if config.get("ablate_queue", False):
                        snapshots = [replace(r, queue_wait_s=0.0, service_budget_s=base_budget[r.replica_id]) for r in snapshots]
                    if config.get("ablate_reuse", False):
                        snapshots = [replace(r, cached_prefix_tokens={}) for r in snapshots]
                    schedule = scheduler.schedule(method, scheduling_tasks, snapshots)
                    scheduler_total_s += time.perf_counter() - scheduler_started
                    scheduler_calls += 1
                    use_kv_priority = bool(config.get("enable_kv_priority", True))
                    prices = schedule.diagnostics.get("capacity_prices", {}) if method in {"COFLOW", "COFLOW_Pub"} and use_kv_priority else {}
                    chosen = sorted(schedule.selected, key=lambda item: (-item.utility_s, item.finish_s))
                    # Translate the paper's service-capacity solution into the
                    # backend's physical admission interface without queueing
                    # beyond max_running. Deferred tasks are re-optimized using
                    # fresh queue and KV state as soon as a slot becomes free.
                    free_slots = {
                        replica.replica_id: max(
                            0, max_running - len(active_by_replica[replica.replica_id])
                        )
                        for replica in replicas
                    }
                    admitted = []
                    for pair in chosen:
                        if free_slots[pair.replica_id] > 0:
                            admitted.append(pair)
                            free_slots[pair.replica_id] -= 1
                    chosen = admitted
                    chosen_ids = {pair.task_id for pair in chosen}
                    waiting = [item for item in waiting if item[1].task_id not in chosen_ids]
                    dispatch_s = time.perf_counter() - started
                    task_map = {task.task_id: task for task in scheduling_tasks}
                    for pair in chosen:
                        task = task_map[pair.task_id]
                        workflow = task_to_workflow[pair.task_id]
                        option = next(item for item in task.options if item.name == pair.option_name)
                        prompt_ids = tuple(option.metadata["prompt_ids"])
                        if method in {"COFLOW", "COFLOW_Pub"} and use_kv_priority:
                            # Eq. (16) values the KV span retained by this
                            # admission, including a newly inserted path. The
                            # previous code assigned zero retention value to a
                            # cold or migrated request.
                            remaining_stages = max(
                                0, len(stage_specs) - workflow.stage - 1
                            )
                            near_term_uses = 1 + remaining_stages
                            # When the LP capacity price is zero, Eq. (16)
                            # leaves all visible nodes tied. Preserve the
                            # workflow-aware order as the retention tie-break:
                            # paths with more remaining control points survive
                            # longer, while the final stage receives no floor.
                            retention_floor = remaining_stages * 1_000_000
                            span_tokens = max(
                                1, len(prompt_ids) - pair.reused_tokens
                            )
                            value = (
                                float(prices.get(pair.replica_id, 0.0))
                                * near_term_uses
                                * replicas[pair.replica_id].prefill_s_per_token
                                * span_tokens
                            )
                            priority = max(
                                0,
                                min(
                                    2_000_000_000,
                                    retention_floor
                                    + round(value * 1_000_000),
                                ),
                            )
                        elif method == "KVFlow":
                            # Workflow-aware near-future retention: only prefixes
                            # with a later invocation in this fixed four-stage
                            # workflow receive backend radix eviction priority.
                            stage_index = int(option.metadata["stage"])
                            priority = 1000 if stage_index < len(stage_specs) - 1 else 0
                        else:
                            priority = 0
                        active_marker = (dispatch_s, pair.service_s)
                        active_by_replica[pair.replica_id].append(active_marker)
                        future = pool.submit(execute, workflow, task, pair, dispatch_s, priority)
                        active[future] = (workflow, task, pair, dispatch_s, priority, prompt_ids, active_marker, ready_since[task.task_id])

            if next_arrival < len(ordered) and closed_loop_concurrency <= 0:
                time.sleep(min(0.01, max(0.001, ordered[next_arrival].arrival_s - (time.perf_counter() - started))))
            elif active:
                time.sleep(0.005)
            elif waiting:
                time.sleep(0.001)

    final = [row for row in rows if row["is_final"]]
    jcts = [row["jct_s"] for row in final]
    return rows, {
        "method": method, "workflows": len(final), "model_calls": len(rows), "failures": 0,
        "mean_jct_s": statistics.fmean(jcts), "p95_jct_s": sorted(jcts)[max(0, math.ceil(0.95 * len(jcts)) - 1)],
        "duration_s": max(row["finish_s"] for row in rows),
        "throughput_workflows_s": len(final) / max(row["finish_s"] for row in rows),
        "mean_ttft_s": (statistics.fmean([row["ttft_s"] for row in rows if row["ttft_s"] is not None])
                        if any(row["ttft_s"] is not None for row in rows) else None),
        "mean_scheduler_ms": 1000.0 * scheduler_total_s / max(1, scheduler_calls),
        "scheduler_calls": scheduler_calls,
    }


def read_workflows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
