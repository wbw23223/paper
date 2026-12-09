from __future__ import annotations

from dataclasses import replace

from .common import execute


def run(config: dict, quick: bool = False):
    full = execute("ablation", config, config["datasets"], ["CoFlow"], [config["concurrency"]], [config["workers"]], config["seeds"], quick)
    no_reuse = execute("ablation", config, config["datasets"], ["CoFlow"], [config["concurrency"]], [config["workers"]], config["seeds"], quick, reuse_enabled=False)
    no_queue_config = {**config, "service": {**config["service"], "scheduler_tick_s": 0.0}}
    no_queue = execute("ablation", no_queue_config, config["datasets"], ["Static"], [config["concurrency"]], [config["workers"]], config["seeds"], quick)
    return full + [replace(x, method="CoFlow-w/o-reuse") for x in no_reuse] + [replace(x, method="CoFlow-w/o-queue") for x in no_queue]

