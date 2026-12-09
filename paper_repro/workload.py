from __future__ import annotations

import random
from typing import Any

from .models import Option, Workflow


def generate(dataset: str, spec: dict[str, Any], option_specs: dict[str, Any], seed: int, concurrency: int, limit: int | None = None) -> list[Workflow]:
    """Generate one frozen trace shared by every compared method."""
    rng = random.Random(f"{dataset}:{seed}:{concurrency}")
    count = min(spec["requests"], limit) if limit else spec["requests"]
    arrival = 0.0
    workflows = []
    arrival_rate = max(0.5, concurrency / 7.0)
    for index in range(count):
        arrival += rng.expovariate(arrival_rate)
        prompt = max(32, round(spec["base_prompt_tokens"] * rng.lognormvariate(0, 0.22)))
        decode = max(8, round(spec["base_decode_tokens"] * rng.lognormvariate(0, 0.18)))
        options = []
        for name, ospec in option_specs.items():
            quality_noise = rng.gauss(0, 0.006)
            options.append(Option(
                name=name,
                prompt_tokens=max(8, round(prompt * ospec["prompt_factor"])),
                decode_tokens=max(1, round(decode * ospec["decode_factor"])),
                reuse_fraction=max(0.0, min(0.95, ospec["reuse"] + rng.gauss(0, 0.035))),
                predicted_quality=max(0.0, min(1.0, spec["quality"] + ospec["quality_delta"] + quality_noise)),
                prompt=(f"Dataset: {dataset}\nTask: {index}\nOption: {name}\n" + "context " * max(1, prompt // 8)),
            ))
        workflows.append(Workflow(f"{dataset}-{index:04d}", dataset, arrival, tuple(options)))
    return workflows

