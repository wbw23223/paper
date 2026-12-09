from __future__ import annotations

import json
from pathlib import Path

from .models import Option, Workflow


def load_menu(path: Path, dataset: str, default_quality: float = 1.0) -> list[Workflow]:
    """Load historical CoFlow menus or a simple JSONL option schema."""
    workflows = []
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        candidates = row.get("candidates") or row.get("options") or {}
        if isinstance(candidates, list):
            candidates = {str(x.get("candidate_id", x.get("name", i))): x for i, x in enumerate(candidates)}
        options = []
        for name, candidate in candidates.items():
            prompt = candidate.get("prompt_text") or candidate.get("prompt") or candidate.get("text") or ""
            if not prompt:
                continue
            prompt_tokens = int(candidate.get("prompt_tokens") or max(1, len(prompt.split())))
            options.append(Option(
                name=str(name), prompt_tokens=prompt_tokens,
                decode_tokens=int(candidate.get("decode_tokens") or candidate.get("predicted_decode_tokens") or 128),
                reuse_fraction=float(candidate.get("reuse_fraction") or candidate.get("prefix_stability") or 0.0),
                predicted_quality=float(candidate.get("predicted_quality") or candidate.get("quality") or default_quality),
                prompt=prompt,
                uncached_service_s=float(candidate["uncached_service_s"]) if candidate.get("uncached_service_s") is not None else None,
                cached_service_s=float(candidate["cached_service_s"]) if candidate.get("cached_service_s") is not None else None,
            ))
        if not options:
            prompt = row.get("prompt_text") or row.get("prompt") or row.get("text")
            if prompt:
                options = [Option("direct", max(1, len(prompt.split())), 128, 0.0, default_quality, prompt)]
        if not options:
            raise ValueError(f"no usable prompt/options at {path}:{index + 1}")
        task_id = str(row.get("task_id", row.get("id", index)))
        workflows.append(Workflow(task_id, dataset, float(row.get("arrival_s", index * 0.001)), tuple(options)))
    if not workflows:
        raise ValueError(f"empty menu: {path}")
    return workflows

