from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any


@dataclass(frozen=True)
class Option:
    name: str
    prompt_tokens: int
    decode_tokens: int
    reuse_fraction: float
    predicted_quality: float
    prompt: str = ""
    uncached_service_s: float | None = None
    cached_service_s: float | None = None


@dataclass(frozen=True)
class Workflow:
    workflow_id: str
    dataset: str
    arrival_s: float
    options: tuple[Option, ...]


@dataclass
class Replica:
    replica_id: int
    available_s: float = 0.0
    cached_option: str | None = None


@dataclass
class Result:
    experiment: str
    dataset: str
    method: str
    seed: int
    workers: int
    concurrency: int
    workflow_id: str
    option: str
    replica: int
    arrival_s: float
    start_s: float
    finish_s: float
    jct_s: float
    ttft_s: float
    quality: float
    reused_tokens: int
    scheduler_overhead_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    backend_latency_s: float | None = None
    backend: str | None = None
    output_text: str = ""
    error: str | None = None

    def asdict(self) -> dict[str, Any]:
        return asdict(self)

