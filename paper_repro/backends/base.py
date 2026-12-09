from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class GenerationRequest:
    prompt: str
    model: str
    max_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int | None = None
    stream: bool = True
    kv_hint: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerationResult:
    text: str
    latency_s: float
    ttft_s: float | None
    prompt_tokens: int | None
    completion_tokens: int | None
    cached_tokens: int | None
    finish_reason: str | None
    endpoint: str
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def uncached_tokens(self) -> int | None:
        if self.prompt_tokens is None or self.cached_tokens is None:
            return None
        return max(0, self.prompt_tokens - self.cached_tokens)


class Backend(ABC):
    def __init__(self, base_url: str, api_key: str, timeout_s: float, retries: int):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.retries = retries

    @abstractmethod
    def health(self) -> dict[str, Any]: ...

    @abstractmethod
    def generate(self, request: GenerationRequest) -> GenerationResult: ...

    def flush_cache(self) -> None:
        """Clear server-side prefix cache when the backend supports it."""
        return None

