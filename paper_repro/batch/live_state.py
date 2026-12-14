from __future__ import annotations

import re
import time
from dataclasses import dataclass
from urllib.request import Request, urlopen


_METRIC = re.compile(r'^(sglang:[a-zA-Z0-9_]+)(?:\{[^}]*\})?\s+([-+0-9.eE]+)$')


def scrape_sglang(endpoint: str, timeout_s: float = 2.0) -> dict[str, float]:
    """Read live queue/cache gauges exported by an --enable-metrics worker."""
    request = Request(endpoint.rstrip("/") + "/metrics", method="GET")
    try:
        with urlopen(request, timeout=timeout_s) as response:
            text = response.read().decode("utf-8", errors="replace")
    except Exception:
        return {}
    values: dict[str, float] = {}
    for line in text.splitlines():
        match = _METRIC.match(line)
        if match:
            values[match.group(1)] = values.get(match.group(1), 0.0) + float(match.group(2))
    return {
        "running": values.get("sglang:num_running_reqs", 0.0),
        "waiting": values.get("sglang:num_queue_reqs", 0.0),
        "cache_hit_rate": values.get("sglang:cache_hit_rate", 0.0),
        "token_usage": values.get("sglang:token_usage", 0.0),
    }


def longest_common_prefix(left: tuple[int, ...], right: tuple[int, ...]) -> int:
    limit = min(len(left), len(right))
    index = 0
    while index < limit and left[index] == right[index]:
        index += 1
    return index


@dataclass
class CacheEntry:
    tokens: tuple[int, ...]
    priority: int
    last_access: float


class RadixCacheMirror:
    """External exact-token mirror, reconciled with SGLang cache-hit reports.

    SGLang does not expose its radix nodes over HTTP.  The mirror consumes the
    same token sequences and priority values sent to the worker, applies the
    same priority-then-LRU eviction order, and corrects selected-pair matches
    from the worker's returned cached_tokens value.
    """

    def __init__(self, token_capacity: int):
        self.token_capacity = max(1, int(token_capacity))
        self.entries: list[CacheEntry] = []
        self.corrections: dict[tuple[int, ...], int] = {}

    def match(self, tokens: tuple[int, ...]) -> int:
        if tokens in self.corrections:
            return min(len(tokens), self.corrections[tokens])
        return max((longest_common_prefix(tokens, entry.tokens) for entry in self.entries), default=0)

    def observe_hit(self, tokens: tuple[int, ...], cached_tokens: int | None) -> None:
        if cached_tokens is not None:
            self.corrections[tokens] = max(0, min(len(tokens), int(cached_tokens)))

    def insert(self, tokens: tuple[int, ...], priority: int) -> None:
        now = time.monotonic()
        self.entries.append(CacheEntry(tokens=tokens, priority=int(priority), last_access=now))
        # This conservative accounting may evict earlier than the radix tree,
        # never later. Actual cached_tokens feedback repairs future matches.
        while sum(len(entry.tokens) for entry in self.entries) > self.token_capacity and self.entries:
            victim = min(range(len(self.entries)), key=lambda i: (self.entries[i].priority, self.entries[i].last_access))
            self.entries.pop(victim)
