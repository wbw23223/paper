from __future__ import annotations

import math
import statistics
from collections import defaultdict
from typing import Iterable

from .models import Result


def percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    if not values:
        return math.nan
    pos = (len(values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return values[lo] if lo == hi else values[lo] + (values[hi] - values[lo]) * (pos - lo)


def summarize(results: Iterable[Result]) -> list[dict]:
    groups = defaultdict(list)
    for row in results:
        groups[(row.experiment, row.dataset, row.method, row.workers, row.concurrency)].append(row)
    output = []
    for key, rows in sorted(groups.items()):
        experiment, dataset, method, workers, concurrency = key
        jct = [x.jct_s for x in rows]
        duration = max(x.finish_s for x in rows) - min(x.arrival_s for x in rows)
        output.append({
            "experiment": experiment, "dataset": dataset, "method": method,
            "workers": workers, "concurrency": concurrency, "n": len(rows),
            "mean_jct_s": statistics.fmean(jct), "p95_jct_s": percentile(jct, .95),
            "mean_ttft_s": statistics.fmean(x.ttft_s for x in rows),
            "workflow_per_s": len(rows) / duration if duration > 0 else math.nan,
            "mean_quality": statistics.fmean(x.quality for x in rows),
            "mean_reused_tokens": statistics.fmean(x.reused_tokens for x in rows),
            "scheduler_overhead_ms": statistics.fmean(x.scheduler_overhead_ms for x in rows),
            "failures": sum(x.error is not None for x in rows),
        })
    return output

