from __future__ import annotations

from typing import Iterable

from ..models import Result
from ..simulator import simulate
from ..workload import generate


def execute(name: str, config: dict, datasets: Iterable[str], methods: Iterable[str], concurrencies: Iterable[int], workers_list: Iterable[int], seeds: Iterable[int], quick: bool = False, reuse_enabled: bool = True) -> list[Result]:
    rows = []
    for dataset in datasets:
        for concurrency in concurrencies:
            for seed in seeds:
                trace = generate(dataset, config["datasets"][dataset], config["options"], seed, concurrency, 12 if quick else None)
                for workers in workers_list:
                    for method in methods:
                        rows.extend(simulate(name, trace, method, seed, workers, concurrency, config["service"], config["quality_slack"], reuse_enabled))
    return rows

