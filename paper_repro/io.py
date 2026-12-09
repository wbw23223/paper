from __future__ import annotations

import csv
import json
import platform
import sys
from pathlib import Path
from typing import Iterable

from .models import Result


def write_outputs(root: Path, name: str, results: list[Result], summary: list[dict]) -> None:
    out = root / name
    out.mkdir(parents=True, exist_ok=True)
    with (out / "raw.jsonl").open("w", encoding="utf-8") as stream:
        for row in results:
            stream.write(json.dumps(row.asdict(), sort_keys=True) + "\n")
    if summary:
        with (out / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
            writer.writeheader(); writer.writerows(summary)
        headers = list(summary[0])
        lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
        for row in summary:
            lines.append("| " + " | ".join(format_value(row[h]) for h in headers) + " |")
        (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def format_value(value) -> str:
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def write_manifest(root: Path, config: dict, selected: Iterable[str]) -> None:
    manifest = {"config": config, "experiments": list(selected), "python": sys.version, "platform": platform.platform()}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

