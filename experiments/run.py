#!/usr/bin/env python3
"""Validate an experiment config and emit a deterministic run matrix."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
REQUIRED = {"schema_version", "name", "runner", "datasets", "methods", "seeds", "concurrency", "workers", "metrics", "groups"}


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    missing = sorted(REQUIRED - config.keys())
    if missing:
        raise ValueError(f"missing required keys: {', '.join(missing)}")
    if config["schema_version"] != 1:
        raise ValueError("unsupported schema_version")
    if not isinstance(config["groups"], dict) or not config["groups"]:
        raise ValueError("groups must be a non-empty object")
    for key in ("datasets", "methods", "seeds", "concurrency", "workers", "metrics"):
        if not isinstance(config[key], list) or not config[key]:
            raise ValueError(f"{key} must be a non-empty list")
    return config


def merged(config: dict[str, Any], group_name: str) -> dict[str, Any]:
    group = config["groups"][group_name]
    return {**config, **group, "group": group_name}


def matrix(config: dict[str, Any], group_name: str):
    spec = merged(config, group_name)
    axes = {
        "dataset": spec["datasets"],
        "method": spec["methods"],
        "seed": spec["seeds"],
        "concurrency": spec["concurrency"],
        "workers": spec["workers"],
    }
    factors = spec.get("factors", {})
    axes.update(factors)
    extra_axes = {k: spec[k] for k in ("error_model", "error_level", "request_count") if k in spec}
    axes.update(extra_axes)
    keys = list(axes)
    for values in itertools.product(*(axes[k] for k in keys)):
        record = dict(zip(keys, values))
        record.update({"experiment": config["name"], "group": group_name, "runner": config["runner"]})
        identity = json.dumps(record, sort_keys=True, separators=(",", ":"))
        record["run_id"] = hashlib.sha256(identity.encode()).hexdigest()[:12]
        yield record


def validate_paths(config: dict[str, Any]) -> list[str]:
    warnings = []
    runner = ROOT / config["runner"]
    if not runner.is_file():
        warnings.append(f"runner does not exist: {runner}")
    revision_only = {"agent_trace"}
    missing_inputs = revision_only.intersection(config["datasets"])
    if missing_inputs:
        warnings.append("input adapters/data still required for: " + ", ".join(sorted(missing_inputs)))
    return warnings


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["validate", "plan"])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--group", choices=None)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.group and args.group not in config["groups"]:
        parser.error(f"unknown group {args.group!r}; choose from {', '.join(config['groups'])}")

    digest = hashlib.sha256(args.config.read_bytes()).hexdigest()
    warnings = validate_paths(config)
    if args.command == "validate":
        print(json.dumps({"valid": True, "config_sha256": digest, "groups": list(config["groups"]), "warnings": warnings}, indent=2))
        return 0

    groups = [args.group] if args.group else list(config["groups"])
    for group in groups:
        for record in matrix(config, group):
            record["config_sha256"] = digest
            print(json.dumps(record, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

