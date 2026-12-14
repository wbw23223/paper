from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path


def load(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain an object")
    return value


def plan(spec_path: Path, output: Path) -> dict:
    spec = load(spec_path)
    if "conditions" in spec:
        rows = [dict(row) for row in spec["conditions"]]
    else:
        axes = spec["axes"]
        names = list(axes)
        rows = [dict(zip(names, values))
                for values in itertools.product(*(axes[name] for name in names))]
    for row in rows:
        key = json.dumps(row, sort_keys=True, separators=(",", ":"))
        row["condition_id"] = hashlib.sha256(key.encode()).hexdigest()[:12]
    result = {"experiment": spec["experiment"], "paper_target": spec["paper_target"],
              "constants": spec["constants"], "conditions": rows,
              "condition_count": len(rows)}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def check(spec_path: Path, root: Path) -> dict:
    spec = load(spec_path)
    items = []
    for source in spec.get("required_inputs", []):
        path = root / source["path"]
        items.append({**source, "exists": path.exists()})
    missing = [item["name"] for item in items if item.get("required", True) and not item["exists"]]
    remaining = spec.get("remaining_work", [])
    return {"experiment": spec["experiment"], "ready": not missing and not remaining,
            "missing_inputs": missing, "remaining_work": remaining, "checks": items}


def cli(spec_file: str, action: str) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("plan.json"))
    args = parser.parse_args()
    result = plan(Path(spec_file), args.output) if action == "prepare" else check(Path(spec_file), args.root)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if action == "prepare" or result["ready"] else 2
