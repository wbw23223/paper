from __future__ import annotations

import argparse
import json
from pathlib import Path


DATASETS = ("math", "humaneval", "pubmedqa")


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate all non-GPU prerequisites for Table II")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    checks = []
    for dataset in DATASETS:
        manifest = args.root / "data/system96" / f"{dataset}.jsonl"
        config_path = here / "configs" / f"{dataset}.server.json"
        manifest_ok = False
        detail = "missing"
        if manifest.exists():
            rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
            ids = [str(row["workflow_id"]) for row in rows]
            manifest_ok = len(rows) == 96 and len(ids) == len(set(ids))
            detail = f"rows={len(rows)}, unique_ids={len(set(ids))}"
        checks.append({"name": f"{dataset} manifest", "ok": manifest_ok, "detail": detail, "path": str(manifest)})
        config_ok = False
        detail = "missing"
        if config_path.exists():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            endpoints = config.get("endpoints", [])
            config_ok = (
                len(endpoints) == 8
                and int(config.get("workers", 0)) == 8
                and int(config.get("closed_loop_concurrency", 0)) == 24
                and int(config.get("max_running_per_replica", 0)) == 3
                and config.get("force_option") == "C2_stable_prefix"
            )
            detail = (f"endpoints={len(endpoints)}, closed_loop={config.get('closed_loop_concurrency')}, "
                      f"per_replica={config.get('max_running_per_replica')}, option={config.get('force_option')}")
        checks.append({"name": f"{dataset} config", "ok": config_ok, "detail": detail, "path": str(config_path)})
    report = {"experiment": "03_main_fixed_c2_table2", "ready": all(item["ok"] for item in checks), "checks": checks}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
