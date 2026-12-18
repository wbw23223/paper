from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.request import urlopen


DATASETS = ("math", "humaneval", "pubmedqa")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    exp3 = Path(__file__).resolve().parents[1] / "03_main_fixed_c2_table2"
    checks = []
    endpoints = None
    for dataset in DATASETS:
        manifest = args.root / "data/system96" / f"{dataset}.jsonl"
        rows = (
            [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
            if manifest.exists() else []
        )
        ids = [row.get("workflow_id") for row in rows]
        checks.append({
            "name": f"{dataset} manifest",
            "ok": len(rows) == 96 and len(set(ids)) == 96,
            "detail": f"rows={len(rows)}, unique={len(set(ids))}",
        })
        config_path = exp3 / "configs" / f"{dataset}.server.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        endpoints = config["endpoints"]
        checks.append({
            "name": f"{dataset} config",
            "ok": len(endpoints) == 8
            and config["force_option"] == "C2_stable_prefix"
            and config["max_running_per_replica"] == 3,
            "detail": f"endpoints={len(endpoints)}, option={config['force_option']}",
        })
    for endpoint in endpoints or []:
        ok = False
        detail = ""
        try:
            with urlopen(endpoint.rstrip("/") + "/health", timeout=3) as response:
                ok = response.status == 200
                detail = f"HTTP {response.status}"
        except Exception as exc:
            detail = str(exc)
        checks.append({"name": endpoint, "ok": ok, "detail": detail})
    report = {
        "experiment": "04_load_sensitivity_figure4",
        "ready": all(item["ok"] for item in checks),
        "condition_count": 90,
        "checks": checks,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
