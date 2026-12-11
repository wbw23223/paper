from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Create an explicit empty-initial-cache batch configuration")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.input.read_text(encoding="utf-8"))
    replicas = list(config.get("replicas", []))
    if not replicas:
        raise ValueError("input config has no replica snapshots")
    for replica in replicas:
        replica["cached_prefix_tokens"] = {}
    config["replicas"] = replicas
    config["cache_prewarm_prompts"] = []
    config["reset_cache_per_method"] = True
    config["allow_empty_cache_state"] = True
    config["cache_ablation"] = {
        "initial_cache": "empty",
        "physical_prewarm": False,
        "note": "All replicas are flushed before each method; foreground requests may populate later-round caches naturally.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"replicas": len(replicas), "initial_cache": "empty", "background_events": len(config.get("background_load", []))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
