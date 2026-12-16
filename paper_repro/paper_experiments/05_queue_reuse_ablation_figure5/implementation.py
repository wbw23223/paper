from __future__ import annotations
import argparse, json, re, subprocess
from pathlib import Path
from paper_repro.batch.dynamic_runner import read_workflows, run_dynamic
from paper_repro.batch.io import load_replicas

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("math", "humaneval", "pubmedqa", "mixed")
SEEDS = (11, 22, 33, 44, 55)

def verify_capacity(expected):
    commands = subprocess.check_output(["ps", "-eo", "args"], text=True)
    found = [int(x) for x in re.findall(r"--max-total-tokens(?:=|\s+)(\d+)", commands)]
    if found.count(expected) < 8:
        raise RuntimeError(f"Expected eight SGLang workers with --max-total-tokens {expected}; found {found}")

def capacity_for_fraction(base_total_capacity, active_reserve_tokens, fraction):
    cacheable = base_total_capacity - active_reserve_tokens
    if cacheable <= 0:
        raise ValueError("base total capacity must exceed the active-request reserve")
    cache_quota = max(1, round(cacheable * fraction))
    return active_reserve_tokens + cache_quota, cache_quota


def run_one(root, output, panel, dataset, variant, seed, fraction,
            base_total_capacity, active_reserve_tokens):
    if panel == "queue_coordination" and dataset == "mixed":
        raise ValueError("Mixed is only used in the reuse panel")
    manifest = root / "data/system96" / f"{dataset}.jsonl"
    if dataset == "mixed" and not manifest.exists():
        raise FileNotFoundError("Create and freeze a held-out Mixed manifest before the reuse experiment: " + str(manifest))
    if not manifest.exists():
        raise FileNotFoundError(manifest)
    config_dataset = dataset if dataset != "mixed" else "math"
    config = json.loads((ROOT / "03_main_fixed_c2_table2/configs" / f"{config_dataset}.server.json").read_text())
    if dataset == "mixed":
        config["dataset_profiles"] = {}
        for source in ("math", "humaneval", "pubmedqa"):
            source_config = json.loads((ROOT / "03_main_fixed_c2_table2/configs" / f"{source}.server.json").read_text())
            config["dataset_profiles"][source] = {key: source_config[key] for key in ("stage_specs", "profiled_decode_tokens", "profiled_service_s", "workflow_label") if key in source_config}
    if dataset == "mixed":
        profile_path = root / "data/replay_frozen/measured_profile.json"
        if not profile_path.exists(): raise FileNotFoundError(profile_path)
        config["dataset_profiles"] = json.loads(profile_path.read_text())["dataset_profiles"]
    config["ablate_queue"] = variant == "without_queue"
    config["ablate_reuse"] = variant == "without_reuse"
    config["enable_kv_priority"] = not config["ablate_reuse"]
    if fraction is not None:
        if base_total_capacity is None:
            raise ValueError("--base-total-capacity-tokens is required for reuse panel")
        expected_total, cache_quota = capacity_for_fraction(
            base_total_capacity, active_reserve_tokens, fraction
        )
        verify_capacity(expected_total)
        # The mirror models only evictable cached prefixes. SGLang's physical
        # pool additionally contains the active-request reserve.
        config["kv_token_capacity"] = cache_quota
    rows = read_workflows(manifest)
    raw, metrics = run_dynamic(rows, load_replicas(config), "COFLOW", config, seed)
    if metrics["workflows"] != len(rows) or metrics["model_calls"] != 4 * len(rows) or metrics["failures"]:
        raise RuntimeError(f"incomplete condition: {metrics}")
    key = f"{panel}.{dataset}.{variant}.cache{fraction}.seed{seed}"
    path = output / f"{key}.raw.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in raw))
    return {"condition_id": key, "condition": {"panel": panel, "dataset": dataset, "variant": variant, "seed": seed, "cache_fraction": fraction}, "metrics": metrics, "raw_path": str(path)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--panel", choices=("queue_coordination","reuse_placement"), required=True)
    p.add_argument("--datasets", nargs="+", choices=DATASETS)
    p.add_argument("--seeds", nargs="+", type=int, default=[11])
    p.add_argument("--cache-fractions", nargs="+", type=float, default=[.01,.025,.05])
    p.add_argument("--base-total-capacity-tokens", type=int)
    p.add_argument("--active-reserve-tokens", type=int, default=3 * 4096)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    result=a.output/"results.jsonl"
    done={json.loads(x)["condition_id"] for x in result.read_text().splitlines()} if result.exists() else set()
    datasets=a.datasets or (("math","humaneval","pubmedqa") if a.panel=="queue_coordination" else ("math","mixed"))
    variants=("COFLOW","without_queue") if a.panel=="queue_coordination" else ("COFLOW","without_reuse")
    fractions=(None,) if a.panel=="queue_coordination" else a.cache_fractions
    for dataset in datasets:
      for fraction in fractions:
       for seed in a.seeds:
        for variant in variants:
         key=f"{a.panel}.{dataset}.{variant}.cache{fraction}.seed{seed}"
         if key in done: continue
         print("START",key,flush=True)
         row=run_one(
             a.root, a.output, a.panel, dataset, variant, seed, fraction,
             a.base_total_capacity_tokens, a.active_reserve_tokens,
         )
         with result.open("a") as f: f.write(json.dumps(row)+"\n")
         print("DONE",key,flush=True)
    return 0
if __name__=="__main__": raise SystemExit(main())
