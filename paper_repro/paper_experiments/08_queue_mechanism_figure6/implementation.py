from __future__ import annotations
import argparse, json, math, statistics
from pathlib import Path
from paper_repro.batch.dynamic_runner import read_workflows, run_dynamic
from paper_repro.batch.io import load_replicas
ROOT=Path(__file__).resolve().parents[1]
METHODS=("Static","KVFlow","DualMap","COFLOW")
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--root",type=Path,default=Path.cwd())
 p.add_argument("--output",type=Path,required=True)
 p.add_argument("--seeds",nargs="+",type=int,default=[11,22,33])
 a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
 source=a.root/"data/system96/math.jsonl"
 config=json.loads((ROOT/"03_main_fixed_c2_table2/configs/math.server.json").read_text())
 workflows=read_workflows(source); results=a.output/"results.jsonl"
 done={json.loads(x)["condition_id"] for x in results.read_text().splitlines()} if results.exists() else set()
 for seed in a.seeds:
  for method in METHODS:
   key=f"math.{method}.seed{seed}"
   if key in done: continue
   print("START",key,flush=True)
   raw,report=run_dynamic(workflows,load_replicas(config),method,config,seed)
   if report["workflows"]!=len(workflows) or report["model_calls"]!=4*len(workflows) or report["failures"]: raise RuntimeError(report)
   per_worker=[sum(r["request_latency_s"] for r in raw if r["replica"]==i) for i in range(8)]
   mean=statistics.mean(per_worker)
   measured={
    "predicted_reuse_ratio":sum(r["predicted_reuse_tokens"] for r in raw)/max(1,sum(r["prompt_tokens"] for r in raw)),
    "worker_load_cv":statistics.pstdev(per_worker)/mean if mean else 0,
    "peak_waiting_s":max(r["queue_wait_s"] for r in raw),
    "reuse_stage_ttft_s":statistics.mean(r["ttft_s"] for r in raw if r["stage"]>0 and r["ttft_s"] is not None)
   }
   rawpath=a.output/f"{key}.raw.jsonl"
   rawpath.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in raw))
   with results.open("a") as f: f.write(json.dumps({"condition_id":key,"condition":{"dataset":"math","method":method,"seed":seed},"metrics":{**report,**measured},"raw_path":str(rawpath)})+"\n")
   print("DONE",key,flush=True)
 return 0
if __name__=="__main__": raise SystemExit(main())
