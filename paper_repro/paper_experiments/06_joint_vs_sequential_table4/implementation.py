from __future__ import annotations
import argparse, json, statistics
from dataclasses import replace
from pathlib import Path
from paper_repro.batch.io import load_tasks, load_replicas
from paper_repro.paper_experiments.common.calibrated_replay import replay

def pool(profile, workers):
    state=profile["replicas"]
    if len(state)!=8: raise ValueError("profile must contain eight measured replicas")
    states=[dict(state[i%8]) for i in range(workers)]
    return load_replicas({**profile,"replicas":states,"endpoints":[],"workers":workers})

def main():
 p=argparse.ArgumentParser(description="Table IV frozen-trace CPU replay")
 p.add_argument("--tasks",type=Path,required=True)
 p.add_argument("--profile",type=Path,required=True)
 p.add_argument("--output",type=Path,required=True)
 p.add_argument("--workers",nargs="+",type=int,default=[8,16,32,64])
 p.add_argument("--concurrency-per-worker",type=int,default=6)
 p.add_argument("--limit-workflows",type=int)
 p.add_argument("--seeds",nargs="+",type=int,default=[11,22,33,44,55])
 a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
 tasks=load_tasks(a.tasks); profile=json.loads(a.profile.read_text())
 if a.limit_workflows:
  selected={task.workflow_id for task in tasks[:4*a.limit_workflows]}
  tasks=[task for task in tasks if task.workflow_id in selected]
 if not tasks or any(not task.feasible_options for task in tasks): raise ValueError("missing quality-feasible options")
 results=a.output/"results.jsonl"; done={json.loads(x)["condition_id"] for x in results.read_text().splitlines()} if results.exists() else set()
 import random
 workflow_ids=sorted({task.workflow_id for task in tasks})
 for workers in a.workers:
  for seed in a.seeds:
   shuffled=list(workflow_ids); random.Random(seed).shuffle(shuffled)
   rank={workflow_id:index for index,workflow_id in enumerate(shuffled)}
   ordered=[replace(task,arrival_s=float(rank[task.workflow_id])) for task in tasks]
   for label,method in (("COFLOW-Sequential","Option-First"),("COFLOW","COFLOW")):
    key=f"math.{label}.w{workers}.seed{seed}"
    if key in done: continue
    print("START",key,flush=True)
    raw,report=replay(ordered,pool(profile,workers),method,a.concurrency_per_worker)
    path=a.output/f"{key}.raw.jsonl"; path.write_text("".join(json.dumps(x)+"\n" for x in raw))
    with results.open("a") as f:f.write(json.dumps({"condition_id":key,"condition":{"dataset":"math","method":label,"workers":workers,"seed":seed},"metrics":report,"raw_path":str(path)})+"\n")
    print("DONE",key,report["mean_jct_s"],flush=True)
 return 0
if __name__=="__main__":raise SystemExit(main())
