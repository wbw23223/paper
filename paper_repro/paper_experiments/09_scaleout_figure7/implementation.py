from __future__ import annotations
import argparse, json
from dataclasses import replace
from pathlib import Path
from paper_repro.batch.io import load_tasks, load_replicas
from paper_repro.paper_experiments.common.calibrated_replay import replay
METHODS=("KVFlow","DualMap","COFLOW")
def pool(profile,workers):
 states=profile["replicas"]
 if len(states)!=8: raise ValueError("expected eight measured worker profiles")
 return load_replicas({**profile,"replicas":[dict(states[i%8]) for i in range(workers)],"endpoints":[],"workers":workers})
def main():
 p=argparse.ArgumentParser(description="Figure 7 measurement-calibrated CPU replay")
 p.add_argument("--math-tasks",type=Path,required=True)
 p.add_argument("--mixed-tasks",type=Path,required=True)
 p.add_argument("--profile",type=Path,required=True)
 p.add_argument("--output",type=Path,required=True)
 p.add_argument("--workers",nargs="+",type=int,default=[8,16,32,64])
 p.add_argument("--seeds",nargs="+",type=int,default=[11,22,33,44,55])
 p.add_argument("--batch-size-per-worker",type=int,default=6)
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 profile=json.loads(a.profile.read_text()); result=a.output/"results.jsonl"
 done={json.loads(x)["condition_id"] for x in result.read_text().splitlines()} if result.exists() else set()
 for dataset,path in (("math",a.math_tasks),("mixed",a.mixed_tasks)):
  tasks=load_tasks(path)
  if not tasks: raise ValueError(f"{dataset}: empty trace")
  for workers in a.workers:
   replicas=pool(profile,workers)
   for seed in a.seeds:
    # One fixed permutation per seed is shared by every policy.
    import random
    # Shuffle workflows, not individual stage tasks. replay() groups stages and
    # sorts workflows by arrival, so a task-list shuffle alone is ineffective.
    workflow_ids=sorted({task.workflow_id for task in tasks})
    random.Random(seed).shuffle(workflow_ids)
    rank={workflow_id:index for index,workflow_id in enumerate(workflow_ids)}
    order=[replace(task, arrival_s=float(rank[task.workflow_id])) for task in tasks]
    for method in METHODS:
     key=f"{dataset}.{method}.w{workers}.seed{seed}"
     if key in done:continue
     raw,report=replay(order,replicas,method,a.batch_size_per_worker)
     rawpath=a.output/f"{key}.raw.jsonl";rawpath.write_text("".join(json.dumps(r)+"\n" for r in raw))
     with result.open("a") as f:f.write(json.dumps({"condition_id":key,"condition":{"dataset":dataset,"method":method,"workers":workers,"seed":seed},"metrics":report,"raw_path":str(rawpath)})+"\n")
 return 0
if __name__=="__main__":raise SystemExit(main())
