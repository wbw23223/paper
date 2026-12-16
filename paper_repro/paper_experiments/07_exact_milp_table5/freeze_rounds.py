from __future__ import annotations
import argparse,json,random
from pathlib import Path
from paper_repro.batch.io import load_tasks
def main():
 p=argparse.ArgumentParser();p.add_argument('--tasks',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--rounds',type=int,default=40);p.add_argument('--round-size',type=int,default=24);p.add_argument('--workers',type=int,default=8);p.add_argument('--seed',type=int,default=11)
 a=p.parse_args();tasks=load_tasks(a.tasks);rng=random.Random(a.seed);by_stage={s:[] for s in range(4)}
 for task in tasks:by_stage[int(task.metadata['stage'])].append(task)
 rows=[]
 for ridx in range(a.rounds):
  chosen=[];used=set();stages=[0,1,2,3]*(a.round_size//4)+list(range(a.round_size%4));rng.shuffle(stages)
  for stage in stages:
   pool=by_stage[stage][:];rng.shuffle(pool);task=next(t for t in pool if t.workflow_id not in used);chosen.append(task);used.add(task.workflow_id)
  rng.shuffle(chosen);replicas=[]
  for worker in range(a.workers):
   cached={}
   for task in rng.sample(chosen,k=min(4,len(chosen))):
    option=rng.choice(task.feasible_options);cached[f'{task.task_id}::{option.name}']=int(option.prompt_tokens*rng.uniform(.35,.95))
   replicas.append({'replica_id':worker,'queue_wait_s':round(rng.uniform(0,12),6),'service_budget_s':round(rng.uniform(72,96),6),'prefill_s_per_token':0.001,'cached_prefix_tokens':cached})
  rows.append({'round':ridx,'task_ids':[t.task_id for t in chosen],'replicas':replicas})
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text('\n'.join(json.dumps(x,separators=(',',':')) for x in rows)+'\n');print(json.dumps({'rounds':len(rows),'round_size':a.round_size,'workers':a.workers,'seed':a.seed}))
if __name__=='__main__':main()
