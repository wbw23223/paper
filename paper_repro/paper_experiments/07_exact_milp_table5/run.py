from __future__ import annotations
import argparse,json,statistics,time
from pathlib import Path
from paper_repro.batch.io import load_tasks,load_replicas,read_jsonl
from paper_repro.batch.scheduler import BatchScheduler
def main():
 p=argparse.ArgumentParser();p.add_argument('--tasks',type=Path,required=True);p.add_argument('--rounds',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int)
 a=p.parse_args();all_tasks=load_tasks(a.tasks);by_id={t.task_id:t for t in all_tasks};frozen=read_jsonl(a.rounds);frozen=frozen[:a.limit] if a.limit else frozen;rows=[]
 for state in frozen:
  tasks=[by_id[x] for x in state['task_ids']];replicas=load_replicas({'workers':len(state['replicas']),'replicas':state['replicas']});runs={}
  if not rows:BatchScheduler().schedule('COFLOW',tasks,replicas);BatchScheduler().schedule('Offline-Oracle',tasks,replicas)
  for label,method in (('COFLOW','COFLOW'),('Sequential','Option-First'),('Exact-MILP','Offline-Oracle')):
   scheduler=BatchScheduler();start=time.perf_counter();schedule=scheduler.schedule(method,tasks,replicas);elapsed=1000*(time.perf_counter()-start);runs[label]={'utility_s':schedule.predicted_utility_s,'time_ms':elapsed,'selected':len(schedule.selected),'candidate_pairs':schedule.diagnostics.get('candidate_pairs')}
  optimum=runs['Exact-MILP']['utility_s']
  for label in ('COFLOW','Sequential'):
   gap=100*(optimum-runs[label]['utility_s'])/max(abs(optimum),1e-12)
   if gap < -1e-6:raise ValueError(f"{label} exceeds exact optimum in round {state['round']}: {gap}")
   runs[label]['gap_pct']=max(0.0,gap)
  rows.append({'round':state['round'],'task_count':len(tasks),'runs':runs})
 if not rows:raise ValueError('empty frozen round set')
 summary={label:{'mean_gap_pct':statistics.mean(r['runs'][label]['gap_pct'] for r in rows),'max_gap_pct':max(r['runs'][label]['gap_pct'] for r in rows),'mean_time_ms':statistics.mean(r['runs'][label]['time_ms'] for r in rows)} for label in ('COFLOW','Sequential')}
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps({'rounds':rows,'summary':summary},indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
