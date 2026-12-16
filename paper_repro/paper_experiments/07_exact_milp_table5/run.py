from __future__ import annotations
import argparse,json,statistics,time
from pathlib import Path
from paper_repro.batch.io import load_tasks,load_replicas
from paper_repro.batch.scheduler import BatchScheduler
def main():
 p=argparse.ArgumentParser(description="Table V exact per-round optimization")
 p.add_argument("--tasks",type=Path,required=True)
 p.add_argument("--profile",type=Path,required=True)
 p.add_argument("--output",type=Path,required=True)
 p.add_argument("--round-size",type=int,default=8)
 a=p.parse_args();tasks=load_tasks(a.tasks);profile=json.loads(a.profile.read_text())
 replicas=load_replicas(profile); rows=[]
 for start in range(0,len(tasks),a.round_size):
  batch=tasks[start:start+a.round_size]
  if not batch:continue
  rounds={}
  for label,method in (("COFLOW","COFLOW"),("Sequential","Option-First"),("Exact-MILP","Offline-Oracle")):
   t=time.perf_counter();schedule=BatchScheduler().schedule(method,batch,replicas)
   rounds[label]={"utility_s":schedule.predicted_utility_s,"time_ms":1000*(time.perf_counter()-t)}
  optimum=rounds["Exact-MILP"]["utility_s"]
  for label in ("COFLOW","Sequential"):
   rounds[label]["gap_pct"]=100*(optimum-rounds[label]["utility_s"])/max(abs(optimum),1e-12)
   if rounds[label]["gap_pct"] < -1e-5:raise ValueError("heuristic exceeds exact optimum; check objective parity")
  rows.append({"round":start//a.round_size,"task_count":len(batch),"runs":rounds})
 if not rows:raise ValueError("empty task trace")
 a.output.parent.mkdir(parents=True,exist_ok=True)
 summary={label:{"mean_gap_pct":statistics.mean(r["runs"][label]["gap_pct"] for r in rows),"max_gap_pct":max(r["runs"][label]["gap_pct"] for r in rows),"mean_time_ms":statistics.mean(r["runs"][label]["time_ms"] for r in rows)} for label in ("COFLOW","Sequential")}
 a.output.write_text(json.dumps({"rounds":rows,"summary":summary},indent=2)+"\n")
 return 0
if __name__=="__main__":raise SystemExit(main())
