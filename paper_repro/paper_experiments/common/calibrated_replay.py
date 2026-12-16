from __future__ import annotations
import math, statistics, time
from collections import defaultdict
from dataclasses import replace
from paper_repro.batch.live_state import RadixCacheMirror
from paper_repro.batch.scheduler import BatchScheduler

def replay(tasks, replicas, method, concurrency_per_worker=6, token_capacity=53779):
    """Deterministic CPU replay using frozen option prompts and measured service profiles."""
    scheduler=BatchScheduler()
    caches={r.replica_id:RadixCacheMirror(token_capacity) for r in replicas}
    available={r.replica_id:0.0 for r in replicas}
    rows=[]; now=0.0
    groups=defaultdict(list)
    for task in tasks: groups[int(task.metadata.get("stage",0))].append(task)
    for stage in sorted(groups):
      pending=list(groups[stage])
      no_progress=0
      while pending:
        ready=pending[:max(1,concurrency_per_worker*len(replicas))]
        rest=pending[len(ready):]
        snapshots=[]
        for replica in replicas:
          rid=replica.replica_id;cached={}
          for task in ready:
            for option in task.feasible_options:
              ids=tuple(option.metadata.get("prompt_ids",()))
              cached[f"{task.task_id}::{option.name}"]=caches[rid].match(ids) if ids else 0
          snapshots.append(replace(replica,queue_wait_s=max(0.0,available[rid]-now),cached_prefix_tokens=cached))
        started=time.perf_counter();schedule=scheduler.schedule(method,ready,snapshots)
        solve_ms=1000*(time.perf_counter()-started)
        selected={p.task_id:p for p in schedule.selected}
        if not selected:
          no_progress+=1
          if no_progress>64:raise RuntimeError(f"{method}: no feasible progress for stage {stage}")
          now+=1.0; pending=[replace(t,deferral_age=t.deferral_age+1) for t in ready]+rest
          continue
        no_progress=0
        task_index={t.task_id:t for t in ready}
        for pair in schedule.selected:
          task=task_index[pair.task_id]
          option=next(o for o in task.options if o.name==pair.option_name)
          rid=pair.replica_id
          start=max(now,available[rid],task.arrival_s)
          finish=start+pair.service_s
          available[rid]=finish
          ids=tuple(option.metadata.get("prompt_ids",()))
          if ids:caches[rid].insert(ids,1000 if stage<3 else 0)
          rows.append({"task_id":task.task_id,"workflow_id":task.workflow_id,"stage":stage,"method":method,"option":pair.option_name,"replica":rid,"arrival_s":task.arrival_s,"start_s":start,"finish_s":finish,"jct_s":finish-task.arrival_s+option.post_jct_s,"ttft_s":start-task.arrival_s+pair.uncached_tokens*replicas[rid].prefill_s_per_token,"reused_tokens":pair.reused_tokens,"scheduler_ms":solve_ms})
        pending=[replace(t,deferral_age=t.deferral_age+1) for t in ready if t.task_id not in selected]+rest
        future=[t for t in available.values() if t>now]
        if future:now=min(future)
      now=max(available.values())
    final=[r for r in rows if r["stage"]==max(groups)]
    jcts=[r["jct_s"] for r in final]
    if len(rows)!=len(tasks):raise RuntimeError("incomplete replay")
    return rows,{"tasks":len(rows),"workflows":len(final),"mean_jct_s":statistics.mean(jcts),"p95_jct_s":sorted(jcts)[max(0,math.ceil(.95*len(jcts))-1)],"mean_ttft_s":statistics.mean(r["ttft_s"] for r in rows),"mean_scheduler_ms":statistics.mean(r["scheduler_ms"] for r in rows)}
