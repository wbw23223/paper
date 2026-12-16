from __future__ import annotations
import argparse,json,statistics
from collections import defaultdict
from pathlib import Path
from transformers import AutoTokenizer
from paper_repro.batch.dynamic_runner import Workflow,materialize,STAGE_SPECS,PROFILED_DECODE_TOKENS,REFERENCE_SLO_SLACK_S
from paper_repro.paper_experiments.common.protocol import load
EXP=Path(__file__).resolve().parents[1]/"03_main_fixed_c2_table2"
def read(path):return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
def main():
 p=argparse.ArgumentParser(description="Freeze measured 8-worker profiles and replay tasks")
 p.add_argument("--root",type=Path,default=Path.cwd())
 p.add_argument("--table2-results",type=Path,required=True)
 p.add_argument("--output",type=Path,required=True)
 p.add_argument("--quality-target",type=float,default=.95)
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 results=read(a.table2_results)
 source={}
 for dataset in ("math","humaneval","pubmedqa"):
  matches=[r for r in results if r["condition"]=={"dataset":dataset,"method":"COFLOW","seed":11}]
  if len(matches)!=1:raise ValueError(f"missing seed 11 COFLOW: {dataset}")
  source[dataset]=read(a.root/matches[0]["raw_path"])
 configs={d:load(EXP/"configs"/f"{d}.server.json") for d in source}
 model=configs["math"]["model"]
 tokenizer=AutoTokenizer.from_pretrained(model,trust_remote_code=True)
 profiles={}
 for dataset,raw in source.items():
  stage_times={stage:statistics.mean(r["request_latency_s"] for r in raw if r["stage"]==stage) for stage in range(4)}
  cfg=configs[dataset]
  profiles[dataset]={"stage_specs":cfg.get("stage_specs",STAGE_SPECS),"profiled_decode_tokens":cfg.get("profiled_decode_tokens",PROFILED_DECODE_TOKENS),"profiled_service_s":[stage_times[i] for i in range(4)],"workflow_label":cfg["workflow_label"]}
 def make(dataset,limit):
  raw=source[dataset];by_workflow=defaultdict(dict)
  for r in raw:by_workflow[r["workflow_id"]][r["stage"]]=r
  manifest=read(a.root/"data/system96"/f"{dataset}.jsonl")[:limit]
  frozen=[]
  for item in manifest:
   wid=item["workflow_id"]; stages=by_workflow[wid]
   if len(stages)!=4:raise ValueError(f"incomplete history: {wid}")
   history=[]
   for stage in range(4):
    workflow=Workflow(wid,item["problem"],item["gold"],float(item["arrival_s"]),a.quality_target,dataset,stage,list(history))
    profile=profiles[dataset]
    task=materialize(workflow,tokenizer,profile["stage_specs"],profile["profiled_decode_tokens"],profile["profiled_service_s"],REFERENCE_SLO_SLACK_S,profile["workflow_label"])
    frozen.append({"task_id":task.task_id,"workflow_id":wid,"dataset":dataset,"source_dataset":dataset,"arrival_s":task.arrival_s,"stage":stage,"quality_target":a.quality_target,"reference_jct_s":task.reference_jct_s,"deferral_cost_s":task.deferral_cost_s,"options":[{"name":o.name,"prompt":o.prompt,"prompt_tokens":o.prompt_tokens,"decode_tokens":o.decode_tokens,"predicted_quality":o.predicted_quality,"post_jct_s":o.post_jct_s,"decode_time_s":o.decode_time_s,"prompt_ids":list(o.metadata["prompt_ids"]),"stage":stage} for o in task.options]})
    history.append(stages[stage]["output_text"])
  return frozen,manifest
 math,math_manifest=make("math",96)
 mixed=[];mixed_manifest=[]
 for dataset in ("math","humaneval","pubmedqa"):
  part,manifest=make(dataset,32);mixed+=part;mixed_manifest+=manifest
 for name,rows in (("math",math),("mixed",mixed)):
  (a.output/f"{name}.tasks.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
 (a.root/"data/system96/mixed.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in mixed_manifest))
 config=dict(configs["math"]);config["endpoints"]=[]
 config["replicas"]=[{"service_budget_s":90.0,"prefill_s_per_token":.001,"cached_prefix_tokens":{}} for _ in range(8)]
 config["dataset_profiles"]=profiles
 (a.output/"measured_profile.json").write_text(json.dumps(config,indent=2)+"\n")
 print(json.dumps({"math_tasks":len(math),"mixed_tasks":len(mixed),"profiles":list(profiles)}))
 return 0
if __name__=="__main__":raise SystemExit(main())
