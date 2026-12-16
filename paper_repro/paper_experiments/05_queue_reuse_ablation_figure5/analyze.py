from __future__ import annotations
import argparse,json,statistics
from pathlib import Path
def main():
 p=argparse.ArgumentParser();p.add_argument("--results",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
 rows=[json.loads(x) for x in a.results.read_text().splitlines() if x.strip()]
 index={(r["condition"]["panel"],r["condition"]["dataset"],r["condition"]["cache_fraction"],r["condition"]["seed"],r["condition"]["variant"]):r for r in rows}
 out=[]
 for panel,dataset,fraction,seed,variant in index:
  if variant!="COFLOW":continue
  other="without_queue" if panel=="queue_coordination" else "without_reuse"
  key=(panel,dataset,fraction,seed,other)
  if key not in index:raise ValueError(f"missing pair {key}")
  baseline=index[key]["metrics"]["mean_jct_s"];joint=index[(panel,dataset,fraction,seed,variant)]["metrics"]["mean_jct_s"]
  gain=100*(baseline/joint-1) if panel=="queue_coordination" else 100*(baseline-joint)/baseline
  out.append({"panel":panel,"dataset":dataset,"cache_fraction":fraction,"seed":seed,"gain_pct":gain})
 summary={}
 for r in out:
  key=(r["panel"],r["dataset"],r["cache_fraction"]);summary.setdefault(key,[]).append(r["gain_pct"])
 report={"pairs":out,"summary":[{"panel":k[0],"dataset":k[1],"cache_fraction":k[2],"mean_gain_pct":statistics.mean(v),"sample_stddev":statistics.stdev(v) if len(v)>1 else None,"n":len(v)} for k,v in summary.items()]}
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+"\n");return 0
if __name__=="__main__":raise SystemExit(main())
