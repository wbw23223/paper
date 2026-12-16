from __future__ import annotations
import argparse,json
from pathlib import Path
def main():
 p=argparse.ArgumentParser();p.add_argument("--results",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
 rows=[json.loads(x) for x in a.results.read_text().splitlines() if x.strip()]
 by={(r["condition"]["workers"],r["condition"]["method"]):r["metrics"] for r in rows}
 report=[]
 for workers in sorted({k[0] for k in by}):
  j=by[workers,"COFLOW"];s=by[workers,"COFLOW-Sequential"]
  report.append({"workers":workers,"mean_jct_gain_pct":100*(s["mean_jct_s"]-j["mean_jct_s"])/s["mean_jct_s"],"p95_gain_pct":100*(s["p95_jct_s"]-j["p95_jct_s"])/s["p95_jct_s"],"ttft_gain_pct":100*(s["mean_ttft_s"]-j["mean_ttft_s"])/s["mean_ttft_s"],"extra_time_ms":j["mean_scheduler_ms"]-s["mean_scheduler_ms"]})
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps({"table4":report},indent=2)+"\n");return 0
if __name__=="__main__":raise SystemExit(main())
