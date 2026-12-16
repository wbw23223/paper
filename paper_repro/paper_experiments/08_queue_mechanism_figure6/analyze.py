from __future__ import annotations
import argparse,json,statistics
from pathlib import Path
FIELDS=("predicted_reuse_ratio","worker_load_cv","peak_waiting_s","reuse_stage_ttft_s")
def main():
 p=argparse.ArgumentParser();p.add_argument("--results",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
 rows=[json.loads(x) for x in a.results.read_text().splitlines() if x.strip()]
 grouped={}
 for r in rows:grouped.setdefault(r["condition"]["method"],[]).append(r["metrics"])
 means={m:{f:statistics.mean(v[f] for v in items) for f in FIELDS} for m,items in grouped.items()}
 if "Static" not in means:raise ValueError("Static reference missing")
 reference=means["Static"]
 report={}
 for method,metrics in means.items():
  report[method]={"reuse_increase_pp":100*(metrics["predicted_reuse_ratio"]-reference["predicted_reuse_ratio"]),"worker_cv_increase":metrics["worker_load_cv"]-reference["worker_load_cv"],"peak_waiting_normalized":metrics["peak_waiting_s"]/max(reference["peak_waiting_s"],1e-12),"reuse_stage_ttft_normalized":metrics["reuse_stage_ttft_s"]/max(reference["reuse_stage_ttft_s"],1e-12),"seeds":len(grouped[method])}
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps({"figure6":report},indent=2)+"\n");return 0
if __name__=="__main__":raise SystemExit(main())
