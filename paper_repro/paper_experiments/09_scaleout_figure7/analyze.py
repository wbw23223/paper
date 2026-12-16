from __future__ import annotations
import argparse,json,statistics
from pathlib import Path
def main():
 p=argparse.ArgumentParser();p.add_argument("--results",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
 rows=[json.loads(x) for x in a.results.read_text().splitlines() if x.strip()]
 groups={}
 for r in rows:
  c=r["condition"];groups.setdefault((c["dataset"],c["method"],c["workers"]),[]).append(r["metrics"]["mean_jct_s"])
 report=[{"dataset":d,"method":m,"workers":w,"mean_jct_s":statistics.mean(v),"sample_stddev_jct_s":statistics.stdev(v) if len(v)>1 else None,"n":len(v)} for (d,m,w),v in sorted(groups.items())]
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps({"figure7":report},indent=2)+"\n");return 0
if __name__=="__main__":raise SystemExit(main())
