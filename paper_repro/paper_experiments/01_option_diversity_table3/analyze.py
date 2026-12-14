from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

OPTIONS = ("C1_append_only", "C2_stable_prefix", "C3_reorder", "C4_rewrite")


def summarize(root: Path, quality_floor: float) -> list[dict]:
    out = []
    for option in OPTIONS:
        jcts, ttfts, accuracies = [], [], []
        for report_path in sorted((root / option).glob("rep_*/report.json")):
            report = json.loads(report_path.read_text(encoding="utf-8"))
            jcts.append(float(report["mean_jct_s"]))
            ttfts.append(float(report.get("mean_ttft_s", report.get("ttft_mean_s", 0.0))))
            if "accuracy_pct" in report:
                accuracies.append(float(report["accuracy_pct"]))
        if jcts:
            accuracy = statistics.mean(accuracies) if accuracies else float("nan")
            out.append({"option": option, "mean_jct_s": statistics.mean(jcts),
                        "mean_ttft_s": statistics.mean(ttfts), "accuracy_pct": accuracy,
                        "quality_feasible": not accuracies or accuracy >= quality_floor})
    baseline = next((row for row in out if row["option"] == "C2_stable_prefix"), None)
    if not baseline:
        raise ValueError("C2 results are required for normalization")
    for row in out:
        row["jct_over_c2"] = row["mean_jct_s"] / baseline["mean_jct_s"]
        row["ttft_over_c2"] = row["mean_ttft_s"] / baseline["mean_ttft_s"] if baseline["mean_ttft_s"] else None
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--quality-floor", type=float, default=0.0, help="accuracy percentage")
    args = p.parse_args()
    rows = summarize(args.input, args.quality_floor)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    with (args.output / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    lines = ["| Option | Mean JCT/C2 | Reuse TTFT/C2 | Accuracy |", "|---|---:|---:|---:|"]
    for row in rows:
        mark = "" if row["quality_feasible"] else "†"
        ttft = "n/a" if row["ttft_over_c2"] is None else f"{row['ttft_over_c2']:.3f}"
        acc = "n/a" if row["accuracy_pct"] != row["accuracy_pct"] else f"{row['accuracy_pct']:.2f}%"
        lines.append(f"| {row['option']}{mark} | {row['jct_over_c2']:.3f} | {ttft} | {acc} |")
    (args.output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
