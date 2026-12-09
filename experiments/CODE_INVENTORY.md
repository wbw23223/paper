# Code inventory and canonicalization

## Canonical paths

| Purpose | Path | Status |
|---|---|---|
| Core reusable prototype | `coflow_prototype/coflow/` | Keep; library-shaped implementation |
| Current real-system runner | `coflow-exp-v1/scripts/run_math_6methods_doc_v3.py` | Canonical legacy runner pending extraction |
| Current multi-dataset launcher | `coflow-exp-v1/scripts/run_3datasets_3concs_6methods_restart_v4.sh` | Server-specific adapter only |
| Current accuracy/metric summary | `coflow-exp-v1/scripts/summarize_quality_realacc_required_metrics_v4.py` | Canonical legacy summarizer |
| Backend modifications | `coflow-exp-v1/sglang_patch_v046_scripted/` | Pin upstream commit/image and isolate patch set |
| Stable experiment specification | `experiments/configs/` | New public interface |

## Historical/generated material

Do not delete these until paper numbers have been regenerated and checksummed:

- `coflow-exp-v1/results/`, `service_logs/`, and `nohup.out`;
- `scripts/__pycache__/` and backend `__pycache__/` (generated, safe to exclude);
- files ending in `.bak_*` (historical snapshots);
- older `run_*_vN.py`, `summarize_*_vN.py`, probes, monitors, and one-off patchers.

After verification, move historical scripts to `archive/` rather than mixing
them with public entry points. Add a manifest mapping every paper table/figure
to a config digest, raw result directory, and summarizer commit.

## Known reproducibility blockers

1. Launch scripts contain `/home/lthpc/wbw23223/...` absolute paths.
2. Dataset menus and `latest_*.txt` pointers select mutable results implicitly.
3. GPU model/backend parameters are split between shell scripts and Python CLI.
4. Some summaries contain `nan` for prefill and TTFT.
5. Dataset names evolved (`livebench30` versus PubMedQA in the submitted paper).
6. The submitted eight-worker vLLM setup and the checked-in two-replica SGLang
   evolution must be treated as different experimental generations.

