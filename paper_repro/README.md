# CoFlow paper reproduction

Clean-room, self-contained reproduction of the experimental workflow in
Section V of the paper. It does not import the historical `coflow-exp-v1`
scripts.

The default backend is a deterministic, measurement-calibrated simulator. It
reproduces the *experimental procedure* and produces auditable tables; it is
not a substitute for the paper's eight-GPU measurements. A real serving
adapter can implement the same backend interface later.

## Run

```bash
python -m paper_repro.cli list
python -m paper_repro.cli run main --config paper_repro/configs/default.json
python -m paper_repro.cli run-all --config paper_repro/configs/default.json
python -m unittest discover -s paper_repro/tests -v
```

## Real vLLM/SGLang backend

Copy `configs/real_backend.example.json`, set `kind` to `vllm`,
`sglang_openai`, or `sglang_native`, and list every replica URL.

```bash
python -m paper_repro.cli doctor --backend-config backend.json
python -m paper_repro.cli run-real --backend-config backend.json \
  --menu /path/to/menu.jsonl --dataset MATH --method CoFlow \
  --seed 11 --output paper_repro/outputs/real-math
```

For a fast real-system comparison of sequential option-first selection and
joint option-replica selection, use the paired crossover experiment:

```bash
python -m paper_repro.cli quick-joint-real \
  --backend-config backend.json --menu /path/to/menu.jsonl --dataset MATH \
  --limit 24 --rounds 3 --warmup 1 \
  --output paper_repro/outputs/quick-joint
```

This requires at least two replica endpoints and at least two options per
workflow. It uses the same prompts and seeds for both policies, alternates
AB/BA policy order across rounds, and reports paired JCT/TTFT improvements,
95% bootstrap confidence intervals, win rate, decision disagreement, and
scheduler overhead. Positive improvement means Joint is faster.

Before the formal comparison, build a task-specific quality-feasible option
set using real model outputs:

```bash
python -m paper_repro.tools.profile_options_real \
  --backend-config backend.json --menu prepared/math24_menu.jsonl \
  --gold prepared/math24_gold.jsonl --limit 24 --seed 101 \
  --output-dir outputs/quality-profile
```

Only options that produce the verified gold answer are retained. Tasks with
fewer than two correct options are excluded from the joint comparison. Use
the generated `feasible_menu.jsonl` as the input to `quick-joint-real`.

`vllm` and `sglang_openai` use `/v1/chat/completions`. Streaming is enabled
by default to measure TTFT and requests `stream_options.include_usage`.
`sglang_native` uses `/generate` and supports the patched
`sampling_params.custom_params.coflow_kv` interface. Run `doctor` before an
experiment; `run-real` exits nonzero if any request fails.

Stock vLLM does not implement the SGLang-specific `coflow_kv` extension, so
the vLLM adapter deliberately omits that field instead of sending an invalid
request. Queue-aware option/replica selection still works; scheduler-guided
KV retention requires the supplied SGLang patch or an equivalent vLLM engine
extension.

Outputs are written under `paper_repro/outputs/<timestamp>/`:

- `manifest.json`: exact configuration and environment;
- `<experiment>/raw.jsonl`: one record per workflow;
- `<experiment>/summary.csv`: aggregate values;
- `<experiment>/summary.md`: paper-readable table.

## Experiments

| CLI name | Paper target | Module |
|---|---|---|
| `quality_cost` | Figure 3 | `experiments/quality_cost.py` |
| `main` | Table II | `experiments/main.py` |
| `load` | Figure 4 | `experiments/load.py` |
| `ablation` | Figure 5 | `experiments/ablation.py` |
| `option_diversity` | Table III | `experiments/option_diversity.py` |
| `joint` | Table IV | `experiments/joint.py` |
| `scaleout` | Figure 7 | `experiments/scaleout.py` |

Use `--quick` for a smoke run. Do not compare simulated absolute numbers with
the paper until the calibration block has been replaced by measurements from
the target backend.

