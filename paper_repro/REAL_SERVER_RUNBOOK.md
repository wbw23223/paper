# Quick Sequential vs Joint experiment on a real SGLang server

This runbook assumes Linux, Python 3.12, two NVIDIA GPUs, working CUDA drivers,
and SGLang already installed. Run every command from the repository root.

## 1. Create an isolated environment

```bash
python3.12 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r paper_repro/requirements-real.txt
# Install the SGLang build appropriate for the server if it is not already in this venv.
python -c "import sglang; print(sglang.__version__)"
nvidia-smi
```

Do not change the installed CUDA/PyTorch/SGLang versions after formal runs.
Record them in the experiment notes.

## 2. Download the model

```bash
mkdir -p models data prepared outputs logs
hf download Qwen/Qwen2.5-1.5B-Instruct \
  --local-dir models/Qwen2.5-1.5B-Instruct
```

If the server accesses Hugging Face through a mirror, set `HF_ENDPOINT` before
the command. Do not commit an access token to configuration files.

## 3. Download MATH test data

```bash
python -m paper_repro.tools.download_math \
  --split test --limit 250 --output data/math_test_250.jsonl
```

To use an existing file instead, copy it to the server and replace the input
path in the next step.

## 4. Build the option menu and verified gold answers

Start with 24 tasks for a fast result:

```bash
python -m paper_repro.tools.prepare_math \
  --input data/math_test_250.jsonl \
  --menu prepared/math24_menu.jsonl \
  --gold prepared/math24_gold.jsonl \
  --limit 24 --seed 11
```

The converter extracts the final balanced `\\boxed{...}` expression from the
official solution and creates four prompt realizations per problem. Inspect:

```bash
wc -l prepared/math24_menu.jsonl prepared/math24_gold.jsonl
head -n 1 prepared/math24_menu.jsonl
head -n 3 prepared/math24_gold.jsonl
```

## 5. Start two independent SGLang replicas

Open two shells. Each replica must use a different GPU.

Replica 0:

```bash
source .venv/bin/activate
MODEL="$PWD/models/Qwen2.5-1.5B-Instruct" GPU=0 PORT=30000 \
  bash paper_repro/scripts/start_sglang_replica.sh 2>&1 | tee logs/sglang-30000.log
```

Replica 1:

```bash
source .venv/bin/activate
MODEL="$PWD/models/Qwen2.5-1.5B-Instruct" GPU=1 PORT=30001 \
  bash paper_repro/scripts/start_sglang_replica.sh 2>&1 | tee logs/sglang-30001.log
```

Wait for model loading to finish. Two replicas on one GPU are acceptable only
for functional debugging, not for paper measurements.

## 6. Configure and check the backend

```bash
cp paper_repro/configs/real_backend.example.json backend.json
```

Use this minimal configuration:

```json
{
  "kind": "sglang_openai",
  "model": "models/Qwen2.5-1.5B-Instruct",
  "api_key": "EMPTY",
  "endpoints": ["http://127.0.0.1:30000", "http://127.0.0.1:30001"],
  "timeout_s": 600,
  "retries": 1,
  "stream": true,
  "max_tokens": 192,
  "temperature": 0.0,
  "top_p": 1.0,
  "concurrency": 8,
  "chat_template_kwargs": {"enable_thinking": false}
}
```

The `model` value must match the model name accepted by the servers. Check:

```bash
python -m paper_repro.cli doctor --backend-config backend.json
curl -s http://127.0.0.1:30000/v1/models
```

## 7. Run the fast real-system experiment

```bash
python -m paper_repro.cli quick-joint-real \
  --backend-config backend.json \
  --menu prepared/math24_menu.jsonl --dataset MATH \
  --limit 24 --rounds 3 --warmup 1 --seed 11 \
  --output outputs/quick-joint-math24
```

This makes 24 x 3 x 2 = 144 measured workflow requests, plus warm-up. It uses
the same tasks and seeds and alternates policy order across rounds.

## 8. Evaluate mathematical accuracy

```bash
python -m paper_repro.tools.evaluate_math \
  --raw outputs/quick-joint-math24/raw.jsonl \
  --gold prepared/math24_gold.jsonl \
  --output outputs/quick-joint-math24/accuracy.json
```

Read the results:

```bash
cat outputs/quick-joint-math24/report.md
cat outputs/quick-joint-math24/accuracy.json
```

Positive `mean_jct_improvement_pct` means Joint is faster. Treat the result as
preliminary if its 95% interval crosses zero, either method has failures, or
their accuracies differ materially.

## 9. Expand after the smoke run

Once the pipeline works, prepare 96 or 250 tasks and use five rounds:

```bash
python -m paper_repro.tools.prepare_math \
  --input data/math_test_250.jsonl --menu prepared/math96_menu.jsonl \
  --gold prepared/math96_gold.jsonl --limit 96 --seed 11

python -m paper_repro.cli quick-joint-real \
  --backend-config backend.json --menu prepared/math96_menu.jsonl \
  --dataset MATH --limit 96 --rounds 5 --warmup 2 --seed 11 \
  --output outputs/joint-math96
```

Archive `backend.json`, server logs, prepared menu/gold, raw JSONL, report,
accuracy, GPU model, package versions, and the Git commit used for the run.

