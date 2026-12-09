# Real backend setup

## vLLM

Install a vLLM version compatible with the host CUDA/PyTorch stack, then start
one process per GPU:

```bash
MODEL=Qwen/Qwen2.5-1.5B-Instruct GPU=0 PORT=8000 bash paper_repro/scripts/start_vllm_replica.sh
MODEL=Qwen/Qwen2.5-1.5B-Instruct GPU=1 PORT=8001 bash paper_repro/scripts/start_vllm_replica.sh
```

Set `kind` to `vllm`. Prefix caching is enabled, but stock vLLM does not accept
the paper's SGLang-specific KV-retention hint.

## SGLang

For ordinary SGLang, start replicas with:

```bash
MODEL=Qwen/Qwen2.5-1.5B-Instruct GPU=0 PORT=30000 bash paper_repro/scripts/start_sglang_replica.sh
MODEL=Qwen/Qwen2.5-1.5B-Instruct GPU=1 PORT=30001 bash paper_repro/scripts/start_sglang_replica.sh
```

Use `kind: sglang_openai` for streamed TTFT and usage reporting. Use
`kind: sglang_native` when the checked-in CoFlow SGLang patch is installed and
KV hints are required. Native mode uses `/generate`; TTFT is available only if
the patched server returns `ttft_s`/`ttft` in `meta_info`.

## Preflight

1. Run `doctor` and require every endpoint to report `ok: true`.
2. Run a one-row menu and inspect `raw.jsonl` for prompt/completion/cached token
   counts and TTFT.
3. Keep backend kind, package versions, model revision, GPU type, server flags,
   and endpoint count in the experiment manifest.
4. Do not mix vLLM and SGLang rows in one aggregate table.

