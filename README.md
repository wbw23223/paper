# CoFlow experiment reproduction

This repository contains a clean experimental entry point and an independent
reproduction framework for the CoFlow paper.

- `paper_repro/`: runnable simulation plus vLLM/SGLang backend adapters.
- `experiments/`: paper/revision experiment matrices and review-response plan.

Start with [`paper_repro/README.md`](paper_repro/README.md). For real servers,
see [`paper_repro/BACKENDS.md`](paper_repro/BACKENDS.md).

```bash
python -m paper_repro.cli list
python -m unittest discover -s paper_repro/tests -v
```

