from __future__ import annotations

import time

from .base import Backend, GenerationRequest, GenerationResult
from .http import request_json, retry


class SGLangNativeBackend(Backend):
    """SGLang `/generate` adapter, including patched CoFlow KV hints."""

    @property
    def headers(self):
        return {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}

    def health(self):
        try:
            status, obj = request_json(self.base_url + "/health", "GET", None, self.headers, min(self.timeout_s, 10))
            return {"ok": True, "status": status, "path": "/health", "response": obj}
        except Exception as exc:
            return {"ok": False, "errors": [repr(exc)]}

    def generate(self, request: GenerationRequest) -> GenerationResult:
        return retry(lambda: self._generate_once(request), self.retries)

    def _generate_once(self, req: GenerationRequest) -> GenerationResult:
        endpoint = self.base_url + "/generate"
        sampling = {"max_new_tokens": req.max_tokens, "temperature": req.temperature, "top_p": req.top_p}
        if req.seed is not None:
            sampling["seed"] = req.seed
        if req.kv_hint:
            sampling["custom_params"] = {"coflow_kv": req.kv_hint}
        sampling.update(req.extra)
        started = time.perf_counter()
        _, obj = request_json(endpoint, "POST", {"text": req.prompt, "sampling_params": sampling}, self.headers, self.timeout_s)
        latency = time.perf_counter() - started
        text = obj.get("text") or obj.get("output") or ""
        meta = obj.get("meta_info") or obj
        prompt = _int(meta.get("prompt_tokens", meta.get("input_tokens")))
        completion = _int(meta.get("completion_tokens", meta.get("output_tokens")))
        cached = _int(meta.get("cached_tokens", meta.get("cached_prompt_tokens")))
        ttft = _float(meta.get("ttft_s", meta.get("ttft")))
        return GenerationResult(text, latency, ttft, prompt, completion, cached, meta.get("finish_reason"), endpoint, obj)


def _int(value):
    try: return int(value)
    except (TypeError, ValueError): return None


def _float(value):
    try: return float(value)
    except (TypeError, ValueError): return None

