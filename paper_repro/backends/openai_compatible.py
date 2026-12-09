from __future__ import annotations

import time
from typing import Any
from urllib.request import Request, urlopen

from .base import Backend, GenerationRequest, GenerationResult
from .http import request_json, retry, stream_sse


def _usage(obj: dict[str, Any]) -> tuple[int | None, int | None, int | None]:
    usage = obj.get("usage") or {}
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    details = usage.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens", usage.get("cached_tokens"))
    return _integer(prompt), _integer(completion), _integer(cached)


def _integer(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class OpenAICompatibleBackend(Backend):
    """vLLM and SGLang OpenAI-compatible chat-completions adapter."""

    def __init__(self, *args, chat_template_kwargs: dict | None = None, supports_kv_hint: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.chat_template_kwargs = chat_template_kwargs or {}
        self.supports_kv_hint = supports_kv_hint

    @property
    def headers(self):
        return {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}

    def health(self) -> dict[str, Any]:
        errors = []
        for path in ("/health", "/v1/models"):
            try:
                status, obj = request_json(self.base_url + path, "GET", None, self.headers, min(self.timeout_s, 10))
                return {"ok": True, "status": status, "path": path, "response": obj}
            except Exception as exc:
                errors.append(repr(exc))
        return {"ok": False, "errors": errors}

    def payload(self, req: GenerationRequest) -> dict[str, Any]:
        payload = {
            "model": req.model, "messages": [{"role": "user", "content": req.prompt}],
            "max_tokens": req.max_tokens, "temperature": req.temperature,
            "top_p": req.top_p, "stream": req.stream,
        }
        if req.seed is not None:
            payload["seed"] = req.seed
        if req.stream:
            payload["stream_options"] = {"include_usage": True}
        if self.chat_template_kwargs:
            payload["chat_template_kwargs"] = self.chat_template_kwargs
        if req.kv_hint and self.supports_kv_hint:
            payload["custom_params"] = {"coflow_kv": req.kv_hint}
        payload.update(req.extra)
        return payload

    def generate(self, request: GenerationRequest) -> GenerationResult:
        return retry(lambda: self._generate_once(request), self.retries)

    def flush_cache(self) -> None:
        request = Request(self.base_url + "/flush_cache", data=b"", headers=self.headers, method="POST")
        with urlopen(request, timeout=min(self.timeout_s, 30)) as response:
            response.read()

    def _generate_once(self, req: GenerationRequest) -> GenerationResult:
        endpoint = self.base_url + "/v1/chat/completions"
        payload = self.payload(req)
        started = time.perf_counter()
        if not req.stream:
            _, obj = request_json(endpoint, "POST", payload, self.headers, self.timeout_s)
            latency = time.perf_counter() - started
            choice = (obj.get("choices") or [{}])[0]
            text = (choice.get("message") or {}).get("content") or choice.get("text") or ""
            p, c, cached = _usage(obj)
            return GenerationResult(text, latency, None, p, c, cached, choice.get("finish_reason"), endpoint, obj)

        text_parts, ttft, usage_obj, finish_reason, last_obj = [], None, {}, None, {}
        for elapsed, obj in stream_sse(endpoint, payload, self.headers, self.timeout_s):
            last_obj = obj
            choices = obj.get("choices") or []
            if choices:
                choice = choices[0]
                delta = choice.get("delta") or {}
                content = delta.get("content") or choice.get("text") or ""
                if content:
                    if ttft is None:
                        ttft = elapsed
                    text_parts.append(content)
                finish_reason = choice.get("finish_reason") or finish_reason
            if obj.get("usage"):
                usage_obj = obj
        latency = time.perf_counter() - started
        p, c, cached = _usage(usage_obj)
        return GenerationResult("".join(text_parts), latency, ttft, p, c, cached, finish_reason, endpoint, last_obj)

