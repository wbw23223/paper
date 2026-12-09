from __future__ import annotations

from .openai_compatible import OpenAICompatibleBackend
from .sglang_native import SGLangNativeBackend


def create_backend(kind: str, base_url: str, api_key: str = "EMPTY", timeout_s: float = 600, retries: int = 2, **kwargs):
    kind = kind.lower().replace("-", "_")
    if kind in {"vllm", "openai", "sglang_openai"}:
        return OpenAICompatibleBackend(base_url, api_key, timeout_s, retries, chat_template_kwargs=kwargs.get("chat_template_kwargs"), supports_kv_hint=(kind == "sglang_openai"))
    if kind in {"sglang", "sglang_native"}:
        return SGLangNativeBackend(base_url, api_key, timeout_s, retries)
    raise ValueError(f"unsupported backend {kind!r}; use vllm, sglang_openai, or sglang_native")

