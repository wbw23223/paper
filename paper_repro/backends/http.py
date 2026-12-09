from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Iterator


class BackendHTTPError(RuntimeError):
    pass


def request_json(url: str, method: str, payload: dict | None, headers: dict[str, str], timeout_s: float) -> tuple[int, dict]:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as response:
            raw = response.read().decode("utf-8", errors="replace")
            return response.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        raise BackendHTTPError(f"HTTP {exc.code} {url}: {raw[:2000]}") from exc
    except urllib.error.URLError as exc:
        raise BackendHTTPError(f"request failed {url}: {exc}") from exc


def stream_sse(url: str, payload: dict, headers: dict[str, str], timeout_s: float) -> Iterator[tuple[float, dict]]:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                data = line[5:].strip() if line.startswith("data:") else line
                if data == "[DONE]":
                    break
                try:
                    yield time.perf_counter() - started, json.loads(data)
                except json.JSONDecodeError:
                    continue
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        raise BackendHTTPError(f"HTTP {exc.code} {url}: {raw[:2000]}") from exc
    except urllib.error.URLError as exc:
        raise BackendHTTPError(f"stream failed {url}: {exc}") from exc


def retry(operation, retries: int):
    error = None
    for attempt in range(retries + 1):
        try:
            return operation()
        except (BackendHTTPError, TimeoutError) as exc:
            error = exc
            if attempt == retries:
                break
            time.sleep(min(2.0, 0.15 * (2 ** attempt)))
    raise error

