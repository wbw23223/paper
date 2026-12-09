import json
import threading
import time
import unittest
import tempfile
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from paper_repro.backends import GenerationRequest, create_backend
from paper_repro.models import Option, Workflow
from paper_repro.quick_joint import run_quick_joint


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    requests = []

    def log_message(self, *_):
        pass

    def do_GET(self):
        body = json.dumps({"status": "ok"}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length))
        Handler.requests.append((self.path, payload))
        if self.path == "/generate":
            obj = {"text": "native answer", "meta_info": {"prompt_tokens": 10, "completion_tokens": 2, "cached_tokens": 4, "ttft_s": 0.02}}
            body = json.dumps(obj).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body); return
        if payload.get("stream"):
            events = [
                {"choices": [{"delta": {"content": "hello "}, "finish_reason": None}]},
                {"choices": [{"delta": {"content": "world"}, "finish_reason": "stop"}]},
                {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 3}}},
            ]
            data = "".join("data: " + json.dumps(x) + "\n\n" for x in events) + "data: [DONE]\n\n"
            body = data.encode()
            self.send_response(200); self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body); return
        obj = {"choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 9, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 2}}}
        body = json.dumps(obj).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)


class BackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True); cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown(); cls.server.server_close(); cls.thread.join()

    def setUp(self):
        Handler.requests.clear()

    def test_openai_stream_and_usage(self):
        backend = create_backend("sglang_openai", self.url, timeout_s=5, retries=0)
        result = backend.generate(GenerationRequest("prompt", "model", stream=True, kv_hint={"priority": 1}))
        self.assertEqual(result.text, "hello world")
        self.assertIsNotNone(result.ttft_s)
        self.assertEqual((result.prompt_tokens, result.completion_tokens, result.cached_tokens), (10, 2, 3))
        self.assertEqual(Handler.requests[0][1]["custom_params"]["coflow_kv"]["priority"], 1)

    def test_stock_vllm_does_not_receive_sglang_extension(self):
        backend = create_backend("vllm", self.url, timeout_s=5, retries=0)
        backend.generate(GenerationRequest("prompt", "model", stream=False, kv_hint={"priority": 1}))
        self.assertNotIn("custom_params", Handler.requests[0][1])

    def test_openai_nonstream(self):
        backend = create_backend("sglang_openai", self.url, timeout_s=5, retries=0)
        result = backend.generate(GenerationRequest("prompt", "model", stream=False))
        self.assertEqual(result.text, "answer")
        self.assertEqual(result.cached_tokens, 2)

    def test_sglang_native_kv_hint(self):
        backend = create_backend("sglang_native", self.url, timeout_s=5, retries=0)
        result = backend.generate(GenerationRequest("prompt", "model", stream=False, kv_hint={"priority": 9}))
        self.assertEqual(result.text, "native answer")
        self.assertEqual(result.ttft_s, 0.02)
        sampling = Handler.requests[0][1]["sampling_params"]
        self.assertEqual(sampling["custom_params"]["coflow_kv"]["priority"], 9)

    def test_health(self):
        backend = create_backend("vllm", self.url, timeout_s=5, retries=0)
        self.assertTrue(backend.health()["ok"])

    def test_quick_joint_end_to_end(self):
        workflows = [Workflow(
            f"w{i}", "MATH", 0.0,
            (Option("C1", 10, 2, 0.1, 1.0, "first"), Option("C2", 12, 2, 0.7, 1.0, "second")),
        ) for i in range(4)]
        config = {
            "kind": "sglang_openai", "model": "mock", "api_key": "EMPTY",
            "endpoints": [self.url, self.url], "timeout_s": 5, "retries": 0,
            "stream": True, "max_tokens": 4, "temperature": 0.0, "top_p": 1.0,
            "concurrency": 2,
        }
        with tempfile.TemporaryDirectory() as tmp:
            report = run_quick_joint(workflows, config, Path(tmp), rounds=2, limit=4, warmup=0)
            self.assertEqual(report["pairs"], 8)
            self.assertTrue((Path(tmp) / "report.md").is_file())
            manifest = json.loads((Path(tmp) / "manifest.json").read_text(encoding="utf-8"))
            self.assertNotIn("api_key", manifest["backend"])


if __name__ == "__main__":
    unittest.main()

