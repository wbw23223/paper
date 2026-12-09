import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from paper_repro.backends import GenerationRequest, create_backend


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


if __name__ == "__main__":
    unittest.main()

