"""HTTP Web Chat UI routes and /stats telemetry metadata."""

import http.client
import json
import threading
import time
from types import SimpleNamespace

from locals import formats
from locals import server as srv


def _get(port: int, path: str):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", path, headers={"Host": f"127.0.0.1:{port}"})
    r = c.getresponse()
    return r.status, r.getheader("Content-Type", ""), r.read().decode()


def test_web_ui_and_status_routes():
    class Stub:
        requests = errors = 0

        def log(self, s):
            pass

    httpd = srv._HTTPServer(("127.0.0.1", 0), srv.make_handler(Stub()))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_address[1]
    try:
        for path in ("/", "/ui", "/chat"):
            status, ctype, body = _get(port, path)
            assert status == 200
            assert "text/html" in ctype
            assert "/v1/chat/completions" in body
            assert "Locals" in body
        status, ctype, body = _get(port, "/status")
        assert status == 200
        assert "text/html" in ctype
        assert "locals serve" in body
    finally:
        httpd.shutdown()

    ollama_httpd = srv._HTTPServer(("127.0.0.1", 0), srv.make_handler(Stub(), ollama_root=True))
    threading.Thread(target=ollama_httpd.serve_forever, daemon=True).start()
    try:
        status, _, body = _get(ollama_httpd.server_address[1], "/")
        assert status == 200 and body == "Ollama is running"
    finally:
        ollama_httpd.shutdown()


def test_server_stats_exposes_thinking_metadata():
    class FakeTokenizer:
        chat_template = (
            "{% if reasoning_effort not in ['low', 'high', 'xhigh', 'off'] %}"
            "{{ raise_exception('bad') }}{% endif %}"
            "{% if enable_thinking %}<think>{% endif %}<tool_call>"
        )

    fake_fmt = formats.detect_from_template(FakeTokenizer.chat_template)
    s = object.__new__(srv.Server)
    s.model_id = "/tmp/Qwen4-35B-A3B-Uncensored-oQ4e-mtp"
    s.short = "qwen4-35b-a3b-uncensored-oq4e-mtp"
    s.engines = ("locals",)
    s.t_start = time.time()
    s.requests = s.errors = 0
    s.thinking = True
    s._active = {}
    s.per_engine = {"locals": {"requests": 0, "prompt_tokens": 0, "cached_tokens": 0,
                               "completion_tokens": 0, "forced_tokens": 0, "passes": 0,
                               "decode_s": 0.0, "tool_calls": 0}}
    s._fmt = {"locals": (fake_fmt, "open")}
    s._svc = {"locals": SimpleNamespace(tokenizer=FakeTokenizer(), stats=lambda: {"engine": "locals"})}

    out = json.loads(json.dumps(s.stats()))
    assert out["short"] == "qwen4-35b-a3b-uncensored-oq4e-mtp"
    assert out["thinking_default"] is True
    assert out["thinking_style"] == "open"
    assert out["reasoning_efforts"] == ["low", "high", "xhigh", "off"]
    assert out["tool_call_format"] == fake_fmt.name
