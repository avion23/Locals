"""Fast unit tests for Server & UX fixes:
1. reasoning_effort top-level handling and "off" mapping;
2. Repeat-tool guard N >= 3 consecutive identical (call, output) turns & text_open exclusion;
3. Thinking loop / budget guards (_thinking_looping, oai.in_thinking) and finish_reason="length";
4. Prompt-cache fixes (effort-style stand-in checkpoints and plain-text Server._raw replay);
5. Inkling _ink_value "object" grammar and additionalProperties handling;
6. Telemetry decode_s/decode_tokens, OS/Metal/cache/queue stats, /status & web_ui.py.
"""

import json
import re
import sys
import threading
import types
from types import SimpleNamespace

import pytest

from locals import formats, oai
from locals import server as srv_mod
from locals.server import Server


def _make_stub_server(tok, thinking=False, repeat_guard=3, thinking_budget=None):
    s = Server.__new__(Server)
    s.engines = ("locals",)
    s._svc = {"locals": SimpleNamespace(tokenizer=tok, context_fit=lambda: 65536, stats=lambda: {"engine": "locals"})}
    s._fmt = {}
    s._sealed = {}
    s._seps = {}
    s._ckpt = {}
    s._thinks = {}
    s._text_only = {}
    s._recent_systems = []
    s._streams = {"locals": []}
    s._raw = {}
    s._active = {}
    s._lock = threading.Lock()
    s.per_engine = {"locals": {"requests": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0,
                               "forced_tokens": 0, "passes": 0, "decode_s": 0.0, "decode_tokens": 0, "tool_calls": 0}}
    s.thinking = thinking
    s.max_tokens = 4096
    s.max_context = 65536
    s._auto_context = False
    s.qwenputer = False
    s.walk = False
    s.typed_tools = False
    s.max_calls = 6
    s.repeat_guard = repeat_guard
    s.thinking_budget = thinking_budget
    s.temp = 0.2
    s.top_p = 0.0
    s.top_k = 0
    s.slots = 16
    s.short = "m"
    s.model_id = "org/m"
    s.t_start = 0.0
    s.requests = 0
    s.errors = 0
    s.log = lambda *_: None
    return s


# ---------------------------------------------------------------------------
# 1. reasoning_effort & "off"
# ---------------------------------------------------------------------------


def test_reasoning_effort_enables_thinking_and_supports_off(monkeypatch):
    monkeypatch.setattr(srv_mod, "native_context", lambda m: None)

    class _InkTok:
        chat_template = (
            "{{ bos_token }}{%- if reasoning_effort == 'none' %}none{% else %}{{ reasoning_effort }}{% endif %}"
            "<|message_model|><|content_thinking|><|end_message|><|content_text|>"
            "<|content_invoke_tool_json|><|call_id|>"
        )

        def __init__(self):
            self.seen = []

        def apply_chat_template(self, msgs, tools=None, add_generation_prompt=True, tokenize=False, **kw):
            self.seen.append(dict(kw))
            return "<prompt><|message_model|>"

        class _tokenizer:
            chat_template = (
                "{{ bos_token }}{%- if reasoning_effort == 'none' %}none{% else %}{{ reasoning_effort }}{% endif %}"
                "<|message_model|><|content_thinking|><|end_message|><|content_text|>"
                "<|content_invoke_tool_json|><|call_id|>"
            )

            @staticmethod
            def encode(s, add_special_tokens=False):
                return [ord(c) for c in s]

    class _OpenTok(_InkTok):
        chat_template = "{% if enable_thinking %}<think>{% endif %}reasoning_effort not in ('xhigh', 'medium', 'low')"

        class _tokenizer(_InkTok._tokenizer):
            chat_template = "{% if enable_thinking %}<think>{% endif %}reasoning_effort not in ('xhigh', 'medium', 'low')"

        def apply_chat_template(self, msgs, tools=None, add_generation_prompt=True, tokenize=False, **kw):
            self.seen.append(dict(kw))
            return "<prompt><think>" if kw.get("enable_thinking") else "<prompt><think></think>"

    class _Qwen4Tok(_InkTok):
        chat_template = "{% if enable_thinking %}<think>{% endif %}reasoning_effort not in ('xhigh', 'high', 'low', 'off')"

        class _tokenizer(_InkTok._tokenizer):
            chat_template = "{% if enable_thinking %}<think>{% endif %}reasoning_effort not in ('xhigh', 'high', 'low', 'off')"

        def apply_chat_template(self, msgs, tools=None, add_generation_prompt=True, tokenize=False, **kw):
            self.seen.append(dict(kw))
            return "<prompt><think>" if kw.get("enable_thinking") else "<prompt><think></think>"

    # Inkling (style="effort"): top-level reasoning_effort="high" must NOT downgrade to "none"
    tok = _InkTok()
    s = _make_stub_server(tok, thinking=False)
    p = s.prepare({"model": "locals/m", "reasoning_effort": "high", "messages": [{"role": "user", "content": "hi"}]})
    assert p["thinking"] is True and tok.seen[-1].get("reasoning_effort") == "high"

    # Responses API shape and chat_template_kwargs.reasoning_effort also enable thinking
    p2 = s.prepare({"model": "locals/m", "reasoning": {"effort": "medium"}, "messages": [{"role": "user", "content": "hi"}]})
    assert p2["thinking"] is True and tok.seen[-1].get("reasoning_effort") == "medium"
    p2b = s.prepare({"model": "locals/m", "chat_template_kwargs": {"reasoning_effort": "low"},
                     "messages": [{"role": "user", "content": "hi"}]})
    assert p2b["thinking"] is True and tok.seen[-1].get("reasoning_effort") == "low"

    # "off" / "none" disables thinking even on -thinking model
    p3 = s.prepare({"model": "locals/m-thinking", "reasoning_effort": "off", "messages": [{"role": "user", "content": "hi"}]})
    assert p3["thinking"] is False and tok.seen[-1].get("reasoning_effort") == "none"

    # response_format keeps thinking off even if chat_template_kwargs carried reasoning_effort
    p4 = s.prepare({"model": "locals/m", "chat_template_kwargs": {"reasoning_effort": "high"},
                    "response_format": {"type": "json_object"}, "messages": [{"role": "user", "content": "hi"}]})
    assert p4["thinking"] is False and tok.seen[-1].get("reasoning_effort") == "none"

    # Qwen3.8 (style="open"): top-level reasoning_effort enables thinking unless enable_thinking=False
    tok2 = _OpenTok()
    s2 = _make_stub_server(tok2, thinking=False)
    p5 = s2.prepare({"model": "locals/m", "reasoning_effort": "high", "messages": [{"role": "user", "content": "hi"}]})
    assert p5["thinking"] is True and tok2.seen[-1]["enable_thinking"] is True
    assert tok2.seen[-1]["reasoning_effort"] == "xhigh"
    p6 = s2.prepare({"model": "locals/m", "reasoning_effort": "high",
                     "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "user", "content": "hi"}]})
    assert p6["thinking"] is False and tok2.seen[-1]["enable_thinking"] is False

    # Qwen4 (allowed has "off"): reasoning_effort="off" disables thinking and passes "off"
    tok3 = _Qwen4Tok()
    s3 = _make_stub_server(tok3, thinking=True)
    p7 = s3.prepare({"model": "locals/m", "reasoning_effort": "off", "messages": [{"role": "user", "content": "hi"}]})
    assert p7["thinking"] is False and tok3.seen[-1]["enable_thinking"] is False
    assert tok3.seen[-1]["reasoning_effort"] == "off"

    # formats.effort_for maps none <-> off cleanly
    assert formats.effort_for("none", ["xhigh", "high", "low", "off"]) == "off"
    assert formats.effort_for("off", ["xhigh", "medium", "low", "none"]) == "none"
    assert formats.effort_for("minimal", ["low", "high", "off"]) == "low"
    assert formats.effort_for("off", ["low", "medium", "high"]) == "low"


# ---------------------------------------------------------------------------
# 2. Repeat-tool guard N >= 3 & text_open exclusion
# ---------------------------------------------------------------------------


def _scripted_server(monkeypatch, fmt, replies, thinking=False, repeat_guard=3):
    monkeypatch.setattr(srv_mod, "native_context", lambda m: None)

    class Tok:
        class _tokenizer:
            @staticmethod
            def encode(s, add_special_tokens=False):
                return [ord(c) for c in s]

        @staticmethod
        def decode(ids):
            return "".join(chr(i) for i in ids)

    class Job:
        def __init__(self, text, on_token):
            self.text, self.tokens = text, [ord(c) for c in text]
            self.done, self.finish, self.cached, self.t_submit, self.t_done = True, "stop", 0, 1.0, 2.0
            self.t_first = 1.1
            on_token(self.tokens)

        def cancel(self):
            pass

    class Svc:
        tokenizer = Tok()

        def __init__(self):
            self.replies, self.regexes = list(replies), []

        def submit(self, prompt, regex=None, on_token=None, **kw):
            self.regexes.append(regex)
            return Job(self.replies.pop(0), on_token)

    srv = _make_stub_server(Tok(), thinking=thinking, repeat_guard=repeat_guard)
    svc = Svc()
    srv._svc["locals"] = svc
    tools = [{"type": "function", "function": {"name": n, "parameters": {"type": "object", "properties": {k: {"type": "string"}},
                                                                             "required": [k]}}} for n, k in (("bash", "command"), ("read", "filePath"))]
    tools = oai.tool_specs(tools)
    p = {"engine": "locals", "thinking": thinking, "svc": svc, "prompt": [1, 2, 3], "checkpoints": [], "text": "<prompt>", "tools": tools,
         "schema": None, "regex": oai.reply_regex(tools, "auto", thinking, fmt=fmt, preamble=False), "max_tokens": 4096,
         "model": "locals/x", "fmt": fmt, "tool_choice": "auto", "stop": [], "temp": None, "plain_turn": b"turn0"}
    return srv, svc, p


def _tool_turn(i, name="bash", args='{"command": "ls"}', output="a.py"):
    return [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": args}}]},
        {"role": "tool", "tool_call_id": f"c{i}", "content": output},
    ]


def _events(srv, req, p):
    out = []
    srv._run(req, out.append, p)
    return [json.loads(line[6:])["choices"][0]["delta"]
            for line in b"".join(out).decode().splitlines() if line.startswith("data: {")]


def test_repeat_tool_guard_threshold_and_text_open(monkeypatch):
    fmt = formats.FORMATS["qwen_xml"]
    qcall = "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"
    qread = "<tool_call>\n<function=read>\n<parameter=filePath>\na.py\n</parameter>\n</function>\n</tool_call>"

    # 1 and 2 consecutive identical turns do NOT trigger steering
    for prior in (1, 2):
        srv, svc, p = _scripted_server(monkeypatch, fmt, [qcall])
        msgs = [{"role": "user", "content": "list"}]
        for i in range(prior):
            msgs += _tool_turn(i)
        deltas = _events(srv, {"model": "locals/x", "messages": msgs}, p)
        content = "".join(d.get("content") or "" for d in deltas)
        assert len(svc.regexes) == 1 and "already made" not in content and "I am stuck" not in content

    # 3 consecutive identical calls with differing outputs do NOT trigger steering
    srv, svc, p = _scripted_server(monkeypatch, fmt, [qcall])
    msgs = [{"role": "user", "content": "list"}] + _tool_turn(1, output="1") + _tool_turn(2, output="2") + _tool_turn(3, output="3")
    _events(srv, {"model": "locals/x", "messages": msgs}, p)
    assert len(svc.regexes) == 1

    # 3 consecutive identical turns broken by a user message do NOT trigger steering
    srv, svc, p = _scripted_server(monkeypatch, fmt, [qcall])
    msgs = [{"role": "user", "content": "list"}] + _tool_turn(1) + [{"role": "user", "content": "again"}] + _tool_turn(2) + _tool_turn(3)
    _events(srv, {"model": "locals/x", "messages": msgs}, p)
    assert len(svc.regexes) == 1

    # 3 consecutive identical (call, output) turns trigger steering on the 4th attempt
    srv, svc, p = _scripted_server(monkeypatch, fmt, [qcall, qread])
    msgs = [{"role": "user", "content": "list"}] + _tool_turn(1) + _tool_turn(2) + _tool_turn(3)
    deltas = _events(srv, {"model": "locals/x", "messages": msgs}, p)
    assert len(svc.regexes) == 2
    assert "already made" in "".join(d.get("content") or "" for d in deltas)

    # LOCALS_REPEAT_GUARD=0 disables cross-turn repeat steering
    monkeypatch.setenv("LOCALS_REPEAT_GUARD", "0")
    s_env = Server.__new__(Server)
    rg = srv_mod.os.environ.get("LOCALS_REPEAT_GUARD", "3")
    s_env.repeat_guard = max(0, int(rg))
    assert s_env.repeat_guard == 0
    srv0, svc0, p0 = _scripted_server(monkeypatch, fmt, [qcall], repeat_guard=0)
    deltas0 = _events(srv0, {"model": "locals/x", "messages": msgs}, p0)
    assert len(svc0.regexes) == 1 and "already made" not in "".join(d.get("content") or "" for d in deltas0)

    # Inkling (has text_open) is excluded from injected steering prose
    ink = formats.FORMATS["inkling"]
    icall = '<|message_model|>bash<|content_invoke_tool_json|>{"name":"bash","args":{"command":"ls"}}<|end_message|>'
    srv_i, svc_i, p_i = _scripted_server(monkeypatch, ink, [icall])
    out_i = srv_i.complete({"model": "locals/x", "messages": msgs}, p_i)
    assert len(svc_i.regexes) == 1
    assert "already made" not in out_i["choices"][0]["message"]["content"]
    assert "I am stuck" in out_i["choices"][0]["message"]["content"]

    # _steer_text and _repeats tolerate malformed JSON arguments
    bad_call = [{"function": {"name": "bash", "arguments": "not-json"}}]
    prev = {("bash", json.dumps({"value": "not-json"}, sort_keys=True)): "ok"}
    assert srv_i._repeats(bad_call, prev) is True
    assert "bash" in srv_i._steer_text(bad_call, prev)


# ---------------------------------------------------------------------------
# 3. _thinking_looping, oai.in_thinking, thinking_budget, finish_reason="length"
# ---------------------------------------------------------------------------


def test_thinking_loop_and_budget_guards(monkeypatch):
    fmt = formats.FORMATS["inkling"]
    srv = _make_stub_server(SimpleNamespace(), thinking=True)

    # Legitimate varied thinking passes
    real_prose = "\n".join(
        f"Check step {i}: inspect symbol func_{i} in module mod_{i % 7}.py for edge case {i * 3}."
        for i in range(60)
    )
    msg_ok = f"<|message_model|><|content_thinking|>{real_prose}"
    r_ok, s_ok = oai.split_reasoning(msg_ok, fmt, False)
    assert oai.in_thinking(msg_ok, fmt, False) is True
    assert srv._guard(list(range(1000, 1000 + len(real_prose) // 3)), s_ok, fmt, tools=True,
                      reasoning=r_ok, in_thinking=True) is None

    # Single-paragraph rambling loop without newlines -> caught
    para_loop = (
        "Wait, let me double check if the file path starts with /workspace or /app first. "
        "Actually, maybe I should read main.py again before deciding whether to run pytest. "
        "Hold on, let me verify if main.py exists or not before calling bash. "
    ) * 14
    msg_p = f"<|message_model|><|content_thinking|>{para_loop}"
    r_p, s_p = oai.split_reasoning(msg_p, fmt, False)
    assert srv._guard(list(range(100, 600)), s_p, fmt, tools=True, reasoning=r_p,
                      in_thinking=oai.in_thinking(msg_p, fmt, False)) == "loop_in_thinking"

    # Step-counter jitter spiral -> caught
    jitter = "\n".join(
        f"Wait ({i}): I need to verify whether prepare handles reasoning_effort when thinking is off, let me re-check server.py again."
        for i in range(45)
    )
    msg_j = f"<|message_model|><|content_thinking|>{jitter}"
    r_j, s_j = oai.split_reasoning(msg_j, fmt, False)
    assert srv._guard(list(range(100, 900)), s_j, fmt, tools=False, reasoning=r_j,
                      in_thinking=oai.in_thinking(msg_j, fmt, False)) == "loop_in_thinking"

    # Long (>256 tok) exact cycle inside thinking -> caught
    cyc = list(range(2000, 2320)) * 3
    assert srv._guard(cyc, "", fmt, tools=True, reasoning="ok", in_thinking=True) == "loop_in_thinking"

    # Closed thinking -> in_thinking is False, thinking_budget does NOT fire
    closed = "<|message_model|><|content_thinking|>Done checking.<|end_message|><|message_model|><|content_text|>Hello"
    r_c, s_c = oai.split_reasoning(closed, fmt, False)
    assert oai.in_thinking(closed, fmt, False) is False
    assert srv._guard(list(range(1200)), s_c, fmt, tools=False, reasoning=r_c,
                      in_thinking=False, thinking_budget=500) is None

    # Qwen <think> open / close detection
    qfmt = formats.FORMATS["qwen_xml"]
    assert oai.in_thinking("thinking still", qfmt, True) is True
    assert oai.in_thinking("thinking done</think>\n\nanswer", qfmt, True) is False

    # Active thinking past thinking_budget -> "thinking_budget"
    assert srv._guard(list(range(500)), "", fmt, tools=True, reasoning="still thinking...",
                      in_thinking=True, thinking_budget=500) == "thinking_budget"

    # End-to-end finish_reason="length" when generation stops mid-thinking with tools offered
    srv2, svc2, p2 = _scripted_server(monkeypatch, fmt, [msg_p], thinking=True)
    out = srv2.complete({"model": "locals/x", "messages": [{"role": "user", "content": "hi"}]}, p2)
    assert out["choices"][0]["finish_reason"] == "length"
    assert out["choices"][0]["message"].get("tool_calls") is None

    # Also finish_reason="length" when EOS occurs inside an unclosed think block
    srv3, svc3, p3 = _scripted_server(monkeypatch, qfmt, ["still inside thought without closing"], thinking=True)
    out3 = srv3.complete({"model": "locals/x", "messages": [{"role": "user", "content": "hi"}]}, p3)
    assert out3["choices"][0]["finish_reason"] == "length"


# ---------------------------------------------------------------------------
# 4. Prompt-cache fixes: _checkpoints (style=="effort") & _raw plain-text
# ---------------------------------------------------------------------------


def test_checkpoints_enable_standin_reasoning_for_effort_style():
    class _EffortTok:
        # Effort-style template that strips reasoning_content on earlier turns and opens <think>\n on generation prompt
        chat_template = "<|content_thinking|>reasoning_effort"

        def apply_chat_template(self, msgs, tools=None, add_generation_prompt=False, tokenize=False, **kw):
            parts = []
            for idx, m in enumerate(msgs):
                role, content = m["role"], m.get("content", "")
                if role == "assistant":
                    rc = m.get("reasoning_content")
                    is_last = idx == len(msgs) - 1
                    if is_last or not rc:
                        parts.append(f"<|msg|>{role}\n<think>\n\n</think>\n{content}<|end|>")
                    else:
                        # Drops earlier reasoning when reasoning_content is present
                        parts.append(f"<|msg|>{role}\n{content}<|end|>")
                else:
                    parts.append(f"<|msg|>{role}\n{content}<|end|>")
            if add_generation_prompt:
                parts.append("<|msg|>assistant\n<think>\n")
            return "".join(parts)

        class _tokenizer:
            @staticmethod
            def encode(s, add_special_tokens=False):
                return [ord(c) for c in s]

    tok = _EffortTok()
    s = _make_stub_server(tok, thinking=True)
    s._ckpt_least = {"locals": 16}
    msgs = [{"role": "user", "content": "X" * 2500}]
    text = tok.apply_chat_template(msgs, add_generation_prompt=True)
    prompt = tok._tokenizer.encode(text)

    cps_on = s._checkpoints(tok, msgs, None, {"reasoning_effort": "high"}, text, prompt, style="effort")
    assert any(kind == "reply" for _, kind in cps_on), cps_on

    # With reasoning_effort="none", stand-in reasoning is NOT added
    cps_off = s._checkpoints(tok, msgs, None, {"reasoning_effort": "none"}, text, prompt, style="effort")
    assert not any(kind == "reply" for _, kind in cps_off), cps_off


def test_raw_preserves_plain_text_turn_reasoning(monkeypatch):
    monkeypatch.setattr(srv_mod, "native_context", lambda m: None)

    class _QwenTok:
        chat_template = "{% if enable_thinking %}<think>{% endif %}<tool_call><function=f><parameter=x>1</parameter></function></tool_call>"

        def __init__(self):
            self.last_msgs = None

        def apply_chat_template(self, msgs, tools=None, add_generation_prompt=True, tokenize=False, **kw):
            self.last_msgs = msgs
            return "|".join(f"{m['role']}:{m.get('reasoning_content', '')}:{m.get('content', '')}" for m in msgs)

        def decode(self, ids):
            return "".join(chr(i) for i in ids)

        class _tokenizer:
            chat_template = "{% if enable_thinking %}<think>{% endif %}<tool_call><function=f><parameter=x>1</parameter></function></tool_call>"

            @staticmethod
            def encode(s, add_special_tokens=False):
                return [ord(c) for c in s]

    tok = _QwenTok()
    raw_reply = "Let me calculate 2+2.\n</think>\n\nThe answer is 4."

    class Job:
        def __init__(self, txt, on_token):
            self.text, self.tokens = txt, [ord(c) for c in txt]
            self.done, self.finish, self.cached, self.t_submit, self.t_done, self.t_first = True, "stop", 0, 1.0, 2.0, 1.1
            on_token(self.tokens)

        def cancel(self):
            pass

    srv = _make_stub_server(tok, thinking=True)
    srv._svc["locals"] = SimpleNamespace(
        tokenizer=tok, context_fit=lambda: 65536, stats=lambda: {"engine": "locals"},
        submit=lambda prompt, on_token=None, **kw: Job(raw_reply, on_token),
    )

    # Turn 1: plain text reply with reasoning (no tool_calls)
    r1 = srv.complete({"model": "locals/m-thinking", "messages": [{"role": "user", "content": "What is 2+2?"}]})
    msg1 = r1["choices"][0]["message"]
    assert msg1["content"] == "The answer is 4." and msg1["reasoning_content"] == "Let me calculate 2+2."
    assert any(k.startswith("turn:") for k in srv._raw)

    # Turn 2: client sends back assistant turn WITHOUT reasoning_content -> restored from _raw!
    srv.prepare({"model": "locals/m-thinking", "messages": [
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "The answer is 4."},
        {"role": "user", "content": "Thanks."},
    ]})
    restored = tok.last_msgs[1]
    assert restored["role"] == "assistant"
    assert restored["reasoning_content"] == "Let me calculate 2+2."
    assert restored["content"] == "The answer is 4."

    # Also test plain-text Inkling restore (restores=True, replay_raw=False)
    ink = formats.FORMATS["inkling"]
    ink_raw = "<|message_model|><|content_thinking|>Need math.<|end_message|><|message_model|><|content_text|>Four. <|end_message|>"
    restored_ink = ink.restore({"role": "assistant", "content": "Four."}, ink_raw)
    assert restored_ink["reasoning_content"] == "Need math."
    assert restored_ink["content"] == "Four. "

    # Plain-text turn with thinking=False whose content mentions "</think>" is NOT mis-split into reasoning
    srv_off = _make_stub_server(tok, thinking=False)
    plain_with_tag = "Use </think> to close the block."
    srv_off._svc["locals"] = SimpleNamespace(
        tokenizer=tok, context_fit=lambda: 65536, stats=lambda: {"engine": "locals"},
        submit=lambda prompt, on_token=None, **kw: Job(plain_with_tag, on_token),
    )
    srv_off.complete({"model": "locals/m", "messages": [{"role": "user", "content": "Explain"}]})
    srv_off.prepare({"model": "locals/m", "messages": [
        {"role": "user", "content": "Explain"},
        {"role": "assistant", "content": plain_with_tag},
        {"role": "user", "content": "Next"},
    ]})
    assert "reasoning_content" not in tok.last_msgs[1]
    assert tok.last_msgs[1]["content"] == plain_with_tag


# ---------------------------------------------------------------------------
# 5. Inkling _ink_value "object" grammar & additionalProperties
# ---------------------------------------------------------------------------


def test_ink_value_object_grammar_and_additional_properties():
    # Plain object schema must reject scalars and arrays
    rx_obj = re.compile(formats._ink_value({"type": "object"}))
    assert rx_obj.fullmatch("{}")
    assert rx_obj.fullmatch('{"a":1,"b":[true,null]}')
    for bad in ("7", '"str"', "true", "null", "[1,2]"):
        assert not rx_obj.fullmatch(bad), bad

    # Nullable object
    rx_opt = re.compile(formats._ink_value({"type": ["object", "null"]}))
    assert rx_opt.fullmatch("{}") and rx_opt.fullmatch("null") and not rx_opt.fullmatch("7")

    # additionalProperties: False with no properties -> empty object only
    rx_empty = re.compile(formats._ink_value({"type": "object", "additionalProperties": False}))
    assert rx_empty.fullmatch("{}") and not rx_empty.fullmatch('{"a":1}') and not rx_empty.fullmatch("7")

    # additionalProperties: {"type": "integer"}
    rx_map = re.compile(formats._ink_value({"type": "object", "additionalProperties": {"type": "integer"}}))
    assert rx_map.fullmatch("{}") and rx_map.fullmatch('{"x":1,"y":-4}')
    assert not rx_map.fullmatch('{"x":"str"}') and not rx_map.fullmatch("7")

    # properties + required (closed by default)
    rx_props = re.compile(formats._ink_value({
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "string"}},
        "required": ["a"],
    }))
    assert rx_props.fullmatch('{"a":1}') and rx_props.fullmatch('{"a":1,"b":"hi"}')
    assert not rx_props.fullmatch("{}") and not rx_props.fullmatch('{"a":"bad"}')
    assert not rx_props.fullmatch('{"a":1,"z":2}') and not rx_props.fullmatch("7")

    # properties + required + typed additionalProperties
    rx_open = re.compile(formats._ink_value({
        "type": "object",
        "properties": {"a": {"type": "integer"}},
        "required": ["a"],
        "additionalProperties": {"type": "string"},
    }))
    assert rx_open.fullmatch('{"a":1}')
    assert rx_open.fullmatch('{"a":1,"extra":"ok"}')
    assert rx_open.fullmatch('{"_pre":"ok","a":1,"z":"end"}')
    assert not rx_open.fullmatch("{}")
    assert not rx_open.fullmatch('{"a":1,"extra":99}')
    assert not rx_open.fullmatch("7")

    # Inkling.typed_call honours additionalProperties at top level too
    fmt = formats.FORMATS["inkling"]
    tools = [{"type": "function", "function": {"name": "cfg", "parameters": {
        "type": "object",
        "properties": {"env": {"type": "string"}},
        "required": ["env"],
        "additionalProperties": {"type": "integer"},
    }}}]
    call_rx = re.compile(fmt.typed_call(tools))
    assert call_rx.fullmatch('<|message_model|>cfg<|content_invoke_tool_json|>{"name":"cfg","args":{"env":"prod","port":8080}}<|end_message|>')
    assert not call_rx.fullmatch('<|message_model|>cfg<|content_invoke_tool_json|>{"name":"cfg","args":{"env":"prod","port":"bad"}}<|end_message|>')


# ---------------------------------------------------------------------------
# 6. Telemetry, os_mem, /status & web_ui.py
# ---------------------------------------------------------------------------


def test_account_decode_s_and_numerator_match():
    s = _make_stub_server(SimpleNamespace())
    p = {"engine": "locals", "prompt": [1] * 100, "regex": None, "schema": None}

    # Normal decode: 11 tokens over 0.5s decode (after 0.2s TTFT) -> (11-1)/0.5 = 20.0 tok/s
    job = SimpleNamespace(cached=50, t_submit=10.0, t_first=10.2, t_done=10.7, finish="stop", _req=None)
    usage = s._account(p, job, out_tokens=11, calls=0, t0=0.0)
    d = s.per_engine["locals"]
    assert d["completion_tokens"] == 11
    assert d["decode_tokens"] == 10
    assert abs(d["decode_s"] - 0.5) < 1e-6
    assert abs(usage["locals"]["ttft_s"] - 0.2) < 1e-6
    assert abs(usage["locals"]["decode_tok_s"] - 20.0) < 1e-6
    st = s.stats()
    assert abs(st["engines"]["locals"]["decode_tok_s"] - 20.0) < 0.1

    # 1-token reply must NOT pollute decode_s with wall/prefill time
    job1 = SimpleNamespace(cached=0, t_submit=20.0, t_first=21.5, t_done=21.5, finish="stop", _req=None)
    s._account(p, job1, out_tokens=1, calls=0, t0=0.0)
    assert abs(s.per_engine["locals"]["decode_s"] - 0.5) < 1e-6
    assert s.per_engine["locals"]["decode_tokens"] == 10

    # Same-step commit (t_done - t_first < 1e-4) must NOT explode tok/s to millions
    job_fast = SimpleNamespace(cached=0, t_submit=30.0, t_first=30.5, t_done=30.500001, finish="stop", _req=None)
    u_fast = s._account(p, job_fast, out_tokens=5, calls=0, t0=0.0)
    assert u_fast["locals"]["decode_tok_s"] < 100.0


def test_stats_os_mem_queue_cache_and_ui_html(monkeypatch):
    import queue

    from locals import web_ui

    s = _make_stub_server(SimpleNamespace())
    q = queue.Queue()
    q.put("job1")
    q.put("job2")
    lru = SimpleNamespace(max_bytes=4_000_000_000, evictions=3)
    s._svc["locals"] = SimpleNamespace(
        tokenizer=None, _q=q, _inflight={"a": 1, "b": 2}, _lru=lru,
        _eng=SimpleNamespace(memory_limit=12_000_000_000), weights_bytes=2_500_000_000,
        stats=lambda: {"engine": "locals", "active": 1, "prompt_tokens": 999, "cached_tokens": 0,
                       "prompt_cache_mb": 512.0, "prompt_cache_entries": 4, "cache_trims": 1, "deferred": 2},
    )
    # Requests accounted on server should keep matched per_engine prompt/cached tokens
    s.per_engine["locals"].update({"requests": 2, "prompt_tokens": 200, "cached_tokens": 150,
                                  "completion_tokens": 40, "decode_tokens": 38, "decode_s": 1.0})

    # Pre-merge (no locals.os_mem module): fallback populates os_free_mb / os_total_mb
    monkeypatch.delitem(sys.modules, "locals.os_mem", raising=False)
    st = s.stats()
    assert st["engines"]["locals"]["prompt_tokens"] == 200
    assert st["engines"]["locals"]["cached_tokens"] == 150
    assert st["engines"]["locals"]["queued"] == 2
    assert st["engines"]["locals"]["waiting_admission"] == 1
    assert st["queue_depth"] == 3
    assert st["engines"]["locals"]["prompt_cache_max_mb"] == 4000.0
    assert st["engines"]["locals"]["cache_evictions"] == 3
    assert st["engines"]["locals"]["weights_mb"] == 2500.0
    assert st["engines"]["locals"]["memory_limit_mb"] == 12000.0
    assert "os_free_mb" in st["memory"] and "os_total_mb" in st["memory"]

    # Post-merge (with locals.os_mem module present): defensive integration uses it
    fake_os_mem = types.ModuleType("locals.os_mem")
    fake_os_mem.snapshot = lambda: {"os_free_mb": 1234.5, "os_available_mb": 2345.6, "os_total_mb": 16384.0}
    monkeypatch.setitem(sys.modules, "locals.os_mem", fake_os_mem)
    st2 = s.stats()
    assert st2["memory"]["os_free_mb"] == 1234.5
    assert st2["memory"]["os_available_mb"] == 2345.6

    # Check STATUS_HTML and WEB_UI_HTML fix markers
    assert "E(s.model)" in srv_mod.STATUS_HTML
    assert "gpu_wired_limit_mb" in srv_mod.STATUS_HTML
    assert "os_free_mb" in srv_mod.STATUS_HTML
    assert "queue_depth" in srv_mod.STATUS_HTML
    assert "decode_tok_s" in srv_mod.STATUS_HTML

    assert "d.tool_calls" in web_ui.WEB_UI_HTML
    assert "tool-blk" in web_ui.WEB_UI_HTML
    assert "firstToken - t0" in web_ui.WEB_UI_HTML
    assert "decode_tok_s" in web_ui.WEB_UI_HTML
    assert "locals/qwen4" not in web_ui.WEB_UI_HTML
    assert "effortsKey" in web_ui.WEB_UI_HTML


def test_passthrough_thinking_effort_and_apis(monkeypatch):
    from pathlib import Path
    from locals import apis

    monkeypatch.setattr(srv_mod, "native_context", lambda m: None)

    # 1. Qwen4 synthetic template string in locals/models/__init__.py detects qwen_xml + efforts
    init_src = Path("locals/models/__init__.py").read_text()
    m = re.search(r'hf\.chat_template\s*=\s*"([^"]+)"', init_src)
    assert m is not None
    qwen4_tpl = m.group(1)
    assert formats.detect_from_template(qwen4_tpl).name == "qwen_xml"
    assert formats.reasoning_efforts(qwen4_tpl) == ["xhigh", "high", "low", "off"]

    # 2. Inkling effort_map parsing, effort_from_float, and unknown-string effort_for fallback
    ink_tpl = '{%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99} -%}<|content_thinking|>reasoning_effort'
    assert formats.reasoning_efforts(ink_tpl) == ["none", "minimal", "low", "medium", "high", "xhigh", "max"]
    q4_effs = ["xhigh", "high", "low", "off"]
    assert formats.effort_from_float(0.0, q4_effs) == "off"
    assert formats.effort_from_float(0.15, q4_effs) == "low"
    assert formats.effort_from_float(0.35, q4_effs) == "low"
    assert formats.effort_from_float(0.75, q4_effs) == "high"
    assert formats.effort_from_float(0.94, q4_effs) == "high"
    assert formats.effort_from_float(1.0, q4_effs) == "xhigh"
    for bad_f in (True, -0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            formats.effort_from_float(bad_f, q4_effs)
    assert formats.effort_for("auto", ["none", "minimal", "low", "medium", "high"]) == "medium"
    assert formats.effort_for("auto", q4_effs) == "high"
    assert formats.effort_for("auto", ["alpha", "beta"]) == "alpha"

    # 3. oai.thinking_of does not false-trigger on thinkingmachines/Inkling-2-Mini
    assert oai.thinking_of("thinkingmachines/Inkling-2-Mini") is False
    assert oai.thinking_of("thinkingmachines/Inkling-2-Mini", default=True) is True
    assert oai.thinking_of("Qwen/Qwen3-30B-A3B-Thinking-2507") is True
    assert oai.thinking_of("locals/qwen3.5-2b-thinking:latest") is True
    assert oai.thinking_of("locals/m-think") is True

    # 4. _TEMPLATE_DENY & prepare() switches / float effort / falsy-0 max_completion_tokens
    assert "reasoning_effort" in srv_mod._TEMPLATE_DENY
    assert srv_mod._template_switches({"reasoning_effort": "high", "preserve_thinking": True}) == {"preserve_thinking": True}

    class _BaseTok:
        def __init__(self):
            self.seen = []
            self._tokenizer = SimpleNamespace(
                chat_template=self.chat_template,
                encode=lambda s, add_special_tokens=False: [ord(c) for c in s],
            )

    class _InkMapTok(_BaseTok):
        chat_template = (
            '{%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99} -%}'
            "{{ reasoning_effort }}<|message_model|><|content_thinking|><|end_message|><|content_text|><|content_invoke_tool_json|><|call_id|>"
        )

        def apply_chat_template(self, msgs, tools=None, add_generation_prompt=True, tokenize=False, **kw):
            self.seen.append(dict(kw))
            return "<prompt><|message_model|>"

    class _Qwen38Tok(_BaseTok):
        chat_template = "{% if enable_thinking %}<think>{% endif %}reasoning_effort not in ('xhigh', 'medium', 'low')"

        def apply_chat_template(self, msgs, tools=None, add_generation_prompt=True, tokenize=False, **kw):
            self.seen.append(dict(kw))
            return "<prompt><think>" if kw.get("enable_thinking") else "<prompt><think>\n\n</think>"

    class _Qwen4MapTok(_BaseTok):
        chat_template = qwen4_tpl

        def apply_chat_template(self, msgs, tools=None, add_generation_prompt=True, tokenize=False, **kw):
            self.seen.append(dict(kw))
            return "<prompt><think>" if kw.get("enable_thinking") else "<prompt><think></think>"

    ink_tok = _InkMapTok()
    s_ink = _make_stub_server(ink_tok, thinking=False)
    # Numeric effort [0.0, 1.0]: 1.0 -> 0.99, 0.0 -> "none" + thinking=False, unknown string -> "medium"
    p_num = s_ink.prepare({"model": "locals/m", "reasoning_effort": 1.0, "messages": [{"role": "user", "content": "hi"}]})
    assert p_num["thinking"] is True and ink_tok.seen[-1]["reasoning_effort"] == 0.99
    p_zero = s_ink.prepare({"model": "locals/m-thinking", "reasoning_effort": 0.0, "messages": [{"role": "user", "content": "hi"}]})
    assert p_zero["thinking"] is False and ink_tok.seen[-1]["reasoning_effort"] == "none"
    p_unk = s_ink.prepare({"model": "locals/m", "reasoning_effort": "auto", "messages": [{"role": "user", "content": "hi"}]})
    assert p_unk["thinking"] is True and ink_tok.seen[-1]["reasoning_effort"] == "medium"

    # Top-level enable_thinking / thinking / reasoning switches and precedence over chat_template_kwargs
    p_top = s_ink.prepare({"model": "locals/m", "enable_thinking": False,
                           "chat_template_kwargs": {"enable_thinking": True},
                           "messages": [{"role": "user", "content": "hi"}]})
    assert p_top["thinking"] is False and ink_tok.seen[-1]["reasoning_effort"] == "none"
    assert s_ink.prepare({"model": "locals/m", "thinking": True, "messages": [{"role": "user", "content": "hi"}]})["thinking"] is True
    assert s_ink.prepare({"model": "locals/m", "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": "hi"}]})["thinking"] is False
    assert s_ink.prepare({"model": "locals/m", "thinking": {"type": "enabled"}, "messages": [{"role": "user", "content": "hi"}]})["thinking"] is True
    assert s_ink.prepare({"model": "locals/m", "reasoning": {"enabled": True, "effort": 0.4}, "messages": [{"role": "user", "content": "hi"}]})["thinking"] is True
    assert ink_tok.seen[-1]["reasoning_effort"] == 0.4
    assert s_ink.prepare({"model": "locals/m", "reasoning": False, "messages": [{"role": "user", "content": "hi"}]})["thinking"] is False

    # Validation errors on bad reasoning_effort
    for bad_eff in (True, False, -0.1, 1.5, float("nan"), float("inf"), [1]):
        with pytest.raises(ValueError):
            s_ink.prepare({"model": "locals/m", "reasoning_effort": bad_eff, "messages": [{"role": "user", "content": "hi"}]})

    # Qwen3.8 with enable_thinking=False + reasoning_effort="high" must drop reasoning_effort (no conflict)
    q38_tok = _Qwen38Tok()
    s_q38 = _make_stub_server(q38_tok, thinking=False)
    p_q38_off = s_q38.prepare({"model": "locals/m", "enable_thinking": False, "reasoning_effort": "high",
                               "messages": [{"role": "user", "content": "hi"}]})
    assert p_q38_off["thinking"] is False and "reasoning_effort" not in q38_tok.seen[-1]
    p_q38_num = s_q38.prepare({"model": "locals/m", "reasoning_effort": 0.5, "messages": [{"role": "user", "content": "hi"}]})
    assert p_q38_num["thinking"] is True and q38_tok.seen[-1]["reasoning_effort"] == "medium"

    # Qwen4 with float effort and off
    q4_tok = _Qwen4MapTok()
    s_q4 = _make_stub_server(q4_tok, thinking=False)
    p_q4_num = s_q4.prepare({"model": "locals/m", "reasoning_effort": 0.5, "messages": [{"role": "user", "content": "hi"}]})
    assert p_q4_num["thinking"] is True and q4_tok.seen[-1]["reasoning_effort"] == "high"
    p_q4_zero = s_q4.prepare({"model": "locals/m", "reasoning_effort": 0, "messages": [{"role": "user", "content": "hi"}]})
    assert p_q4_zero["thinking"] is False and q4_tok.seen[-1]["reasoning_effort"] == "off"

    # Falsy-0 max_completion_tokens does not fall back to max_tokens; bool raises
    p_mct0 = s_ink.prepare({"model": "locals/m", "max_completion_tokens": 0, "max_tokens": 100,
                            "messages": [{"role": "user", "content": "hi"}]})
    assert p_mct0["max_tokens"] == s_ink.max_tokens
    p_mct50 = s_ink.prepare({"model": "locals/m", "max_completion_tokens": 50, "max_tokens": 100,
                             "messages": [{"role": "user", "content": "hi"}]})
    assert p_mct50["max_tokens"] == 50
    with pytest.raises(ValueError):
        s_ink.prepare({"model": "locals/m", "max_completion_tokens": False, "max_tokens": 100,
                       "messages": [{"role": "user", "content": "hi"}]})

    # _checkpoints() treats numeric 0 / 0.0 reasoning_effort as no thought on style="effort"
    class _EffortStripTok:
        chat_template = "<|content_thinking|>reasoning_effort"

        def apply_chat_template(self, msgs, tools=None, add_generation_prompt=False, tokenize=False, **kw):
            parts = []
            for idx, m in enumerate(msgs):
                role, content = m["role"], m.get("content", "")
                if role == "assistant":
                    rc = m.get("reasoning_content")
                    if idx == len(msgs) - 1 or not rc:
                        parts.append(f"<|msg|>{role}\n<think>\n\n</think>\n{content}<|end|>")
                    else:
                        parts.append(f"<|msg|>{role}\n{content}<|end|>")
                else:
                    parts.append(f"<|msg|>{role}\n{content}<|end|>")
            if add_generation_prompt:
                parts.append("<|msg|>assistant\n<think>\n")
            return "".join(parts)

        class _tokenizer:
            @staticmethod
            def encode(s, add_special_tokens=False):
                return [ord(c) for c in s]

    etok = _EffortStripTok()
    es = _make_stub_server(etok, thinking=True)
    es._ckpt_least = {"locals": 16}
    emsgs = [{"role": "user", "content": "X" * 2500}]
    etext = etok.apply_chat_template(emsgs, add_generation_prompt=True)
    eprompt = etok._tokenizer.encode(etext)
    assert not any(k == "reply" for _, k in es._checkpoints(etok, emsgs, None, {"reasoning_effort": 0.0}, etext, eprompt, style="effort"))
    assert not any(k == "reply" for _, k in es._checkpoints(etok, emsgs, None, {"reasoning_effort": 0}, etext, eprompt, style="effort"))
    assert any(k == "reply" for _, k in es._checkpoints(etok, emsgs, None, {"reasoning_effort": 0.5}, etext, eprompt, style="effort"))

    # 5. apis.anthropic_to_chat forwards budget_tokens & output_config.effort
    a_on = apis.anthropic_to_chat({
        "model": "locals/m",
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": "hi"}],
        "thinking": {"type": "enabled", "budget_tokens": 2048},
        "output_config": {"effort": "high"},
    }, "locals/m")
    assert a_on["chat_template_kwargs"] == {"enable_thinking": True}
    assert a_on["thinking_budget"] == 2048
    assert a_on["reasoning_effort"] == "high"
    a_off = apis.anthropic_to_chat({
        "model": "locals/m",
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": "hi"}],
        "thinking": {"type": "disabled", "budget_tokens": 2048},
    }, "locals/m")
    assert a_off["chat_template_kwargs"] == {"enable_thinking": False}
    assert "thinking_budget" not in a_off
