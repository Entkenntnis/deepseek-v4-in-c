# SPDX-License-Identifier: Apache-2.0
"""OpenAI-compatible request handling, stop sequences and response building."""

from __future__ import annotations

import json
import os
import secrets
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from . import chat, tools as tool_parsing


class OpenAIError(Exception):
    def __init__(
        self,
        message: str,
        status: int = 400,
        error_type: str = "invalid_request_error",
        code: str | None = None,
        param: str | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.status = status
        self.error_type = error_type
        self.code = code
        self.param = param

    def payload(self) -> dict[str, Any]:
        err: dict[str, Any] = {
            "message": self.message,
            "type": self.error_type,
        }
        if self.param is not None:
            err["param"] = self.param
        if self.code is not None:
            err["code"] = self.code
        return {"error": err}


class ClientDisconnected(Exception):
    pass


@dataclass
class ServerState:
    engine: Any
    tokenizer: Any
    model_id: str
    created: int
    eos_ids: list[int]
    ctx: int
    monitor: Any = None


@dataclass
class PreparedChat:
    chat_id: str
    created: int
    model: str
    prompt_ids: list[int]
    system_tools_len: int
    gen: int
    temp: float
    top_p: float
    top_k: int
    seed: int
    stops: list[str]
    stream: bool
    include_usage: bool
    prompt_text: str = ""
    request_json: str = ""
    tools: list[dict[str, Any]] = field(default_factory=list)
    tool_choice: Any = "auto"
    tool_schema: dict[str, Any] = field(default_factory=dict)


def model_object(state: ServerState) -> dict[str, Any]:
    return {
        "id": state.model_id,
        "object": "model",
        "created": state.created,
        "owned_by": "local",
    }


def load_eos_ids(model_dir: str, defaults: list[int] | None = None) -> list[int]:
    """Union default EOS ids with generation_config.json's eos_token_id."""
    ids: list[int] = []
    for x in defaults or [248044, 248046]:
        if int(x) not in ids:
            ids.append(int(x))
    cfg_path = os.path.join(model_dir, "generation_config.json")
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        eos = cfg.get("eos_token_id")
        if isinstance(eos, int) and not isinstance(eos, bool):
            vals = [eos]
        elif isinstance(eos, list):
            vals = [int(x) for x in eos if isinstance(x, int) and not isinstance(x, bool)]
        else:
            vals = []
        for x in vals:
            if x not in ids:
                ids.append(x)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        pass
    return ids


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _as_positive_int(v: Any, name: str) -> int:
    if not isinstance(v, int) or isinstance(v, bool):
        raise OpenAIError(f"{name} must be an integer", param=name)
    if v < 1:
        raise OpenAIError(f"{name} must be at least 1", param=name)
    return v


def _parse_stops(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        seqs = [raw]
    elif isinstance(raw, list):
        if len(raw) > 4:
            raise OpenAIError("stop: at most 4 sequences are supported", param="stop")
        seqs = raw
    else:
        raise OpenAIError("stop must be a string or a list of strings", param="stop")
    out: list[str] = []
    for s in seqs:
        if not isinstance(s, str):
            raise OpenAIError("stop sequences must be strings", param="stop")
        if s == "":
            raise OpenAIError("stop sequences must be non-empty", param="stop")
        out.append(s)
    return out


def _normalize_tools(body: dict[str, Any]) -> tuple[list[dict[str, Any]], Any, dict[str, Any]]:
    raw_tools = body.get("tools")
    if raw_tools is None and body.get("functions") is not None:
        raw_fns = body.get("functions")
        if not isinstance(raw_fns, list):
            raise OpenAIError("functions must be a list", param="functions")
        raw_tools = [{"type": "function", "function": fn} for fn in raw_fns]
    if raw_tools is None:
        raw_tools = []
    if not isinstance(raw_tools, list):
        raise OpenAIError("tools must be a list", param="tools")

    tools: list[dict[str, Any]] = []
    for i, spec in enumerate(raw_tools):
        if not isinstance(spec, dict):
            raise OpenAIError(f"tools[{i}] must be an object", param="tools")
        if spec.get("type") not in (None, "function"):
            raise OpenAIError("only function tools are supported", param="tools")
        fn = spec.get("function")
        if not isinstance(fn, dict):
            if isinstance(spec.get("name"), str):
                fn = spec
            else:
                raise OpenAIError(f"tools[{i}].function must be an object", param="tools")
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            raise OpenAIError(f"tools[{i}].function.name must be a non-empty string", param="tools")
        params = fn.get("parameters")
        if params is not None and not isinstance(params, dict):
            raise OpenAIError(f"tools[{i}].function.parameters must be an object", param="tools")
        if "description" in fn and fn["description"] is not None and not isinstance(fn["description"], str):
            raise OpenAIError(f"tools[{i}].function.description must be a string", param="tools")
        fn_copy = dict(fn)
        fn_copy["name"] = name.strip()
        if fn_copy.get("description") is None:
            fn_copy.pop("description", None)
        if params is None:
            fn_copy["parameters"] = {"type": "object", "properties": {}}
        tools.append({"type": "function", "function": fn_copy})

    raw_choice = body.get("tool_choice")
    if raw_choice is None:
        raw_choice = body.get("function_call")
    if raw_choice is None:
        raw_choice = "auto"
    if isinstance(raw_choice, str):
        if raw_choice not in ("auto", "none", "required"):
            raise OpenAIError("tool_choice must be 'auto', 'none', 'required' or a function object",
                              param="tool_choice")
        if raw_choice == "none":
            return [], "none", {}
        if raw_choice == "required" and not tools:
            raise OpenAIError("tool_choice='required' needs at least one tool", param="tool_choice")
        active = tools
        choice: Any = raw_choice
    elif isinstance(raw_choice, dict):
        fn = raw_choice.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            cname = fn["name"].strip()
        elif isinstance(raw_choice.get("name"), str):
            cname = raw_choice["name"].strip()
        else:
            raise OpenAIError("tool_choice object needs function.name", param="tool_choice")
        matches = [t for t in tools if t["function"]["name"] == cname]
        if not matches:
            raise OpenAIError(f"tool '{cname}' not found in tools", param="tool_choice")
        active = matches
        choice = {"type": "function", "function": {"name": cname}}
    else:
        raise OpenAIError("tool_choice must be a string or an object", param="tool_choice")

    schema: dict[str, Any] = {}
    for t in active:
        fn = t["function"]
        params = fn.get("parameters")
        props = params.get("properties") if isinstance(params, dict) else None
        schema[fn["name"]] = props if isinstance(props, dict) else {}
    return active, choice, schema


def prepare_chat(state: ServerState, body: Any) -> PreparedChat:
    if not isinstance(body, dict):
        raise OpenAIError("request body must be a JSON object")

    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise OpenAIError("messages must be a non-empty list", param="messages")

    model = body.get("model")
    if model is None or model == "":
        model = state.model_id
    elif not isinstance(model, str):
        raise OpenAIError("model must be a string", param="model")

    def pick_max_tokens() -> int:
        if body.get("max_completion_tokens") is not None:
            return _as_positive_int(body.get("max_completion_tokens"), "max_completion_tokens")
        if body.get("max_tokens") is not None:
            return _as_positive_int(body.get("max_tokens"), "max_tokens")
        return 256

    gen = pick_max_tokens()

    raw_temp = body.get("temperature")
    if raw_temp is None:
        temp = 0.7
    elif _is_number(raw_temp):
        temp = float(raw_temp)
        if temp < 0:
            raise OpenAIError("temperature must be >= 0", param="temperature")
    else:
        raise OpenAIError("temperature must be a number", param="temperature")

    raw_top_p = body.get("top_p")
    if raw_top_p is None:
        top_p = 0.95
    elif _is_number(raw_top_p):
        top_p = float(raw_top_p)
        if top_p < 0 or top_p > 1:
            raise OpenAIError("top_p must be between 0 and 1", param="top_p")
    else:
        raise OpenAIError("top_p must be a number", param="top_p")

    raw_top_k = body.get("top_k")
    if raw_top_k is None:
        top_k = 20
    elif isinstance(raw_top_k, int) and not isinstance(raw_top_k, bool):
        top_k = raw_top_k
        if top_k < 0:
            raise OpenAIError("top_k must be >= 0", param="top_k")
    else:
        raise OpenAIError("top_k must be an integer", param="top_k")

    raw_seed = body.get("seed")
    if raw_seed is None:
        seed = secrets.randbelow(2**31)
    elif isinstance(raw_seed, int) and not isinstance(raw_seed, bool):
        seed = raw_seed
    else:
        raise OpenAIError("seed must be an integer", param="seed")

    stops = _parse_stops(body.get("stop"))

    stream = body.get("stream", False)
    if not isinstance(stream, bool):
        raise OpenAIError("stream must be a boolean", param="stream")

    stream_options = body.get("stream_options")
    if stream_options is None:
        stream_options = {}
    if not isinstance(stream_options, dict):
        raise OpenAIError("stream_options must be an object", param="stream_options")
    include_usage = bool(stream_options.get("include_usage", False))
    try:
        active_tools, tool_choice, tool_schema = _normalize_tools(body)
    except OpenAIError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise OpenAIError(f"invalid tools: {exc}", param="tools") from exc

    try:
        prompt_ids, system_tools_len = chat.build_token_ids_with_prefix(
            messages, state.tokenizer, tools=active_tools, tool_choice=tool_choice)
    except ValueError as exc:
        raise OpenAIError(str(exc), param="messages") from exc

    if len(prompt_ids) >= state.ctx:
        raise OpenAIError(
            f"prompt is too long: {len(prompt_ids)} tokens exceeds the context "
            f"window of {state.ctx} tokens (at least 1 token must remain for output)",
            param="messages",
            code="context_length_exceeded",
        )

    return PreparedChat(
        chat_id="chatcmpl-" + secrets.token_hex(12),
        created=int(time.time()),
        model=model,
        prompt_ids=prompt_ids,
        system_tools_len=system_tools_len,
        gen=gen,
        temp=temp,
        top_p=top_p,
        top_k=top_k,
        seed=seed,
        stops=stops,
        stream=stream,
        include_usage=include_usage,
        prompt_text=chat.render_text(messages, tools=active_tools, tool_choice=tool_choice),
        request_json=json.dumps(body, ensure_ascii=False, indent=2),
        tools=active_tools,
        tool_choice=tool_choice,
        tool_schema=tool_schema,
    )


class StopBuffer:
    """Incremental stop-sequence matcher that does not leak split matches."""

    def __init__(self, stops: list[str]):
        self.stops = [s for s in stops if s]
        self.max_len = max((len(s) for s in self.stops), default=0)
        self.buf = ""
        self.matched = False
        self.stop_string: str | None = None

    def feed(self, text: str, final: bool = False) -> tuple[str, bool]:
        if self.matched:
            return "", True
        if text:
            self.buf += text

        if self.stops:
            best_idx: int | None = None
            best_stop: str | None = None
            for s in self.stops:
                idx = self.buf.find(s)
                if idx >= 0 and (best_idx is None or idx < best_idx):
                    best_idx = idx
                    best_stop = s
            if best_idx is not None:
                out = self.buf[:best_idx]
                self.buf = ""
                self.matched = True
                self.stop_string = best_stop
                return out, True

        if final:
            out = self.buf
            self.buf = ""
            return out, False

        keep = self.max_len - 1 if self.max_len > 0 else 0
        if len(self.buf) > keep:
            cut = len(self.buf) - keep
            out = self.buf[:cut]
            self.buf = self.buf[cut:]
            return out, False
        return "", False


class ReasoningSplitter:
    """Incrementally split <think> reasoning from the final assistant content."""

    CLOSE = "</think>"
    OPEN = "<think>"

    def __init__(self):
        self.in_reasoning = True
        self.content_started = False
        self._prefix_checked = False
        self.buf = ""

    def feed(self, text: str) -> tuple[str, str]:
        if not self.in_reasoning:
            return "", self._content_text(text)
        self.buf += text
        if not self._prefix_checked:
            if len(self.buf) < len(self.OPEN) and self.OPEN.startswith(self.buf):
                return "", ""
            if self.buf.startswith(self.OPEN):
                self.buf = self.buf[len(self.OPEN):]
            self._prefix_checked = True
        idx = self.buf.find(self.CLOSE)
        if idx >= 0:
            reasoning = self.buf[:idx]
            rest = self.buf[idx + len(self.CLOSE):]
            self.buf = ""
            self.in_reasoning = False
            return reasoning, self._content_text(rest)
        keep = len(self.CLOSE) - 1
        if len(self.buf) <= keep:
            return "", ""
        cut = len(self.buf) - keep
        reasoning = self.buf[:cut]
        self.buf = self.buf[cut:]
        return reasoning, ""

    def finish(self) -> tuple[str, str]:
        if self.in_reasoning:
            reasoning = self.buf
            self.buf = ""
            self.in_reasoning = False
            return reasoning, ""
        return "", ""

    def _content_text(self, text: str) -> str:
        if not self.content_started:
            text = text.lstrip("\r\n")
            if not text:
                return ""
            self.content_started = True
        return text


def _finish_reason(engine_reason: str, stop_hit: bool) -> str:
    if stop_hit:
        return "stop"
    if engine_reason in ("eos", "stop", ""):
        return "stop"
    if engine_reason == "length":
        return "length"
    if engine_reason == "cancel":
        return "cancel"
    return "stop"


def _usage(prompt_tokens: int, completion_tokens: int) -> dict[str, int]:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def generate_nonstream(state: ServerState, prep: PreparedChat) -> dict[str, Any]:
    # Keep special tokens so <tool_call>/</tool_call> reach the parser; EOS
    # tokens are filtered before text generation and the parser strips markup.
    detok = state.tokenizer.incremental_detokenizer(skip_special_tokens=False)
    splitter = ReasoningSplitter()
    stopbuf = StopBuffer(prep.stops)
    pieces: list[str] = []
    reasoning_parts: list[str] = []
    completion_ids: list[int] = []
    stop_hit = [False]
    eos_set = set(state.eos_ids)
    monitor = state.monitor
    if monitor is not None:
        monitor.request_begin(prep)

    def on_event(ev: dict[str, Any]) -> None:
        if monitor is not None:
            monitor.engine_event(prep, ev)

    def on_token(tok: int) -> bool:
        if tok in eos_set:
            return True
        completion_ids.append(tok)
        text = detok.feed(tok)
        if monitor is not None:
            monitor.add_token(prep, tok, text)
        reasoning, content_text = splitter.feed(text)
        if reasoning:
            reasoning_parts.append(reasoning)
        out, matched = stopbuf.feed(content_text, final=False)
        if out:
            pieces.append(out)
        if matched:
            stop_hit[0] = True
            return False
        return True

    try:
        result = state.engine.generate(
            prep.prompt_ids,
            prep.gen,
            state.eos_ids,
            temp=prep.temp,
            top_p=prep.top_p,
            top_k=prep.top_k,
            seed=prep.seed,
            system_len=prep.system_tools_len,
            on_token=on_token,
            on_event=on_event,
        )
    except Exception as exc:
        if monitor is not None:
            monitor.request_fail(prep, str(exc))
        from .engine import EngineError

        if isinstance(exc, EngineError):
            raise OpenAIError(str(exc), status=500, error_type="server_error") from exc
        raise

    final_text = detok.finish()
    final_reasoning, final_content = splitter.feed(final_text)
    if final_reasoning:
        reasoning_parts.append(final_reasoning)
    tail_reasoning, tail_content = splitter.finish()
    if tail_reasoning:
        reasoning_parts.append(tail_reasoning)
    out, matched = stopbuf.feed(final_content + tail_content, final=True)
    if out:
        pieces.append(out)
    if matched:
        stop_hit[0] = True

    raw_content = "".join(pieces)
    raw_reasoning = "".join(reasoning_parts)
    content: Any = raw_content
    tool_calls: list[dict[str, Any]] = []
    finish = _finish_reason(str(result.get("finish_reason", "")), stop_hit[0])
    if prep.tools:
        stripped, calls = tool_parsing.split_tool_calls(raw_content, prep.tool_schema)
        if calls:
            tool_calls = calls
            content = stripped.strip() or None
            if finish != "cancel":
                finish = "tool_calls"
    prompt_tokens = int(result.get("prompt_tokens") or len(prep.prompt_ids))
    completion_tokens = len(completion_ids)
    if monitor is not None:
        mon_text = content or ""
        if tool_calls:
            mon_text += ("\n" if mon_text else "") + "[tool_calls] " + ", ".join(
                tc["function"]["name"] for tc in tool_calls)
        monitor.request_end(prep, mon_text, finish, prompt_tokens, completion_tokens)

    message: dict[str, Any] = {"role": "assistant", "content": content}
    if raw_reasoning:
        message["reasoning_content"] = raw_reasoning
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": prep.chat_id,
        "object": "chat.completion",
        "created": prep.created,
        "model": prep.model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish,
            }
        ],
        "usage": _usage(prompt_tokens, completion_tokens),
    }


def generate_stream(
    state: ServerState,
    prep: PreparedChat,
    emit: Callable[[Any], None],
    is_disconnected: Callable[[], bool] | None = None,
) -> None:
    detok = state.tokenizer.incremental_detokenizer(skip_special_tokens=False)
    splitter = ReasoningSplitter()
    stopbuf = StopBuffer(prep.stops)
    completion_ids: list[int] = []
    stop_hit = [False]
    eos_set = set(state.eos_ids)
    answer_parts: list[str] = []
    reasoning_parts: list[str] = []
    monitor = state.monitor
    if monitor is not None:
        monitor.request_begin(prep)

    def on_event(ev: dict[str, Any]) -> None:
        if monitor is not None:
            monitor.engine_event(prep, ev)

    base = {
        "id": prep.chat_id,
        "object": "chat.completion.chunk",
        "created": prep.created,
        "model": prep.model,
    }

    def emit_chunk(delta: dict[str, Any], finish_reason: str | None = None,
                   choices: list[Any] | None = None, usage: Any = None) -> None:
        chunk: dict[str, Any] = dict(base)
        if choices is not None:
            chunk["choices"] = choices
        else:
            chunk["choices"] = [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish_reason,
                }
            ]
        if usage is not None:
            chunk["usage"] = usage
        emit(chunk)

    emit_chunk({"role": "assistant", "content": ""})

    tfilter = tool_parsing.ToolStreamFilter(prep.tool_schema) if prep.tools else None
    tool_calls_out: list[dict[str, Any]] = []

    def emit_events(events: list[tuple[str, Any]]) -> None:
        for kind, val in events:
            if kind == "content":
                answer_parts.append(str(val))
                emit_chunk({"content": str(val)})
            elif kind == "tool_call":
                idx = len(tool_calls_out)
                tool_calls_out.append(val)
                emit_chunk({
                    "tool_calls": [{
                        "index": idx,
                        "id": val["id"],
                        "type": "function",
                        "function": {
                            "name": val["function"]["name"],
                            "arguments": "",
                        },
                    }]
                })
                emit_chunk({
                    "tool_calls": [{
                        "index": idx,
                        "function": {
                            "arguments": val["function"]["arguments"],
                        },
                    }]
                })

    def feed_out(text: str) -> None:
        if not text:
            return
        if tfilter is not None:
            emit_events(tfilter.feed(text))
        else:
            answer_parts.append(text)
            emit_chunk({"content": text})

    def feed_reasoning(text: str) -> None:
        if not text:
            return
        reasoning_parts.append(text)
        emit_chunk({"reasoning_content": text})

    def on_token(tok: int) -> bool:
        if is_disconnected is not None and is_disconnected():
            try:
                state.engine.cancel()
            except Exception:
                pass
            raise ClientDisconnected("client disconnected")
        if tok in eos_set:
            return True
        completion_ids.append(tok)
        text = detok.feed(tok)
        if monitor is not None:
            monitor.add_token(prep, tok, text)
        reasoning, content_text = splitter.feed(text)
        feed_reasoning(reasoning)
        out, matched = stopbuf.feed(content_text, final=False)
        if out:
            feed_out(out)
        if matched:
            stop_hit[0] = True
            return False
        return True

    try:
        result = state.engine.generate(
            prep.prompt_ids,
            prep.gen,
            state.eos_ids,
            temp=prep.temp,
            top_p=prep.top_p,
            top_k=prep.top_k,
            seed=prep.seed,
            system_len=prep.system_tools_len,
            on_token=on_token,
            on_event=on_event,
        )
    except Exception as exc:
        if monitor is not None:
            monitor.request_fail(prep, str(exc))
        raise

    final_text = detok.finish()
    final_reasoning, final_content = splitter.feed(final_text)
    feed_reasoning(final_reasoning)
    tail_reasoning, tail_content = splitter.finish()
    feed_reasoning(tail_reasoning)
    out, matched = stopbuf.feed(final_content + tail_content, final=True)
    if out:
        feed_out(out)
    if matched:
        stop_hit[0] = True
    if tfilter is not None:
        emit_events(tfilter.finish())

    finish = _finish_reason(str(result.get("finish_reason", "")), stop_hit[0])
    if tool_calls_out and finish != "cancel":
        finish = "tool_calls"
    prompt_tokens = int(result.get("prompt_tokens") or len(prep.prompt_ids))
    completion_tokens = len(completion_ids)
    usage = _usage(prompt_tokens, completion_tokens)
    if monitor is not None:
        mon_text = "".join(answer_parts)
        if tool_calls_out:
            mon_text += ("\n" if mon_text else "") + "[tool_calls] " + ", ".join(
                tc["function"]["name"] for tc in tool_calls_out)
        monitor.request_end(prep, mon_text, finish,
                            prompt_tokens, completion_tokens)

    emit_chunk({}, finish_reason=finish)
    if prep.include_usage:
        emit_chunk({}, choices=[], usage=usage)
    emit("[DONE]")


__all__ = [
    "OpenAIError",
    "ClientDisconnected",
    "ServerState",
    "PreparedChat",
    "StopBuffer",
    "ReasoningSplitter",
    "model_object",
    "load_eos_ids",
    "prepare_chat",
    "generate_nonstream",
    "generate_stream",
]
