# SPDX-License-Identifier: Apache-2.0
"""Parser for Qwen4's textual <tool_call> blocks and OpenAI tool_calls."""

from __future__ import annotations

import json
import re
import secrets
from typing import Any

START = "<tool_call>"
END = "</tool_call>"

_FUNC_RE = re.compile(r"<function=([^>\n]+)>(.*?)</function>", re.S)
_PARAM_RE = re.compile(r"<parameter=([^>\r\n]+)>\r?\n?(.*?)\r?\n?</parameter>", re.S)


def _convert_value(raw: str, expected_type: Any) -> Any:
    if expected_type == "string":
        return raw
    if expected_type in ("object", "array", "integer", "number", "boolean", "null"):
        try:
            return json.loads(raw)
        except (ValueError, TypeError):
            return raw
    stripped = raw.strip()
    if not stripped:
        return raw
    try:
        val = json.loads(stripped)
    except (ValueError, TypeError):
        return raw
    if isinstance(val, (dict, list, bool, int, float)) or val is None:
        return val
    return val if isinstance(val, str) and stripped.startswith('"') else raw


def _schema_for(schema: dict[str, Any], fn_name: str, param: str) -> Any:
    props = schema.get(fn_name)
    if not isinstance(props, dict):
        return None
    p = props.get(param)
    if not isinstance(p, dict):
        return None
    return p.get("type")


def parse_tool_call_body(body: str, schema: dict[str, Any] | None = None) -> dict[str, Any] | None:
    schema = schema or {}
    m = _FUNC_RE.search(body)
    if not m:
        return None
    name = m.group(1).strip()
    if not name:
        return None
    inner = m.group(2)
    args: dict[str, Any] = {}
    for pm in _PARAM_RE.finditer(inner):
        pname = pm.group(1).strip()
        if not pname:
            continue
        raw = pm.group(2)
        args[pname] = _convert_value(raw, _schema_for(schema, name, pname))
    return {
        "id": "call_" + secrets.token_hex(12),
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(args, ensure_ascii=False, separators=(",", ":")),
        },
    }


class ToolStreamFilter:
    """Incremental filter separating plain content from <tool_call> blocks.

    feed()/finish() return a list of ("content", str) and ("tool_call", dict)
    events. Markup never leaks into content; an incomplete tool call at EOF is
    dropped rather than emitted as plain text.
    """

    def __init__(self, schema: dict[str, Any] | None = None):
        self.schema = schema or {}
        self.buf = ""
        self.in_tool = False
        self.tool_buf = ""

    @staticmethod
    def _hold_len(buf: str, marker: str) -> int:
        max_k = min(len(buf), len(marker) - 1)
        for k in range(max_k, 0, -1):
            if marker.startswith(buf[-k:]):
                return k
        return 0

    def feed(self, text: str) -> list[tuple[str, Any]]:
        if text:
            self.buf += text
        out: list[tuple[str, Any]] = []
        while True:
            if not self.in_tool:
                idx = self.buf.find(START)
                if idx >= 0:
                    if idx > 0:
                        out.append(("content", self.buf[:idx]))
                    self.buf = self.buf[idx + len(START):]
                    self.in_tool = True
                    self.tool_buf = ""
                    continue
                hold = self._hold_len(self.buf, START)
                emit = self.buf[: len(self.buf) - hold]
                if emit:
                    out.append(("content", emit))
                self.buf = self.buf[len(self.buf) - hold:]
                break
            idx = self.buf.find(END)
            if idx >= 0:
                body = self.tool_buf + self.buf[:idx]
                self.buf = self.buf[idx + len(END):]
                self.in_tool = False
                self.tool_buf = ""
                tc = parse_tool_call_body(body, self.schema)
                if tc is not None:
                    out.append(("tool_call", tc))
                continue
            hold = self._hold_len(self.buf, END)
            self.tool_buf += self.buf[: len(self.buf) - hold]
            self.buf = self.buf[len(self.buf) - hold:]
            break
        return out

    def finish(self) -> list[tuple[str, Any]]:
        out: list[tuple[str, Any]] = []
        if self.in_tool:
            self.in_tool = False
            self.tool_buf = ""
            self.buf = ""
            return out
        if self.buf:
            out.append(("content", self.buf))
            self.buf = ""
        return out


def split_tool_calls(text: str, schema: dict[str, Any] | None = None
                     ) -> tuple[str, list[dict[str, Any]]]:
    filt = ToolStreamFilter(schema)
    events = filt.feed(text) + filt.finish()
    content = "".join(str(v) for k, v in events if k == "content")
    calls = [v for k, v in events if k == "tool_call"]
    if not calls:
        return text, []
    return content, calls


__all__ = ["ToolStreamFilter", "split_tool_calls", "parse_tool_call_body"]
