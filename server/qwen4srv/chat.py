# SPDX-License-Identifier: Apache-2.0
"""Qwen4 chat-template rendering (text, tools and tool results)."""

from __future__ import annotations

import json
from typing import Any, Iterator


def render_content(content: Any) -> str:
    """Normalize an OpenAI message content field to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue
            if not isinstance(item, dict):
                raise ValueError("content parts must be objects or strings")
            ptype = item.get("type")
            if ptype == "text":
                text = item.get("text", "")
                if text is None:
                    text = ""
                if not isinstance(text, str):
                    raise ValueError("text content part must contain a string")
                parts.append(text)
            elif ptype in ("image", "image_url", "video", "video_url", "audio", "audio_url"):
                raise ValueError(f"unsupported content part type {ptype!r}: vision/audio is not supported")
            else:
                raise ValueError(f"unsupported content part type {ptype!r}")
        return "".join(parts)
    raise ValueError("message content must be a string or a list of content parts")


def _normalize_tool_calls(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("tool_calls must be a list")
    calls: list[dict[str, Any]] = []
    for call in raw:
        if not isinstance(call, dict):
            raise ValueError("each tool_call must be an object")
        fn = call.get("function")
        if not isinstance(fn, dict):
            fn = call if isinstance(call.get("name"), str) else None
        if not isinstance(fn, dict):
            raise ValueError("tool_call.function must be an object")
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("tool_call.function.name must be a non-empty string")
        args = fn.get("arguments")
        if args is None:
            parsed: dict[str, Any] = {}
        elif isinstance(args, dict):
            parsed = dict(args)
        elif isinstance(args, str):
            if args.strip() == "":
                parsed = {}
            else:
                try:
                    obj = json.loads(args)
                except (ValueError, TypeError) as exc:
                    raise ValueError("tool_call.function.arguments must be valid JSON") from exc
                if not isinstance(obj, dict):
                    raise ValueError("tool_call.function.arguments must decode to a JSON object")
                parsed = obj
        else:
            raise ValueError("tool_call.function.arguments must be a JSON string or object")
        calls.append({"name": name.strip(), "arguments": parsed})
    return calls


def _normalize_messages(messages: Any) -> list[dict[str, Any]]:
    if not isinstance(messages, list):
        raise ValueError("messages must be a list")
    out: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            raise ValueError("each message must be an object")
        role = msg.get("role")
        if not isinstance(role, str):
            raise ValueError("message role must be a string")
        if role == "developer":
            role = "system"
        if role not in ("system", "user", "assistant", "tool"):
            raise ValueError(
                f"unsupported message role {role!r}. Supported roles are system, developer, user, assistant and tool."
            )
        content = render_content(msg.get("content"))
        if role == "assistant":
            calls = _normalize_tool_calls(msg.get("tool_calls"))
            raw_reasoning = msg.get("reasoning_content")
            if raw_reasoning is None:
                raw_reasoning = msg.get("reasoning")
            reasoning = "" if raw_reasoning is None else render_content(raw_reasoning)
            out.append({
                "role": role,
                "content": content,
                "reasoning": reasoning,
                "tool_calls": calls,
            })
        elif role == "tool":
            cid = msg.get("tool_call_id")
            out.append({
                "role": role,
                "content": content,
                "tool_call_id": str(cid) if cid is not None else None,
            })
        else:
            if msg.get("tool_calls"):
                raise ValueError("tool_calls are only valid on assistant messages")
            out.append({"role": role, "content": content})
    return out


def _json_compact(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _tool_directive(tool_choice: Any) -> str | None:
    if tool_choice == "required":
        return "\n\nYou must call a function."
    if isinstance(tool_choice, dict):
        fn = tool_choice.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            return f"\n\nYou must call the function {fn['name']}."
    return None


def _render_parts_tagged(messages: Any, tools: Any = None, tool_choice: Any = "auto"
                         ) -> Iterator[tuple[bool, str, bool]]:
    """Yield (is_structural, text, marks_system_tools_boundary)."""
    norm_msgs = _normalize_messages(messages)
    active_tools = list(tools or []) if tool_choice != "none" else []
    n_leading_sys = 0
    while (n_leading_sys < len(norm_msgs)
           and norm_msgs[n_leading_sys]["role"] == "system"):
        n_leading_sys += 1

    tools_boundary = n_leading_sys == 0
    yield True, (
        "<|im_start|>system\n"
        "Reasoning effort is set to low."
    ), False
    if active_tools:
        yield True, (
            "\n\n"
            "# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>\n"
        ), False
        for tool in active_tools:
            yield False, _json_compact(tool), False
            yield True, "\n", False
        yield True, (
            "</tools>\n\n"
            "If you choose to call a function, use exactly this format:\n"
            "<tool_call>\n"
            "<function={function-name}>\n"
            "<parameter={parameter-name}>\n"
            "{parameter-value}\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>"
        ), False
        directive = _tool_directive(tool_choice)
        if directive:
            yield True, directive, False
    yield True, "<|im_end|>\n", tools_boundary

    for idx, msg in enumerate(norm_msgs):
        role = msg["role"]
        content = msg["content"]
        is_last_leading_sys = (idx == n_leading_sys - 1 and n_leading_sys > 0)
        if role in ("system", "user"):
            yield True, f"<|im_start|>{role}\n", False
            yield False, content, False
            yield True, "<|im_end|>\n", bool(is_last_leading_sys and role == "system")
        elif role == "assistant":
            reasoning = (msg.get("reasoning") or "").strip()
            yield True, "<|im_start|>assistant\n<think>", False
            if reasoning:
                yield False, reasoning, False
            yield True, "</think>", False
            yield False, content.strip(), False
            for call in msg.get("tool_calls") or []:
                yield True, "<tool_call>\n<function=", False
                yield False, call["name"], False
                yield True, ">\n", False
                for arg_name, arg_value in call["arguments"].items():
                    yield True, "<parameter=", False
                    yield False, str(arg_name), False
                    yield True, ">\n", False
                    if isinstance(arg_value, str):
                        yield False, arg_value, False
                    else:
                        yield False, _json_compact(arg_value), False
                    yield True, "\n</parameter>\n", False
                yield True, "</function>\n</tool_call>", False
            yield True, "<|im_end|>\n", False
        elif role == "tool":
            yield True, "<|im_start|>tool\n", False
            yield False, content, False
            yield True, "\n<|im_end|>\n", False

    yield True, "<|im_start|>assistant\n<think>", False


def _render_parts(messages: Any, tools: Any = None, tool_choice: Any = "auto"
                  ) -> Iterator[tuple[bool, str]]:
    """Yield (is_structural, text) pairs.

    Structural pieces may contain special tokens; textual pieces (user text,
    tool arguments, tool JSON) are tokenized with specials disabled.
    """
    for is_struct, text, _boundary in _render_parts_tagged(
            messages, tools, tool_choice):
        yield is_struct, text


def render_text(messages: Any, tools: Any = None, tool_choice: Any = "auto") -> str:
    """Render messages to the plain Qwen4 prompt string (thinking enabled)."""
    return "".join(text for _, text in _render_parts(messages, tools, tool_choice))


def build_token_ids_with_prefix(messages: Any, tokenizer: Any,
                                tools: Any = None, tool_choice: Any = "auto"
                                ) -> tuple[list[int], int]:
    """Render to token ids and return the end of the stable system/tools prefix."""
    ids: list[int] = []
    prefix_len = 0
    for is_struct, text, boundary in _render_parts_tagged(
            messages, tools, tool_choice):
        if not text:
            continue
        ids.extend(tokenizer.encode(text, allow_special=is_struct))
        if boundary:
            prefix_len = len(ids)
    return ids, prefix_len


def build_token_ids(messages: Any, tokenizer: Any, tools: Any = None,
                    tool_choice: Any = "auto") -> list[int]:
    """Render messages directly to token ids, isolating structural tokens."""
    ids, _prefix_len = build_token_ids_with_prefix(
        messages, tokenizer, tools, tool_choice)
    return ids


# Aliases for readability/callers.
render_messages = render_text
encode_messages = build_token_ids


__all__ = [
    "render_content",
    "render_text",
    "build_token_ids",
    "build_token_ids_with_prefix",
    "render_messages",
    "encode_messages",
]
