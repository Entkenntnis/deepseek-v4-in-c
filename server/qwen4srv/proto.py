# SPDX-License-Identifier: Apache-2.0
"""Line protocol used between the Python server and bin/qwen4.

Every event/command is one line: the first whitespace-separated token is the
name, and the rest are ``key=value`` fields.  Binary/string fields use
``key=hex:<hex of utf-8 bytes>``.  Commands may also carry comma-separated
integer lists (``tokens=``, ``eos=``).

Engine -> Python events:
    ready ctx=<int> layers=<int>
    start prompt_tokens=<int> gen=<int> cached_tokens=<int> cache_source=none|ram|disk
    token id=<int> index=<int>
    done prompt_tokens=<int> generated=<int> reason=eos|length|cancel
    error msg=hex:<hex-utf8>
    pong

Python -> Engine commands:
    generate tokens=<csv> gen=<int> eos=<csv or -1> temp=<float> top_p=<float> top_k=<int> seed=<int> system_len=<int>
    reset
    ping
    quit

Additional progress events:
    prefill done=<i> total=<n> elapsed=<s> [layer=<l> layers=<n>]
    prefill_done elapsed=<s>
    done ... elapsed=<s>

``prefill`` progress ``done`` includes tokens restored from an earlier prefix
cache; the prefill ``elapsed`` timer starts after cache restoration.  Engine
emits layer progress within a batched prefill chunk so the TUI updates before
the chunk finishes.
"""

from __future__ import annotations

from typing import Any


def hex_field(value: str | bytes) -> str:
    raw = value.encode("utf-8") if isinstance(value, str) else bytes(value)
    return "hex:" + raw.hex()


def _format_float(value: Any) -> str:
    # Keep enough precision for temperature/top_p while avoiding locale issues.
    return repr(float(value))


def encode_command(cmd: dict[str, Any]) -> str:
    """Serialise one command dict to a single protocol line (no newline)."""
    name = str(cmd.get("cmd") or cmd.get("command") or "")
    if not name:
        raise ValueError("command has no cmd")

    fields: list[str] = []
    if name == "generate":
        tokens = cmd.get("tokens")
        if tokens is None:
            raise ValueError("generate needs a token list")
        fields.append("tokens=" + ",".join(str(int(i)) for i in tokens))
        fields.append(f"gen={int(cmd.get('gen', 0))}")

        eos = cmd.get("eos", -1)
        if eos is None:
            fields.append("eos=-1")
        elif isinstance(eos, (list, tuple, set)):
            if eos:
                fields.append("eos=" + ",".join(str(int(i)) for i in eos))
            else:
                fields.append("eos=-1")
        else:
            fields.append(f"eos={int(eos)}")

        fields.append("temp=" + _format_float(cmd.get("temp", 0.0)))
        fields.append("top_p=" + _format_float(cmd.get("top_p", 0.95)))
        fields.append(f"top_k={int(cmd.get('top_k', 0))}")
        fields.append(f"seed={int(cmd.get('seed', -1))}")
        fields.append(f"system_len={int(cmd.get('system_len', 0) or 0)}")
    elif name in ("reset", "ping", "quit"):
        pass
    else:
        raise ValueError(f"unknown command {name!r}")

    return " ".join((name, *fields))


def _parse_number(value: str) -> Any:
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def parse_event(line: str) -> dict[str, Any] | None:
    """Parse one engine event line into a dict with an ``event`` key."""
    parts = line.strip().split()
    if not parts:
        return None
    ev: dict[str, Any] = {"event": parts[0]}
    for field in parts[1:]:
        key, sep, value = field.partition("=")
        if not sep:
            continue
        if value.startswith("hex:"):
            try:
                ev[key] = bytes.fromhex(value[4:]).decode("utf-8", "replace")
            except ValueError:
                ev[key] = value[4:].encode("utf-8", "replace").decode(
                    "utf-8", "replace"
                )
        else:
            ev[key] = _parse_number(value)
    return ev
