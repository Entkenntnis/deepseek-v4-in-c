# SPDX-License-Identifier: Apache-2.0
"""Thread-safe live state for the terminal monitor (server/qwen4srv/tui.py)."""

from __future__ import annotations

import collections
import threading
import time
from typing import Any


def _now() -> float:
    return time.monotonic()


class Monitor:
    def __init__(self, model_id: str = "qwen4-35b-a3b", ctx: int = 0, layers: int = 0):
        self._lock = threading.RLock()
        self.started_at = _now()
        self.model_id = model_id
        self.ctx = int(ctx)
        self.layers = int(layers)
        self.engine_ready = False
        self.engine_error: str | None = None
        self.pending: dict[str, dict[str, Any]] = {}
        self.current: dict[str, Any] | None = None
        self.history: collections.deque[dict[str, Any]] = collections.deque(maxlen=30)
        self.logs: collections.deque[str] = collections.deque(maxlen=400)

    # -- engine lifecycle -------------------------------------------------

    def set_engine(self, ready: dict[str, Any], model_id: str | None = None,
                   ctx: int | None = None) -> None:
        with self._lock:
            self.engine_ready = True
            if isinstance(ready.get("ctx"), (int, float)):
                self.ctx = int(ready["ctx"])
            elif ctx is not None:
                self.ctx = int(ctx)
            if isinstance(ready.get("layers"), (int, float)):
                self.layers = int(ready["layers"])
            if model_id:
                self.model_id = model_id

    def set_engine_error(self, msg: str) -> None:
        with self._lock:
            self.engine_error = msg
            self.add_log(f"engine error: {msg}")

    def add_log(self, msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        with self._lock:
            self.logs.append(line)

    # -- request lifecycle ------------------------------------------------

    def request_begin(self, prep: Any) -> None:
        now = _now()
        rec: dict[str, Any] = {
            "chat_id": prep.chat_id,
            "created_wall": time.time(),
            "request_json": getattr(prep, "request_json", ""),
            "prompt_text": getattr(prep, "prompt_text", ""),
            "prompt_tokens": len(prep.prompt_ids),
            "model": prep.model,
            "params": {
                "max_tokens": prep.gen,
                "temperature": prep.temp,
                "top_p": prep.top_p,
                "top_k": prep.top_k,
                "seed": prep.seed,
                "stream": prep.stream,
                "stops": list(prep.stops),
            },
            "status": "queued",
            "queued_at": now,
            "request_start": None,
            "prefill_done": 0,
            "cached_tokens": 0,
            "cache_source": "none",
            "prefill_total": len(prep.prompt_ids),
            "prefill_elapsed": 0.0,
            "prefill_s": 0.0,
            "decode_start": None,
            "first_token_time": None,
            "last_token_time": None,
            "ttft": 0.0,
            "token_times": [],
            "generated": 0,
            "content": "",
            "finish_reason": "",
            "error": None,
            "end_time": None,
            "engine_elapsed": None,
        }
        with self._lock:
            self.pending[prep.chat_id] = rec

    def _rec_for(self, prep: Any) -> dict[str, Any] | None:
        cid = prep.chat_id
        if self.current is not None and self.current["chat_id"] == cid:
            return self.current
        return self.pending.get(cid)

    def engine_event(self, prep: Any, ev: dict[str, Any]) -> None:
        name = ev.get("event")
        now = _now()
        with self._lock:
            if name == "start":
                rec = self.pending.pop(prep.chat_id, None)
                if rec is None:
                    rec = self._rec_for(prep)
                if rec is None:
                    return
                self.current = rec
                rec["request_start"] = now
                rec["status"] = "prefill"
                pt = ev.get("prompt_tokens")
                if isinstance(pt, (int, float)):
                    rec["prefill_total"] = int(pt)
                    rec["prompt_tokens"] = int(pt)
                gt = ev.get("gen")
                if isinstance(gt, (int, float)):
                    rec["params"]["max_tokens"] = int(gt)
                ct = ev.get("cached_tokens")
                if isinstance(ct, (int, float)):
                    rec["cached_tokens"] = int(ct)
                    rec["prefill_done"] = int(ct)
                cs = ev.get("cache_source")
                if isinstance(cs, str) and cs:
                    rec["cache_source"] = cs
                return
            rec = self._rec_for(prep)
            if rec is None:
                return
            if name == "prefill":
                d = ev.get("done")
                t = ev.get("total")
                e = ev.get("elapsed")
                if isinstance(d, (int, float)):
                    rec["prefill_done"] = int(d)
                if isinstance(t, (int, float)):
                    rec["prefill_total"] = int(t)
                if isinstance(e, (int, float)):
                    rec["prefill_elapsed"] = float(e)
                if rec["status"] in ("queued", "done"):
                    rec["status"] = "prefill"
                if rec["request_start"] is None:
                    rec["request_start"] = now
            elif name == "prefill_done":
                e = ev.get("elapsed")
                if isinstance(e, (int, float)):
                    rec["prefill_s"] = float(e)
                    rec["prefill_elapsed"] = float(e)
                rec["prefill_done"] = rec["prefill_total"]
                if rec["status"] not in ("done", "error", "cancel"):
                    rec["status"] = "decode"
                if rec["decode_start"] is None:
                    rec["decode_start"] = now
            elif name == "done":
                e = ev.get("elapsed")
                if isinstance(e, (int, float)):
                    rec["engine_elapsed"] = float(e)

    def add_token(self, prep: Any, tok: int, text: str) -> None:
        now = _now()
        with self._lock:
            rec = self._rec_for(prep)
            if rec is None:
                return
            if rec["first_token_time"] is None:
                rec["first_token_time"] = now
                start = rec["request_start"] if rec["request_start"] is not None else rec["queued_at"]
                rec["ttft"] = max(0.0, now - start)
            if rec["decode_start"] is None:
                rec["decode_start"] = now
            rec["last_token_time"] = now
            rec["token_times"].append(now)
            rec["generated"] += 1
            rec["content"] += text
            rec["status"] = "decode"

    def _finish_record(self, rec: dict[str, Any], status: str, finish: str,
                       content: str | None, prompt_tokens: int,
                       completion_tokens: int, error: str | None = None) -> None:
        now = _now()
        rec["end_time"] = now
        rec["status"] = status
        rec["finish_reason"] = finish
        rec["error"] = error
        if content is not None:
            rec["content"] = content
        rec["prompt_tokens"] = prompt_tokens
        rec["generated"] = completion_tokens
        start = rec["request_start"] or rec["queued_at"]
        total_s = max(0.0, now - start)
        times = rec["token_times"]
        decode_tps = 0.0
        if len(times) >= 2 and times[-1] > times[0]:
            decode_tps = (len(times) - 1) / (times[-1] - times[0])
        elif completion_tokens > 0 and rec["decode_start"] is not None:
            dt = now - rec["decode_start"]
            if dt > 0:
                decode_tps = completion_tokens / dt
        summary = {
            "wall": time.strftime("%H:%M:%S", time.localtime(rec["created_wall"])),
            "chat_id": rec["chat_id"],
            "prompt_tokens": prompt_tokens,
            "cached_tokens": int(rec.get("cached_tokens") or 0),
            "cache_source": rec.get("cache_source") or "none",
            "completion_tokens": completion_tokens,
            "finish_reason": finish,
            "prefill_s": rec.get("prefill_s") or (rec.get("prefill_elapsed") or 0.0),
            "ttft_s": rec.get("ttft") or 0.0,
            "decode_tps": decode_tps,
            "total_s": total_s,
            "max_tokens": rec["params"]["max_tokens"],
            "error": error,
        }
        self.history.append(summary)
        self.add_log(
            f"{rec['chat_id']}: {prompt_tokens}p "
            f"(cache={summary['cached_tokens']}/{summary['cache_source']}) -> "
            f"{completion_tokens}g {finish} prefill={summary['prefill_s']:.2f}s "
            f"decode={decode_tps:.2f} tok/s total={total_s:.2f}s"
            + (f" error={error}" if error else "")
        )

    def request_end(self, prep: Any, content: str, finish_reason: str,
                    prompt_tokens: int, completion_tokens: int) -> None:
        with self._lock:
            rec = self._rec_for(prep)
            if rec is None:
                return
            self.pending.pop(prep.chat_id, None)
            self._finish_record(rec, "done", finish_reason, content,
                                prompt_tokens, completion_tokens)

    def request_fail(self, prep: Any, msg: str) -> None:
        with self._lock:
            rec = self.pending.pop(prep.chat_id, None)
            if rec is None:
                rec = self._rec_for(prep)
            if rec is None:
                return
            status = "cancel" if "disconnect" in msg.lower() or "cancel" in msg.lower() else "error"
            self._finish_record(rec, status, "cancel" if status == "cancel" else "error",
                                None, rec.get("prompt_tokens", 0), rec.get("generated", 0),
                                error=msg)

    def clear_history(self) -> None:
        with self._lock:
            self.history.clear()

    def clear_logs(self) -> None:
        with self._lock:
            self.logs.clear()

    # -- snapshot for the TUI --------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        now = _now()
        with self._lock:
            current = None
            if self.current is not None:
                c = self.current
                current = dict(c)
                current["params"] = dict(c["params"])
                current["token_times"] = list(c["token_times"])
            return {
                "now": now,
                "started_at": self.started_at,
                "model_id": self.model_id,
                "ctx": self.ctx,
                "layers": self.layers,
                "engine_ready": self.engine_ready,
                "engine_error": self.engine_error,
                "pending": len(self.pending),
                "current": current,
                "history": list(self.history),
                "logs": list(self.logs),
            }


def decode_stats(rec: dict[str, Any], now: float) -> dict[str, float]:
    """Derive decode rates for display; never raises on partial records."""
    times = rec.get("token_times") or []
    generated = len(times)
    last_t = times[-1] if times else now
    dstart = rec.get("decode_start") or rec.get("first_token_time") or last_t
    elapsed = max(0.0, last_t - (rec.get("decode_start") or last_t))
    if rec.get("status") == "decode":
        elapsed = max(0.0, now - (rec.get("decode_start") or now))
    avg = generated / elapsed if generated > 0 and elapsed > 1e-9 else 0.0
    window = 0.0
    if len(times) >= 2:
        win = times[-16:]
        dt = win[-1] - win[0]
        if dt > 1e-9:
            window = (len(win) - 1) / dt
    return {"avg_tps": avg, "window_tps": window, "decode_elapsed": elapsed}


__all__ = ["Monitor", "decode_stats"]
