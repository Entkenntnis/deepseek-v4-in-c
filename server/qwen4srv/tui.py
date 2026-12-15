# SPDX-License-Identifier: Apache-2.0
"""Live curses dashboard for the Qwen4 server (stdlib only)."""

from __future__ import annotations

import curses
import textwrap
import threading
import time
from typing import Any

from .monitor import Monitor, decode_stats


def _fmt_duration(sec: float) -> str:
    sec = max(0, int(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _wrap(text: str, width: int) -> list[str]:
    if width <= 1:
        return [""]
    out: list[str] = []
    for raw in (text or "").splitlines() or [""]:
        raw = raw.replace("\t", "    ")
        if raw == "":
            out.append("")
        elif len(raw) <= width:
            out.append(raw)
        else:
            parts = textwrap.wrap(raw, width=width, replace_whitespace=False,
                                  drop_whitespace=False, break_long_words=True,
                                  break_on_hyphens=False)
            out.extend(parts or [""])
    return out or [""]


class ServerTUI:
    def __init__(self, monitor: Monitor, address: str):
        self.monitor = monitor
        self.address = address
        self._stop = threading.Event()
        self.raw_mode = False
        self.prompt_scroll = 0
        self.output_auto = True
        self.output_scroll = 0
        self.last_chat_id: str | None = None
        self.last_snapshot: dict[str, Any] | None = None
        self.prompt_lines: list[str] = []
        self.output_lines: list[str] = []
        self._pairs: dict[str, int] = {}

    def stop(self) -> None:
        self._stop.set()

    # -- curses setup -----------------------------------------------------

    def _init_colors(self) -> None:
        self._pairs = {
            "default": 0,
            "header": curses.A_BOLD,
            "section": curses.A_BOLD,
            "dim": curses.A_DIM,
            "ok": 0,
            "err": curses.A_BOLD,
            "prefill": 0,
            "decode": 0,
            "active": curses.A_BOLD,
        }
        if not curses.has_colors():
            return
        try:
            curses.start_color()
            curses.use_default_colors()
            specs = {
                "header": (curses.COLOR_WHITE, curses.COLOR_BLUE),
                "section": (curses.COLOR_BLUE, -1),
                "ok": (curses.COLOR_GREEN, -1),
                "err": (curses.COLOR_RED, -1),
                "prefill": (curses.COLOR_CYAN, -1),
                "decode": (curses.COLOR_GREEN, -1),
                "active": (curses.COLOR_MAGENTA, -1),
            }
            for i, (name, (fg, bg)) in enumerate(specs.items(), start=1):
                curses.init_pair(i, fg, bg)
                attr = curses.color_pair(i)
                if name in ("header", "section", "err", "active"):
                    attr |= curses.A_BOLD
                self._pairs[name] = attr
            if curses.COLORS >= 256:
                # muted grey for secondary text
                try:
                    curses.init_pair(30, 240, -1)
                    self._pairs["dim"] = curses.color_pair(30)
                except curses.error:
                    pass
        except curses.error:
            pass

    def _attr(self, name: str) -> int:
        return self._pairs.get(name, 0)

    @staticmethod
    def _add(scr: "curses.window", row: int, col: int, text: str, width: int,
             attr: int = 0) -> None:
        if width <= 0 or row < 0 or col < 0:
            return
        try:
            scr.addnstr(row, col, text, width, attr)
        except curses.error:
            pass

    def _line(self, scr: "curses.window", row: int, width: int, text: str,
              attr: int = 0) -> None:
        self._add(scr, row, 0, text.ljust(max(0, width - 1)), width - 1, attr)

    # -- drawing ----------------------------------------------------------

    def _draw_section(self, scr: "curses.window", top: int, height: int,
                      width: int, title: str, lines: list[str], scroll: int,
                      attr: int, show_window: bool = True) -> None:
        if height <= 0:
            return
        head = title
        if show_window and len(lines) > max(0, height - 1):
            rows = max(0, height - 1)
            first = min(scroll, max(0, len(lines) - rows)) + 1
            last = min(len(lines), first + rows - 1)
            head = f"{title}  [{first}-{last}/{len(lines)}]"
        self._line(scr, top, width, head, self._attr("section"))
        for i in range(1, height):
            if top + i >= scr.getmaxyx()[0] - 1:
                break
            idx = scroll + i - 1
            text = lines[idx] if 0 <= idx < len(lines) else ""
            self._line(scr, top + i, width, " " + text, attr)

    def _build_prompt(self, snap: dict[str, Any], width: int):
        rec = snap.get("current")
        if rec is None:
            return ["Warte auf einen Request..."], 0
        text = rec.get("request_json", "") if self.raw_mode else rec.get("prompt_text", "")
        mode = "Raw JSON" if self.raw_mode else "Rendered Prompt"
        head = (f"Prompt ({mode})  id={rec['chat_id'][-12:]}  "
                f"{rec['prompt_tokens']} Tokens  [t]")
        lines = [head] + _wrap(text, max(8, width - 2))
        return lines, 1

    def _render(self, scr: "curses.window") -> None:
        h, w = scr.getmaxyx()
        scr.erase()
        snap = self.monitor.snapshot()
        self.last_snapshot = snap
        rec = snap.get("current")
        now = snap["now"]

        # Reset scroll positions when a new request becomes current.
        if rec is not None and rec["chat_id"] != self.last_chat_id:
            self.last_chat_id = rec["chat_id"]
            self.prompt_scroll = 0
            self.output_scroll = 0
            self.output_auto = True

        # -- header -------------------------------------------------------
        engine_state = "engine ready" if snap["engine_ready"] else "engine starting"
        if snap["engine_error"]:
            engine_state = f"engine error: {snap['engine_error']}"
        head = (f" Qwen4 Server | {self.address} | {snap['model_id']} | "
                f"ctx {snap['ctx']} | {snap['layers']} layers | {engine_state}")
        self._line(scr, 0, w, head, self._attr("header"))

        # -- status -------------------------------------------------------
        if rec is None:
            status = "idle"
            status_attr = self._attr("dim")
        else:
            status = rec.get("status", "idle")
            if status == "done":
                status = "done"
                status_attr = self._attr("ok")
            elif status in ("error", "cancel"):
                status_attr = self._attr("err")
            elif status in ("prefill", "decode"):
                status_attr = self._attr("active")
            else:
                status_attr = self._attr("dim")
        uptime = _fmt_duration(now - snap["started_at"])
        status_line = (f" Status: {status:<8}  Queue: {snap['pending']}  "
                       f"Uptime: {uptime}  Engine: {'up' if snap['engine_ready'] else 'down'}")
        self._line(scr, 1, w, status_line, status_attr)

        # -- footer -------------------------------------------------------
        footer = (" [q] quit  [t] Prompt/JSON  [r] reset history  [c] clear log  "
                  "[o] follow output  [up/down/pg] scroll prompt  [[/]] scroll output")
        self._line(scr, h - 1, w, footer, self._attr("dim"))

        avail = h - 3  # rows 2 .. h-2
        if avail < 12 or w < 40:
            # Tiny terminal: just a compact live summary.
            lines = []
            if rec:
                lines.append(f" {rec['chat_id'][-12:]}  {rec.get('status')}  "
                             f"{rec.get('prefill_done', 0)}/{rec.get('prefill_total', 0)} pre  "
                             f"{rec.get('generated', 0)} gen")
            logs = snap.get("logs") or []
            for line in logs[-(max(1, h - 5)):]:
                lines.append(line)
            for i, text in enumerate(lines[: max(0, h - 3)]):
                self._line(scr, 2 + i, w, text[: max(0, w - 1)])
            return

        progress_h = 5
        hist_h = 4 if avail >= 28 else 2
        log_h = 4 if avail >= 26 else 2
        rem = avail - progress_h - hist_h - log_h
        if rem < 6:
            hist_h = 2
            log_h = 2
            rem = avail - progress_h - hist_h - log_h
        prompt_h = max(3, int(rem * 0.5))
        output_h = max(2, rem - prompt_h)

        # -- prompt -------------------------------------------------------
        prompt_lines, prompt_offset = self._build_prompt(snap, w - 1)
        content_rows = max(0, prompt_h - 1)
        max_scroll = max(0, len(prompt_lines) - content_rows)
        self.prompt_scroll = max(0, min(self.prompt_scroll, max_scroll))
        self.prompt_lines = prompt_lines[prompt_offset:]
        self._draw_section(scr, 2, prompt_h, w, "Prompt", self.prompt_lines,
                           self.prompt_scroll, self._attr("default"))

        # -- progress -----------------------------------------------------
        ptop = 2 + prompt_h
        self._line(scr, ptop, w, " Fortschritt", self._attr("section"))
        if rec is None:
            self._line(scr, ptop + 1, w, "  kein aktiver Request", self._attr("dim"))
            self._line(scr, ptop + 2, w, "  Prefill -", self._attr("dim"))
            self._line(scr, ptop + 3, w, "  Decode  -", self._attr("dim"))
            self._line(scr, ptop + 4, w, "", self._attr("dim"))
        else:
            params = rec["params"]
            meta = (f"  id={rec['chat_id']}  model={rec['model']}  "
                    f"max_tokens={params['max_tokens']}  temp={params['temperature']:g}  "
                    f"top_p={params['top_p']:g}  top_k={params['top_k']}  "
                    f"stream={'yes' if params.get('stream') else 'no'}")
            self._line(scr, ptop + 1, w, meta, self._attr("dim"))

            total = int(rec.get("prefill_total") or 0)
            done = int(rec.get("prefill_done") or 0)
            if total > 0:
                done = min(done, total)
                cached_total = max(0, int(rec.get("cached_tokens") or 0))
                cached = min(cached_total, done)
                computed = max(0, done - cached)
                frac = done / total
                bar_w = max(8, min(30, w - 64))
                fill = int(round(frac * bar_w))
                bar = "#" * fill + "-" * (bar_w - fill)
                elapsed = float(rec.get("prefill_elapsed") or 0.0)
                if (elapsed <= 0.0 and rec.get("request_start") is not None
                        and rec.get("status") == "prefill"):
                    elapsed = max(0.0, now - rec["request_start"])
                rate = computed / elapsed if computed > 0 and elapsed > 1e-9 else 0.0
                finished = bool(rec.get("prefill_s")) or done >= total
                pre = f"  Prefill [{bar}] {done}/{total} ({frac*100:3.0f}%)  "
                if cached_total:
                    pre += f"cache {rec.get('cache_source', '?')}:{cached_total}  "
                if finished:
                    secs = float(rec.get("prefill_s") or elapsed)
                    final_computed = max(0, total - min(cached_total, total))
                    final_rate = (final_computed / secs
                                  if final_computed > 0 and secs > 1e-9 else 0.0)
                    pre += f"done in {secs:.2f}s  ({final_rate:.2f} tok/s)"
                else:
                    eta = (total - done) / rate if rate > 0 else 0.0
                    pre += f"{rate:.2f} tok/s  {elapsed:.1f}s  ETA {eta:.1f}s"
            else:
                pre = "  Prefill -"
            self._line(scr, ptop + 2, w, pre, self._attr("prefill"))

            st = decode_stats(rec, now)
            gen = int(rec.get("generated") or 0)
            dec = (f"  Decode {gen}/{params['max_tokens']} tok  "
                   f"avg {st['avg_tps']:.2f} tok/s  window {st['window_tps']:.2f} tok/s  "
                   f"TTFT {float(rec.get('ttft') or 0.0):.2f}s")
            self._line(scr, ptop + 3, w, dec, self._attr("decode"))

            start = rec.get("request_start") or rec.get("queued_at") or now
            end = rec.get("end_time") or now
            extra = (f"  status={rec.get('status')}  finish={rec.get('finish_reason') or '-'}  "
                     f"elapsed={max(0.0, end - start):.1f}s  "
                     f"context={rec.get('prompt_tokens', 0)}+{gen}/{snap['ctx']}")
            self._line(scr, ptop + 4, w, extra,
                       self._attr("err" if rec.get("error") else "dim"))
            if rec.get("error"):
                self._line(scr, ptop + 4, w,
                           (extra + "  error=" + str(rec["error"]))[: max(0, w - 1)],
                           self._attr("err"))

        # -- output -------------------------------------------------------
        otop = ptop + progress_h
        if rec is None:
            out_lines = [""]
        else:
            out_lines = _wrap(rec.get("content", ""), max(8, w - 2)) or [""]
        self.output_lines = out_lines
        out_rows = max(0, output_h - 1)
        if self.output_auto:
            self.output_scroll = max(0, len(out_lines) - out_rows)
        else:
            self.output_scroll = max(0, min(self.output_scroll, max(0, len(out_lines) - out_rows)))
        title = f"Ausgabe  follow={'on' if self.output_auto else 'off'} [o]"
        self._draw_section(scr, otop, output_h, w, title, out_lines,
                           self.output_scroll, self._attr("default"), show_window=True)

        # -- history ------------------------------------------------------
        htop = otop + output_h
        hist_lines: list[str] = []
        for item in reversed(snap.get("history") or []):
            if item.get("error"):
                why = f"err={item['error']}"
            else:
                why = item["finish_reason"]
            hist_lines.append(
                f"{item['wall']}  {item['prompt_tokens']:>4}p -> {item['completion_tokens']:<4}g "
                f"{why:<6}  pre {item['prefill_s']:5.2f}s  ttft {item['ttft_s']:5.2f}s  "
                f"{item['decode_tps']:5.2f} tok/s  tot {item['total_s']:6.2f}s  "
                f"{item['chat_id'][-8:]}"
            )
        if not hist_lines:
            hist_lines = ["noch keine abgeschlossenen Requests"]
        self._draw_section(scr, htop, hist_h, w, "Letzte Requests", hist_lines,
                           0 if hist_h <= 1 else max(0, 0), self._attr("default"),
                           show_window=False)
        # show the newest entries at the top (we reversed); when pane is small
        # it naturally shows the most recent ones first.

        # -- log ----------------------------------------------------------
        ltop = htop + hist_h
        logs = list(snap.get("logs") or [])
        log_rows = max(0, log_h - 1)
        shown = logs[-log_rows:] if log_rows > 0 else []
        self._draw_section(scr, ltop, log_h, w, "Log", shown,
                           0, self._attr("dim"), show_window=False)

        try:
            scr.refresh()
        except curses.error:
            pass

    # -- main loop --------------------------------------------------------

    def run(self, stdscr: "curses.window") -> None:
        try:
            curses.curs_set(0)
        except curses.error:
            pass
        stdscr.keypad(True)
        stdscr.timeout(80)
        self._init_colors()
        while not self._stop.is_set():
            self._render(stdscr)
            try:
                ch = stdscr.get_wch()
            except curses.error:
                continue
            except KeyboardInterrupt:
                break
            if ch == curses.KEY_RESIZE:
                stdscr.erase()
                continue
            self._key(ch)
        return

    def _key(self, ch: Any) -> None:
        if isinstance(ch, str):
            if ch in ("q", "Q"):
                self._stop.set()
            elif ch in ("t", "T"):
                self.raw_mode = not self.raw_mode
                self.prompt_scroll = 0
            elif ch in ("o", "O"):
                self.output_auto = not self.output_auto
                if self.output_auto:
                    self.output_scroll = 0
            elif ch in ("r", "R"):
                self.monitor.clear_history()
                self.prompt_scroll = 0
                self.output_scroll = 0
            elif ch in ("c", "C"):
                self.monitor.clear_logs()
            elif ch == "[":
                self.output_auto = False
                self.output_scroll = max(0, self.output_scroll - 1)
            elif ch == "]":
                self.output_auto = False
                self.output_scroll += 1
            elif ch == curses.KEY_UP:
                pass
            elif ch in ("\x03",):
                self._stop.set()
        if ch == curses.KEY_UP:
            self.prompt_scroll = max(0, self.prompt_scroll - 1)
        elif ch == curses.KEY_DOWN:
            self.prompt_scroll += 1
        elif ch == curses.KEY_PPAGE:
            self.prompt_scroll = max(0, self.prompt_scroll - max(1, len(self.prompt_lines) // 2))
        elif ch == curses.KEY_NPAGE:
            self.prompt_scroll += max(1, len(self.prompt_lines) // 2)
        elif ch == curses.KEY_HOME:
            self.prompt_scroll = 0
        elif ch == curses.KEY_END:
            self.prompt_scroll = max(0, len(self.prompt_lines))


__all__ = ["ServerTUI"]
