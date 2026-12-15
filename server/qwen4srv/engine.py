# SPDX-License-Identifier: Apache-2.0
"""Subprocess manager for the C engine binary (bin/qwen4)."""

from __future__ import annotations

import collections
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable

from . import proto


class EngineError(RuntimeError):
    pass


class Engine:
    def __init__(
        self,
        engine_path: str,
        model_dir: str,
        ctx: int,
        extra_args: list[str] | None = None,
        stderr_callback: Callable[[str], Any] | None = None,
    ):
        self.engine_path = str(engine_path)
        self.model_dir = str(model_dir)
        self.ctx = int(ctx)
        self.extra_args = list(extra_args or [])
        self._stderr_callback = stderr_callback
        self.argv = [self.engine_path, "--model", self.model_dir, "--ctx", str(self.ctx)]
        self.argv.extend(self.extra_args)

        self._proc: subprocess.Popen[str] | None = None
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._closing = False
        self._dead = False
        self._dead_reason = ""

        self._ready_event = threading.Event()
        self._ready_info: dict[str, Any] = {}
        self._startup_error: str | None = None
        self._pong_event = threading.Event()
        self._gen_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self._generate_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=40)
        self._reader_done = threading.Event()

    # -- lifecycle --------------------------------------------------------

    def start(self, timeout: float | None = None) -> dict[str, Any]:
        if self._proc is not None:
            raise EngineError("engine already started")
        if not os.path.exists(self.engine_path):
            raise EngineError(f"engine binary not found: {self.engine_path}")
        try:
            self._proc = subprocess.Popen(
                self.argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except OSError as exc:
            raise EngineError(f"failed to start engine {self.engine_path}: {exc}") from exc
        self._stdout_thread = threading.Thread(
            target=self._reader_loop, name="qwen4-engine-stdout", daemon=True
        )
        self._stderr_thread = threading.Thread(
            target=self._stderr_loop, name="qwen4-engine-stderr", daemon=True
        )
        self._stdout_thread.start()
        self._stderr_thread.start()

        deadline = None if timeout is None else time.monotonic() + timeout
        while not self._ready_event.wait(0.2):
            if self._proc.poll() is not None and self._reader_done.is_set():
                break
            if deadline is not None and time.monotonic() >= deadline:
                self.close()
                raise EngineError("timed out waiting for engine ready event")
        if self._startup_error is not None:
            err = self._startup_error
            self.close()
            raise EngineError(err)
        if not self._ready_event.is_set():
            code = self._proc.poll()
            self.close()
            raise EngineError(f"engine exited before ready (status {code})")
        return dict(self._ready_info)

    # Alias requested by some callers.
    wait_ready = start

    def _stderr_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        try:
            for line in proc.stderr:
                line = line.rstrip("\n")
                if not line:
                    continue
                self._stderr_tail.append(line)
                if self._stderr_callback is not None:
                    try:
                        self._stderr_callback(f"[qwen4-engine] {line}")
                    except Exception:
                        pass
                else:
                    try:
                        print(f"[qwen4-engine] {line}", file=sys.stderr, flush=True)
                    except Exception:
                        pass
        except Exception:
            pass

    def _reader_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                ev = proto.parse_event(line)
                if ev is None:
                    continue
                self._dispatch(ev)
        except Exception as exc:
            self._dead_reason = f"engine reader failed: {exc}"
        finally:
            self._reader_done.set()
            if not self._closing:
                self._dead = True
                if not self._dead_reason:
                    self._dead_reason = "engine stdout closed"
                if not self._ready_event.is_set():
                    code = proc.poll()
                    self._startup_error = (
                        f"engine exited before ready (status {code})"
                        + self._stderr_suffix()
                    )
                    self._ready_event.set()
                self._gen_queue.put({"event": "__eof__", "message": self._dead_reason})
                self._pong_event.set()

    def _dispatch(self, ev: dict[str, Any]) -> None:
        name = ev.get("event")
        if name == "ready":
            self._ready_info = {
                "ctx": ev.get("ctx"),
                "layers": ev.get("layers"),
            }
            self._ready_event.set()
        elif name == "pong":
            self._pong_event.set()
        else:
            # start/token/done/error and anything else consumed by generate().
            self._gen_queue.put(ev)

    def _stderr_suffix(self) -> str:
        if not self._stderr_tail:
            return ""
        tail = "\n".join(list(self._stderr_tail)[-12:])
        return f"\n--- engine stderr ---\n{tail}"

    # -- properties -------------------------------------------------------

    @property
    def ready_info(self) -> dict[str, Any]:
        return dict(self._ready_info)

    @property
    def ready_ctx(self) -> int:
        val = self._ready_info.get("ctx")
        return int(val) if isinstance(val, (int, float)) else self.ctx

    @property
    def ready_layers(self) -> int:
        val = self._ready_info.get("layers")
        return int(val) if isinstance(val, (int, float)) else 0

    def is_alive(self) -> bool:
        return (
            self._proc is not None
            and self._proc.poll() is None
            and not self._dead
        )

    # -- commands ---------------------------------------------------------

    def _send_line(self, line: str) -> None:
        if self._closing:
            raise EngineError("engine is closing")
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise EngineError("engine not started")
        if proc.poll() is not None or self._dead:
            raise EngineError(
                f"engine is not running: {self._dead_reason or proc.poll()}"
            )
        try:
            with self._write_lock:
                proc.stdin.write(line + "\n")
                proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            raise EngineError(
                f"failed to write to engine: {exc}{self._stderr_suffix()}"
            ) from exc

    def ping(self, timeout: float = 5.0) -> bool:
        self._pong_event.clear()
        self._send_line("ping")
        if not self._pong_event.wait(timeout):
            if self._dead:
                raise EngineError(self._dead_reason or "engine died")
            return False
        if self._dead:
            raise EngineError(self._dead_reason or "engine died")
        return True

    def reset(self) -> None:
        # No explicit ack in the protocol; line ordering guarantees the engine
        # processes reset before the next generate command.
        self._send_line("reset")

    def cancel(self) -> None:
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        try:
            os.kill(proc.pid, signal.SIGUSR1)
        except ProcessLookupError:
            pass
        except OSError as exc:
            raise EngineError(f"failed to cancel engine: {exc}") from exc

    def generate(
        self,
        token_ids: list[int],
        gen: int,
        eos_ids: list[int] | int | None,
        temp: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 0,
        seed: int = -1,
        system_len: int = 0,
        on_token: Callable[[int], Any] | None = None,
        on_event: Callable[[dict[str, Any]], Any] | None = None,
    ) -> dict[str, Any]:
        """Run one synchronous generation, serialised by an internal lock.

        ``on_token`` is called for each ``token`` event with the token id.  If
        it returns ``False`` the engine is cancelled and further tokens are
        ignored; the done event is still consumed so the protocol stays in
        sync.
        """
        cmd = {
            "cmd": "generate",
            "tokens": token_ids,
            "gen": int(gen),
            "eos": eos_ids if eos_ids is not None else -1,
            "temp": float(temp),
            "top_p": float(top_p),
            "top_k": int(top_k),
            "seed": int(seed),
            "system_len": int(system_len),
        }
        line = proto.encode_command(cmd)

        with self._generate_lock:
            if self._closing:
                raise EngineError("engine is closing")
            if not self.is_alive():
                proc = self._proc
                status = proc.poll() if proc is not None else None
                raise EngineError(
                    f"engine is not running: {self._dead_reason or status}"
                    f"{self._stderr_suffix()}"
                )
            # Clear stale events that could remain from a previous crash/cancel.
            while True:
                try:
                    self._gen_queue.get_nowait()
                except queue.Empty:
                    break

            self._send_line(line)

            generated: list[int] = []
            prompt_tokens = 0
            cached_tokens = 0
            cache_source = "none"
            finish_reason = ""
            cancelled_by_callback = False
            callback_exc: BaseException | None = None
            done_event: dict[str, Any] | None = None

            while True:
                ev = self._gen_queue.get()
                name = ev.get("event")
                if on_event is not None and name != "__eof__":
                    try:
                        on_event(ev)
                    except Exception:
                        pass
                if name == "__eof__":
                    raise EngineError(
                        f"{ev.get('message') or 'engine exited'}"
                        f"{self._stderr_suffix()}"
                    )
                if name == "start":
                    pt = ev.get("prompt_tokens")
                    if isinstance(pt, (int, float)):
                        prompt_tokens = int(pt)
                    ct = ev.get("cached_tokens")
                    if isinstance(ct, (int, float)):
                        cached_tokens = int(ct)
                    cs = ev.get("cache_source")
                    if isinstance(cs, str) and cs:
                        cache_source = cs
                elif name == "token":
                    if callback_exc is not None or cancelled_by_callback:
                        continue
                    tok = ev.get("id")
                    if not isinstance(tok, int):
                        continue
                    generated.append(tok)
                    if on_token is not None:
                        try:
                            keep_going = on_token(tok)
                        except BaseException as exc:  # noqa: BLE001
                            callback_exc = exc
                            try:
                                self.cancel()
                            except EngineError:
                                pass
                            continue
                        if keep_going is False:
                            cancelled_by_callback = True
                            try:
                                self.cancel()
                            except EngineError:
                                pass
                elif name == "done":
                    done_event = ev
                    finish_reason = str(ev.get("reason", ""))
                    pt = ev.get("prompt_tokens")
                    if isinstance(pt, (int, float)) and pt:
                        prompt_tokens = int(pt)
                    break
                elif name == "error":
                    msg = str(ev.get("msg", "engine error"))
                    raise EngineError(msg)

            if callback_exc is not None:
                raise callback_exc

            generated_count = done_event.get("generated") if done_event else None
            return {
                "token_ids": generated,
                "generated": len(generated),
                "engine_generated": (
                    int(generated_count)
                    if isinstance(generated_count, (int, float))
                    else len(generated)
                ),
                "finish_reason": finish_reason or "stop",
                "reason": finish_reason,
                "prompt_tokens": prompt_tokens,
                "cached_tokens": cached_tokens,
                "cache_source": cache_source,
                "cancelled_by_callback": cancelled_by_callback,
            }

    def close(self) -> None:
        proc = self._proc
        if proc is None:
            return
        self._closing = True
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    with self._write_lock:
                        proc.stdin.write("quit\n")
                        proc.stdin.flush()
                except (BrokenPipeError, OSError, ValueError):
                    pass
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except (BrokenPipeError, OSError, ValueError):
                pass
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
        except Exception:
            try:
                if proc.poll() is None:
                    proc.kill()
            except Exception:
                pass
        self._dead = True
        for th in (self._stdout_thread, self._stderr_thread):
            if th is not None and th.is_alive():
                th.join(timeout=2.0)


__all__ = ["Engine", "EngineError"]
