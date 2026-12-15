# SPDX-License-Identifier: Apache-2.0
"""Threaded HTTP/1.1 OpenAI-compatible server (stdlib only)."""

from __future__ import annotations

import json
import os
import select
import socket
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from . import openai
from .engine import EngineError

_DEBUG_HTML_PATH = Path(__file__).with_name("debug.html")


class Qwen4HTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, handler_cls, state: openai.ServerState):
        self.state = state
        super().__init__(server_address, handler_cls)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # noqa: D401
        if os.environ.get("QWEN4_HTTP_LOG", "1") == "0":
            return
        line = "%s - - [%s] %s" % (
            self.address_string(), self.log_date_time_string(), fmt % args
        )
        monitor = getattr(self.server, "state", None)
        monitor = getattr(monitor, "monitor", None) if monitor is not None else None
        if monitor is not None:
            monitor.add_log(line)
        else:
            sys.stderr.write(line + "\n")

    @property
    def state(self) -> openai.ServerState:
        return self.server.state  # type: ignore[attr-defined]

    def _send_json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.close_connection = True

    def _send_error(self, status: int, message: str,
                    error_type: str = "invalid_request_error",
                    code: str | None = None) -> None:
        err: dict = {"message": message, "type": error_type}
        if code is not None:
            err["code"] = code
        self._send_json(status, {"error": err})

    def _path(self) -> str:
        return unquote(urlsplit(self.path).path)

    def _send_debug_page(self) -> None:
        try:
            data = _DEBUG_HTML_PATH.read_bytes()
        except OSError as exc:
            self._send_error(500, f"debug.html unavailable: {exc}",
                             error_type="server_error")
            return
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.close_connection = True

    # -- GET --------------------------------------------------------------

    def do_GET(self):
        path = self._path()
        if path == "/" or path == "/debug":
            self._send_debug_page()
            return
        if path in ("/health", "/v1/health"):
            self._send_json(200, {"status": "ok"})
            return
        if path == "/v1/models":
            self._send_json(
                200, {"object": "list", "data": [openai.model_object(self.state)]}
            )
            return
        if path.startswith("/v1/models/"):
            requested = path[len("/v1/models/"):]
            if requested == self.state.model_id:
                self._send_json(200, openai.model_object(self.state))
            else:
                self._send_error(
                    404,
                    f"model '{requested}' not found",
                    code="model_not_found",
                )
            return
        self._send_error(404, f"unknown path: {path}")

    # -- POST -------------------------------------------------------------

    def _read_body(self) -> bytes:
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            chunks: list[bytes] = []
            while True:
                line = self.rfile.readline()
                if not line:
                    break
                size_str = line.strip().split(b";", 1)[0]
                try:
                    size = int(size_str, 16)
                except ValueError as exc:
                    raise ValueError("invalid chunked encoding") from exc
                if size == 0:
                    # Consume trailing headers/blank line.
                    while True:
                        trailer = self.rfile.readline()
                        if trailer in (b"\r\n", b"\n", b""):
                            break
                    break
                chunks.append(self.rfile.read(size))
                self.rfile.read(2)  # CRLF
            return b"".join(chunks)

        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
        except ValueError as exc:
            raise ValueError("invalid Content-Length") from exc
        if length < 0:
            raise ValueError("invalid Content-Length")
        return self.rfile.read(length) if length > 0 else b""

    def do_POST(self):
        path = self._path()
        if path != "/v1/chat/completions":
            self._send_error(404, f"unknown path: {path}")
            return

        try:
            raw = self._read_body()
            body = json.loads(raw.decode("utf-8")) if raw else {}
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            self._send_error(400, f"invalid JSON: {exc}")
            return

        try:
            prep = openai.prepare_chat(self.state, body)
        except openai.OpenAIError as exc:
            self._send_json(exc.status, exc.payload())
            return

        if not prep.stream:
            try:
                payload = openai.generate_nonstream(self.state, prep)
            except openai.OpenAIError as exc:
                self._send_json(exc.status, exc.payload())
                return
            except EngineError as exc:
                self._send_error(500, str(exc), error_type="server_error")
                return
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                self._send_error(500, f"internal error: {exc}", error_type="server_error")
                return
            self._send_json(200, payload)
            return

        self._stream_chat(prep)

    # -- SSE streaming ----------------------------------------------------

    def _client_disconnected(self) -> bool:
        conn = self.connection
        if conn is None:
            return True
        try:
            r, _, _ = select.select([conn], [], [], 0)
            if not r:
                return False
            data = conn.recv(1, socket.MSG_PEEK)
            return data == b""
        except (BlockingIOError, InterruptedError):
            return False
        except (OSError, ValueError):
            return True

    def _stream_chat(self, prep: openai.PreparedChat) -> None:
        self.close_connection = True
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            try:
                self.state.engine.cancel()
            except Exception:
                pass
            return

        def emit(payload) -> None:
            if payload == "[DONE]":
                data = "data: [DONE]\n\n"
            else:
                data = "data: " + json.dumps(
                    payload, ensure_ascii=False, separators=(",", ":")
                ) + "\n\n"
            try:
                self.wfile.write(data.encode("utf-8"))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                try:
                    self.state.engine.cancel()
                except Exception:
                    pass
                raise openai.ClientDisconnected() from exc

        try:
            openai.generate_stream(
                self.state,
                prep,
                emit,
                is_disconnected=self._client_disconnected,
            )
        except openai.ClientDisconnected:
            self.close_connection = True
        except Exception as exc:  # noqa: BLE001
            if not isinstance(exc, EngineError):
                traceback.print_exc()
            try:
                emit({
                    "error": {
                        "message": str(exc),
                        "type": "server_error",
                    }
                })
                emit("[DONE]")
            except Exception:
                pass
            self.close_connection = True


def create_server(host: str, port: int, state: openai.ServerState) -> Qwen4HTTPServer:
    return Qwen4HTTPServer((host, port), Handler, state)


__all__ = ["Qwen4HTTPServer", "Handler", "create_server"]
