#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Dummy OpenAI-compatible (v1) server for opencode.

Implements only what opencode's openai-compatible provider needs:
  GET  /v1/models
  GET  /v1/models/{id}
  POST /v1/chat/completions  (streaming SSE and non-streaming)
  GET  /health, /v1/health

Prints every request input to stdout and returns placeholder output.
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8000"))
MODEL_ID = os.environ.get("MODEL_ID", "qwen4-35b-a3b-colibri")
CREATED = int(time.time())
PLACEHOLDER = "This is a dummy response from the placeholder server."


def log_block(title, body):
    print(f"\n===== {title} =====", flush=True)
    if isinstance(body, (dict, list)):
        print(json.dumps(body, indent=2, ensure_ascii=False), flush=True)
    else:
        print(body, flush=True)
    print("=" * (len(title) + 14), flush=True)


def model_obj():
    return {
        "id": MODEL_ID,
        "object": "model",
        "created": CREATED,
        "owned_by": "local",
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        # Keep stdout for request dumps; silence default access log noise.
        pass

    def _send_json(self, status, payload):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_sse(self, chunks):
        parts = []
        for chunk in chunks:
            payload = chunk if isinstance(chunk, str) else json.dumps(chunk, ensure_ascii=False)
            parts.append(f"data: {payload}\n\n".encode("utf-8"))
        data = b"".join(parts)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        self.close_connection = True

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length > 0 else b""
        if not raw:
            return {}
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            log_block("BAD JSON BODY", raw.decode("utf-8", errors="replace"))
            raise ValueError(str(exc))

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/health", "/v1/health"):
            log_block("GET " + path, {"status": "ok"})
            self._send_json(200, {"status": "ok"})
            return
        if path == "/v1/models":
            log_block("GET /v1/models", {"path": path})
            self._send_json(200, {"object": "list", "data": [model_obj()]})
            return
        if path.startswith("/v1/models/"):
            requested = path[len("/v1/models/"):]
            log_block("GET " + path, {"path": path})
            if requested == MODEL_ID:
                self._send_json(200, model_obj())
            else:
                self._send_json(404, {"error": {
                    "message": f"model '{requested}' not found",
                    "type": "invalid_request_error",
                    "code": "model_not_found",
                }})
            return
        log_block("GET " + path, {"path": path})
        self._send_json(404, {"error": {
            "message": f"unknown path: {path}",
            "type": "invalid_request_error",
        }})

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path != "/v1/chat/completions":
            log_block("POST " + path, {"path": path})
            self._send_json(404, {"error": {
                "message": f"unknown path: {path}",
                "type": "invalid_request_error",
            }})
            return

        try:
            req = self._read_json()
        except ValueError as exc:
            self._send_json(400, {"error": {
                "message": f"invalid JSON: {exc}",
                "type": "invalid_request_error",
            }})
            return

        log_block("POST /v1/chat/completions", req)
        sys.stdout.flush()

        model = req.get("model", MODEL_ID)
        stream = bool(req.get("stream", False))
        max_tokens = req.get("max_tokens") or req.get("max_completion_tokens") or 16
        stream_options = req.get("stream_options") or {}
        include_usage = bool(stream_options.get("include_usage", False))

        content = PLACEHOLDER
        prompt_tokens = 1
        completion_tokens = max(1, min(len(content.split()), int(max_tokens)))
        total_tokens = prompt_tokens + completion_tokens
        finish = "stop"

        if not stream:
            self._send_json(200, {
                "id": "chatcmpl-dummy",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": finish,
                }],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                },
            })
            return

        created = int(time.time())
        base = {
            "id": "chatcmpl-dummy",
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
        }
        chunks = [
            dict(base, choices=[{
                "index": 0,
                "delta": {"role": "assistant", "content": ""},
                "finish_reason": None,
            }]),
            dict(base, choices=[{
                "index": 0,
                "delta": {"content": content},
                "finish_reason": None,
            }]),
            dict(base, choices=[{
                "index": 0,
                "delta": {},
                "finish_reason": finish,
            }]),
        ]
        if include_usage:
            chunks.append(dict(base, choices=[], usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            }))
        chunks.append("[DONE]")
        self._send_sse(chunks)


def main():
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"dummy v1 server listening on http://{HOST}:{PORT}/v1 "
          f"(model: {MODEL_ID})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
