# SPDX-License-Identifier: Apache-2.0
"""Launcher for the minimal Qwen4 OpenAI-compatible server."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

from . import openai, serve
from .engine import Engine, EngineError
from .monitor import Monitor
from .tokenizer import Tokenizer
from .tui import ServerTUI


def _resolve_model_dir(arg: str) -> Path:
    path = Path(os.path.expanduser(arg))
    try:
        path = path.resolve()
    except OSError:
        pass
    if not path.is_dir():
        raise SystemExit(f"model directory not found: {path}")
    return path


def _resolve_gguf(model_dir: Path) -> Path | None:
    gguf_json = model_dir / "gguf.json"
    try:
        with open(gguf_json, "r", encoding="utf-8") as f:
            info = json.load(f)
        val = info.get("gguf") if isinstance(info, dict) else None
        if isinstance(val, str) and val:
            p = Path(os.path.expanduser(val))
            if not p.is_absolute():
                p = model_dir / p
            if p.exists():
                return p
    except (OSError, ValueError, json.JSONDecodeError):
        pass
    candidates = sorted(model_dir.rglob("*.gguf"))
    return candidates[0] if candidates else None


def _acquire_lock(lock_file: str | None):
    if not lock_file:
        return None
    import fcntl

    path = os.path.expanduser(lock_file)
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    handle = open(path, "a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise SystemExit(f"lock file is already held: {path}")
    handle.seek(0)
    handle.truncate()
    handle.write(f"{os.getpid()}\n")
    handle.flush()
    return handle


def build_parser() -> argparse.ArgumentParser:
    repo_root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(
        prog="qwen4_server",
        description="Minimal OpenAI-compatible server for Qwen4 (C engine).",
    )
    p.add_argument(
        "--model",
        default="~/colibri-models/qwen4-35b",
        help="model directory containing tokenizer.json/config/GGUF (default: ~/colibri-models/qwen4-35b)",
    )
    p.add_argument("--host", default="127.0.0.1", help="HTTP bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8080, help="HTTP bind port (default: 8080)")
    p.add_argument("--ctx", type=int, default=65536, help="context window passed to engine (default: 65536)")
    p.add_argument(
        "--engine",
        default=str(repo_root / "bin" / "qwen4"),
        help="path to the qwen4 C engine binary (default: bin/qwen4 under repo root)",
    )
    p.add_argument(
        "--prefix-cache-dir",
        default=os.environ.get(
            "QWEN4_KV_DIR",
            str(Path.home() / ".cache" / "qwen4" / "kv"),
        ),
        help="prefix snapshot directory (default: $QWEN4_KV_DIR or ~/.cache/qwen4/kv)",
    )
    p.add_argument(
        "--prefix-cache-slots",
        type=int,
        default=3,
        help="number of persistent system/tools prefix slots (default: 3)",
    )
    p.add_argument("--lock-file", default=None, help="optional exclusive lock file path")
    p.add_argument("--no-tui", action="store_true",
                   help="disable the terminal monitor (plain stderr logging)")
    return p


def _use_tui(args) -> bool:
    if args.no_tui:
        return False
    if os.environ.get("QWEN4_TUI", "1") in ("0", "false", "no", "off"):
        return False
    try:
        return sys.stdout.isatty() and sys.stdin.isatty()
    except Exception:
        return False


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    model_dir = _resolve_model_dir(args.model)
    gguf_path = _resolve_gguf(model_dir)
    tokenizer_path = model_dir / "tokenizer.json"
    if not tokenizer_path.is_file():
        print(f"tokenizer.json not found in {model_dir}", file=sys.stderr)
        return 2

    engine_path = Path(os.path.expanduser(args.engine))
    if not engine_path.is_absolute():
        engine_path = Path.cwd() / engine_path
    engine_path = engine_path.resolve()

    use_tui = _use_tui(args)
    model_id = os.environ.get("QWEN4_MODEL_ID") or "qwen4-35b-a3b"
    monitor = Monitor(model_id=model_id, ctx=int(args.ctx)) if use_tui else None
    lock_handle = _acquire_lock(args.lock_file)
    cache_dir = os.path.abspath(os.path.expanduser(args.prefix_cache_dir))
    engine_extra_args: list[str] = []
    if cache_dir:
        engine_extra_args.extend([
            "--prefix-cache-dir", cache_dir,
            "--prefix-cache-slots", str(max(1, int(args.prefix_cache_slots))),
        ])
    engine = Engine(
        str(engine_path),
        str(model_dir),
        int(args.ctx),
        extra_args=engine_extra_args,
        stderr_callback=(monitor.add_log if monitor is not None else None),
    )

    httpd = None
    tui = None
    httpd_thread = None
    stop_once = threading.Event()

    def handle_signal(signum, frame):  # noqa: ARG001
        if not stop_once.is_set():
            stop_once.set()
            if tui is not None:
                tui.stop()
            if httpd is not None:
                threading.Thread(target=httpd.shutdown, daemon=True).start()
        elif httpd is None:
            raise KeyboardInterrupt

    old_int = signal.signal(signal.SIGINT, handle_signal)
    old_term = signal.signal(signal.SIGTERM, handle_signal)

    try:
        tokenizer = Tokenizer(str(tokenizer_path))
        eos_ids = openai.load_eos_ids(str(model_dir))
        try:
            ready = engine.start()
        except EngineError as exc:
            print(f"engine failed to start: {exc}", file=sys.stderr)
            if monitor is not None:
                monitor.set_engine_error(str(exc))
            return 1

        if monitor is not None:
            monitor.set_engine(ready, model_id=model_id,
                               ctx=int(engine.ready_ctx or args.ctx))
            monitor.add_log(f"listening on http://{args.host}:{args.port}")
            if gguf_path is not None:
                monitor.add_log(f"model dir: {model_dir} (main gguf: {gguf_path})")
            monitor.add_log(
                f"prefix cache: {cache_dir} ({max(1, int(args.prefix_cache_slots))} slots + RAM)")

        state = openai.ServerState(
            engine=engine,
            tokenizer=tokenizer,
            model_id=model_id,
            created=int(time.time()),
            eos_ids=eos_ids,
            ctx=engine.ready_ctx or int(args.ctx),
            monitor=monitor,
        )
        httpd = serve.create_server(args.host, int(args.port), state)

        if use_tui and monitor is not None:
            address = f"http://{args.host}:{args.port}"
            tui = ServerTUI(monitor, address)
            httpd_thread = threading.Thread(
                target=httpd.serve_forever,
                kwargs={"poll_interval": 0.2},
                name="qwen4-http",
                daemon=True,
            )
            httpd_thread.start()
            try:
                import curses
                import locale

                try:
                    locale.setlocale(locale.LC_ALL, "")
                except Exception:
                    pass

                curses.wrapper(lambda stdscr: tui.run(stdscr))
            except Exception as exc:  # noqa: BLE001
                monitor.add_log(f"TUI failed: {exc}")
                print(f"TUI failed: {exc}", file=sys.stderr)
            finally:
                stop_once.set()
                try:
                    httpd.shutdown()
                except Exception:
                    pass
                if httpd_thread is not None:
                    httpd_thread.join(timeout=2.0)
                try:
                    httpd.server_close()
                except Exception:
                    pass
            return 0

        print(
            f"qwen4 server listening on http://{args.host}:{args.port} "
            f"(model id: {state.model_id}, ctx: {state.ctx}, "
            f"layers: {engine.ready_layers})",
            flush=True,
        )
        if gguf_path is not None:
            print(f"model dir: {model_dir} (main gguf: {gguf_path})", flush=True)
        if cache_dir:
            print(
                f"prefix cache: {cache_dir} "
                f"({max(1, int(args.prefix_cache_slots))} slots + RAM)",
                flush=True,
            )
        try:
            httpd.serve_forever(poll_interval=0.2)
        except KeyboardInterrupt:
            pass
        finally:
            try:
                httpd.server_close()
            except Exception:
                pass
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        engine.close()
        if lock_handle is not None:
            try:
                lock_handle.close()
            except Exception:
                pass
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)


if __name__ == "__main__":
    raise SystemExit(main())
