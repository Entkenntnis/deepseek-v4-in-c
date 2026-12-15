#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Decode benchmark for the Qwen4 direct-GGUF engine.

Drives the C engine line protocol directly (no HTTP/server overhead) and measures
steady-state decode speed from the timestamps of `token` events.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "server"))
from qwen4srv.tokenizer import Tokenizer  # noqa: E402

FIXED_TEXT = (
    "The quick brown fox jumps over the lazy dog. "
    "In a quiet valley, a small engine reads model weights directly from disk "
    "and computes the next token one layer at a time. "
)


def parse_int_list(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        val = int(part)
        if val <= 0:
            raise argparse.ArgumentTypeError("all values must be positive integers")
        out.append(val)
    if not out:
        raise argparse.ArgumentTypeError("empty list")
    return out


def build_prompt_ids(tokenizer: Tokenizer, length: int) -> list[int]:
    base = tokenizer.encode(FIXED_TEXT, allow_special=False)
    if not base:
        raise RuntimeError("tokenizer produced an empty fixed prompt")
    reps = (length + len(base) - 1) // len(base)
    ids = (base * reps)[:length]
    return [int(x) for x in ids]


def _parse_kv(line: str) -> dict[str, str]:
    kv: dict[str, str] = {}
    for part in line.split()[1:]:
        if "=" in part:
            k, v = part.split("=", 1)
            kv[k] = v
    return kv


class Engine:
    """One engine subprocess configured for a fixed prefill batch size."""

    def __init__(self, engine: str, model: str, ctx: int, threads: int,
                 prefill_batch: int):
        cmd = [
            engine, "--model", model, "--ctx", str(ctx),
            "--threads", str(threads),
            "--prefill-batch", str(prefill_batch),
        ]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1,
            cwd=ROOT,
        )
        line = self._readline()
        if not line.startswith("ready"):
            err = self._stderr_tail()
            self.close()
            raise RuntimeError(f"engine did not become ready: {line!r} {err}")

    def _readline(self) -> str:
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"engine exited unexpectedly ({self._stderr_tail()})")
        return line.strip()

    def _stderr_tail(self) -> str:
        try:
            if self.proc.stderr is not None and self.proc.poll() is not None:
                return self.proc.stderr.read().strip()[-400:]
        except Exception:
            pass
        return ""

    def generate(self, tokens: list[int], gen: int, temp: float = 0.0,
                 seed: int = 42) -> dict[str, Any]:
        assert self.proc.stdin is not None
        tok_arg = ",".join(str(int(t)) for t in tokens)
        cmd = (f"generate tokens={tok_arg} gen={gen} temp={temp} "
               f"eos=-1 seed={seed}\n")
        t_send = time.monotonic()
        self.proc.stdin.write(cmd)
        self.proc.stdin.flush()

        prefill_s: float | None = None
        done_elapsed: float | None = None
        token_times: list[float] = []
        token_ids: list[int] = []
        while True:
            line = self._readline()
            now = time.monotonic()
            if line.startswith("error "):
                raise RuntimeError(f"engine error: {line}")
            if line.startswith("prefill_done "):
                kv = _parse_kv(line)
                prefill_s = float(kv.get("elapsed", "0"))
            elif line.startswith("token "):
                kv = _parse_kv(line)
                token_ids.append(int(kv.get("id", "-1")))
                token_times.append(now)
            elif line.startswith("done "):
                kv = _parse_kv(line)
                done_elapsed = float(kv.get("elapsed", "0"))
                break
        if prefill_s is None or done_elapsed is None:
            raise RuntimeError("engine response missing prefill_done/done events")

        decode_s_engine = max(0.0, done_elapsed - prefill_s)
        decode_steps = max(0, len(token_times) - 1)
        decode_s_wall = (token_times[-1] - token_times[0]
                         if decode_steps > 0 else 0.0)
        intervals = [token_times[i] - token_times[i - 1]
                     for i in range(1, len(token_times))]
        return {
            "prompt_tokens": len(tokens),
            "generated": len(token_ids),
            "prefill_s": prefill_s,
            "decode_s_engine": decode_s_engine,
            "decode_s_wall": decode_s_wall,
            "decode_tps_engine": (
                decode_steps / decode_s_engine if decode_s_engine > 0 else 0.0
            ),
            "decode_tps_wall": (
                decode_steps / decode_s_wall if decode_s_wall > 0 else 0.0
            ),
            "token_intervals_s": intervals,
            "total_wall_s": time.monotonic() - t_send,
            "tokens": token_ids,
        }

    def close(self) -> None:
        try:
            if self.proc.poll() is None and self.proc.stdin is not None:
                self.proc.stdin.write("quit\n")
                self.proc.stdin.flush()
        except Exception:
            pass
        try:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = int(round((len(ordered) - 1) * q))
    return ordered[max(0, min(len(ordered) - 1, idx))]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", default=os.path.join(ROOT, "bin", "qwen4"))
    ap.add_argument("--model", default=os.path.expanduser("~/colibri-models/qwen4-35b"))
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--threads", type=int, default=0,
                    help="OpenMP threads (0 = library default)")
    ap.add_argument("--prefill-batch", type=int, default=1024,
                    help="prefill batch size (default: 1024)")
    ap.add_argument("--prompt-lengths", type=parse_int_list,
                    default=[64],
                    help="comma-separated prompt token lengths (default: 64)")
    ap.add_argument("--decode-tokens", type=int, default=64,
                    help="number of tokens to generate per prefill (default: 64)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--json", dest="json_path", default=None,
                    help="write machine-readable results to this path")
    args = ap.parse_args()

    if args.decode_tokens < 2:
        ap.error("--decode-tokens must be >= 2")
    if args.repeats < 1:
        ap.error("--repeats must be >= 1")
    if args.warmup < 0:
        ap.error("--warmup must be >= 0")

    tok_path = os.path.join(args.model, "tokenizer.json")
    if not os.path.isfile(tok_path):
        ap.error(f"tokenizer not found: {tok_path}")
    tokenizer = Tokenizer(tok_path)

    max_len = max(args.prompt_lengths)
    need_ctx = max_len + args.decode_tokens + 8
    ctx = max(args.ctx, need_ctx)
    if ctx != args.ctx:
        print(f"note: raising ctx from {args.ctx} to {ctx}", file=sys.stderr)

    prompts = {length: build_prompt_ids(tokenizer, length)
               for length in args.prompt_lengths}
    rows: list[dict[str, Any]] = []

    eng = Engine(args.engine, args.model, ctx, args.threads,
                 args.prefill_batch)
    try:
        for length in args.prompt_lengths:
            tokens = prompts[length]
            for _ in range(args.warmup):
                eng.generate(tokens, gen=args.decode_tokens, temp=0.0, seed=42)
            samples = []
            for _ in range(args.repeats):
                res = eng.generate(tokens, gen=args.decode_tokens,
                                   temp=0.0, seed=42)
                samples.append(res)

            intervals = [x for r in samples for x in r["token_intervals_s"]]
            mean_prefill = statistics.fmean(r["prefill_s"] for r in samples)
            mean_decode_wall = statistics.fmean(r["decode_s_wall"] for r in samples)
            mean_decode_eng = statistics.fmean(r["decode_s_engine"] for r in samples)
            tps_wall = statistics.fmean(r["decode_tps_wall"] for r in samples)
            tps_eng = statistics.fmean(r["decode_tps_engine"] for r in samples)
            row = {
                "prompt_length": length,
                "decode_tokens": args.decode_tokens,
                "repeats": args.repeats,
                "warmup": args.warmup,
                "prefill_s": mean_prefill,
                "decode_s_wall": mean_decode_wall,
                "decode_s_engine": mean_decode_eng,
                "decode_tps_wall": tps_wall,
                "decode_tps_engine": tps_eng,
                "token_ms_median": statistics.median(intervals) * 1000.0 if intervals else 0.0,
                "token_ms_p10": _percentile(intervals, 0.10) * 1000.0,
                "token_ms_p90": _percentile(intervals, 0.90) * 1000.0,
                "samples": [
                    {
                        "prefill_s": r["prefill_s"],
                        "decode_s_wall": r["decode_s_wall"],
                        "decode_s_engine": r["decode_s_engine"],
                        "decode_tps_wall": r["decode_tps_wall"],
                        "decode_tps_engine": r["decode_tps_engine"],
                        "total_wall_s": r["total_wall_s"],
                    }
                    for r in samples
                ],
            }
            rows.append(row)
            print(
                f"len={length:5d} decode={args.decode_tokens:4d} "
                f"prefill={mean_prefill:7.3f}s  "
                f"decode={mean_decode_wall:7.3f}s  "
                f"{tps_wall:7.2f} tok/s wall  "
                f"{tps_eng:7.2f} tok/s engine  "
                f"med {row['token_ms_median']:7.2f} ms/tok "
                f"(p10 {row['token_ms_p10']:.2f}, p90 {row['token_ms_p90']:.2f})",
                flush=True,
            )
    finally:
        eng.close()

    if args.json_path:
        payload = {
            "engine": os.path.abspath(args.engine),
            "model": args.model,
            "ctx": ctx,
            "threads": args.threads,
            "prefill_batch": args.prefill_batch,
            "decode_tokens": args.decode_tokens,
            "repeats": args.repeats,
            "warmup": args.warmup,
            "timestamp": time.time(),
            "results": rows,
        }
        with open(args.json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
