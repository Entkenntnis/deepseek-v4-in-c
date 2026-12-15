#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fixed prefill benchmark for the Qwen4 direct-GGUF engine.

Drives the C engine line protocol directly (no HTTP/server overhead) and uses
the stdlib-only tokenizer from server/qwen4srv for deterministic prompt ids.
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
        line = self._readline(timeout=120.0)
        if not line.startswith("ready"):
            err = self._stderr_tail()
            self.close()
            raise RuntimeError(f"engine did not become ready: {line!r} {err}")

    def _readline(self, timeout: float | None = None) -> str:
        assert self.proc.stdout is not None
        if timeout is None:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"engine exited unexpectedly ({self._stderr_tail()})")
            return line.strip()
        # The engine always answers promptly for ready/done; no separate
        # timeout thread is needed for normal operation, so fall back to a
        # blocking read after checking process liveness.
        return self._readline(None)

    def _stderr_tail(self) -> str:
        try:
            if self.proc.stderr is not None:
                if self.proc.poll() is not None:
                    return self.proc.stderr.read().strip()[-400:]
        except Exception:
            pass
        return ""

    def generate(self, tokens: list[int], gen: int = 0, temp: float = 0.0,
                 seed: int = 42) -> dict[str, Any]:
        assert self.proc.stdin is not None
        tok_arg = ",".join(str(int(t)) for t in tokens)
        cmd = f"generate tokens={tok_arg} gen={gen} temp={temp} eos=-1 seed={seed}\n"
        self.proc.stdin.write(cmd)
        self.proc.stdin.flush()

        prefill_s: float | None = None
        prefill_elapsed: float | None = None
        done_elapsed: float | None = None
        out_tokens: list[int] = []
        prompt_tokens = len(tokens)
        generated = 0
        while True:
            line = self._readline()
            if line.startswith("error "):
                raise RuntimeError(f"engine error: {line}")
            if line.startswith("prefill_done "):
                kv = _parse_kv(line)
                prefill_elapsed = float(kv.get("elapsed", "0"))
                prefill_s = prefill_elapsed
            elif line.startswith("token "):
                kv = _parse_kv(line)
                out_tokens.append(int(kv.get("id", "-1")))
            elif line.startswith("done "):
                kv = _parse_kv(line)
                prompt_tokens = int(kv.get("prompt_tokens", prompt_tokens))
                generated = int(kv.get("generated", len(out_tokens)))
                done_elapsed = float(kv.get("elapsed", "0"))
                break
        if prefill_s is None or done_elapsed is None:
            raise RuntimeError("engine response missing prefill_done/done events")
        decode_s = max(0.0, done_elapsed - prefill_elapsed)
        return {
            "prompt_tokens": prompt_tokens,
            "generated": generated,
            "prefill_s": prefill_s,
            "total_s": done_elapsed,
            "decode_s": decode_s,
            "tokens": out_tokens,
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


def _parse_kv(line: str) -> dict[str, str]:
    kv: dict[str, str] = {}
    parts = line.split()
    for part in parts[1:]:
        if "=" in part:
            k, v = part.split("=", 1)
            kv[k] = v
    return kv


def run_verify(args: argparse.Namespace, tokenizer: Tokenizer) -> int:
    prompt = tokenizer.encode("The capital of France is", allow_special=False)[:16]
    prompt = [int(x) for x in prompt]
    if not prompt:
        print("verify: empty prompt", file=sys.stderr)
        return 2
    gen = 4
    ref: list[int] | None = None
    ok = True
    for batch in args.batches:
        eng = Engine(args.engine, args.model, args.ctx, args.threads, batch)
        try:
            res = eng.generate(prompt, gen=gen, temp=0.0, seed=42)
        finally:
            eng.close()
        toks = res["tokens"]
        if ref is None:
            ref = toks
            print(f"verify batch={batch}: reference tokens={toks}")
            continue
        same = toks == ref
        ok = ok and same
        print(f"verify batch={batch}: tokens={toks} {'OK' if same else 'MISMATCH'}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", default=os.path.join(ROOT, "bin", "qwen4"))
    ap.add_argument("--model", default=os.path.expanduser("~/colibri-models/qwen4-35b"))
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=0,
                    help="OpenMP threads (0 = library default)")
    ap.add_argument("--lengths", type=parse_int_list, default=[1024],
                    help="comma-separated prompt token lengths (default: 1024)")
    ap.add_argument("--batches", type=parse_int_list, default=[1024],
                    help="comma-separated prefill batch sizes (default: 1024)")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--decode", type=int, default=0,
                    help="optional number of decode tokens to time after prefill")
    ap.add_argument("--json", dest="json_path", default=None,
                    help="write machine-readable results to this path")
    ap.add_argument("--verify", action="store_true",
                    help="check greedy tokens for batch=1 vs other batches")
    args = ap.parse_args()

    if args.repeats < 1:
        ap.error("--repeats must be >= 1")
    if args.warmup < 0:
        ap.error("--warmup must be >= 0")
    if args.decode < 0:
        ap.error("--decode must be >= 0")

    tok_path = os.path.join(args.model, "tokenizer.json")
    if not os.path.isfile(tok_path):
        ap.error(f"tokenizer not found: {tok_path}")
    tokenizer = Tokenizer(tok_path)

    max_len = max(args.lengths)
    need_ctx = max_len + args.decode + 8
    if args.ctx < need_ctx:
        print(f"note: raising ctx from {args.ctx} to {need_ctx}", file=sys.stderr)
        args.ctx = need_ctx

    if args.verify:
        rc = run_verify(args, tokenizer)
        if rc != 0:
            return rc

    prompts = {length: build_prompt_ids(tokenizer, length) for length in args.lengths}
    raw_results: list[dict[str, Any]] = []

    for batch in args.batches:
        eng = Engine(args.engine, args.model, args.ctx, args.threads, batch)
        try:
            for length in args.lengths:
                tokens = prompts[length]
                for _ in range(args.warmup):
                    eng.generate(tokens, gen=args.decode, temp=0.0, seed=42)
                samples = []
                dec_samples = []
                for rep in range(args.repeats):
                    res = eng.generate(tokens, gen=args.decode, temp=0.0, seed=42)
                    samples.append(res["prefill_s"])
                    # The first generated token comes straight from the prefill
                    # logits, so only (generated - 1) forwards happen in decode_s.
                    decode_steps = max(0, res["generated"] - 1)
                    if decode_steps > 0 and res["decode_s"] > 0:
                        dec_samples.append(decode_steps / res["decode_s"])
                mean_s = statistics.fmean(samples)
                row = {
                    "batch": batch,
                    "length": length,
                    "effective_batch": min(batch, length),
                    "repeats": args.repeats,
                    "prefill_s": mean_s,
                    "prefill_samples_s": samples,
                    "prefill_tok_s": length / mean_s if mean_s > 0 else 0.0,
                    "prefill_min_s": min(samples),
                    "decode_tok_s": statistics.fmean(dec_samples) if dec_samples else None,
                }
                raw_results.append(row)
                print(
                    f"batch={batch:4d} len={length:5d} "
                    f"prefill={mean_s:8.3f}s  {row['prefill_tok_s']:8.2f} tok/s"
                    + (f"  decode={row['decode_tok_s']:7.2f} tok/s" if row["decode_tok_s"] else ""),
                    flush=True,
                )
        finally:
            eng.close()

    # Add speedups against batch=1 (or the smallest batch in this run).
    ref_batch = 1 if any(r["batch"] == 1 for r in raw_results) else min(r["batch"] for r in raw_results)
    ref_by_len = {r["length"]: r["prefill_s"] for r in raw_results if r["batch"] == ref_batch}
    print()
    print(f"{'batch':>6} {'len':>6} {'prefill_s':>10} {'tok/s':>9} {'speedup':>8}")
    for r in raw_results:
        base = ref_by_len.get(r["length"])
        sp = base / r["prefill_s"] if base and r["prefill_s"] > 0 else 0.0
        r["speedup_vs_batch_ref"] = sp
        r["ref_batch"] = ref_batch
        print(f"{r['batch']:6d} {r['length']:6d} {r['prefill_s']:10.3f} "
              f"{r['prefill_tok_s']:9.2f} {sp:8.2f}x")
        if r.get("decode_tok_s"):
            print(f"       decode: {r['decode_tok_s']:.2f} tok/s")

    if args.json_path:
        payload = {
            "engine": os.path.abspath(args.engine),
            "model": args.model,
            "ctx": args.ctx,
            "threads": args.threads,
            "decode": args.decode,
            "repeats": args.repeats,
            "warmup": args.warmup,
            "timestamp": time.time(),
            "results": raw_results,
        }
        with open(args.json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
