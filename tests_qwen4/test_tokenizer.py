#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Plain-Python tests for the stdlib Qwen4 tokenizer (no pytest needed).

Run:  python3 tests_qwen4/test_tokenizer.py
"""

import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "server"))

from qwen4srv.tokenizer import (  # noqa: E402
    IncrementalDetokenizer,
    Tokenizer,
    _BYTE_ENCODER,
)

MODEL_DIR = os.environ.get(
    "QWEN4_MODEL", os.path.expanduser("~/colibri-models/qwen4-35b")
)
TOKENIZER_JSON = os.path.join(MODEL_DIR, "tokenizer.json")


def main() -> int:
    if not os.path.isfile(TOKENIZER_JSON):
        print(f"SKIP: tokenizer.json not found at {TOKENIZER_JSON}")
        return 0

    t0 = time.time()
    tok = Tokenizer(TOKENIZER_JSON)
    load_time = time.time() - t0
    print(f"loaded tokenizer in {load_time:.3f}s")
    assert load_time < 10.0, f"tokenizer startup too slow: {load_time:.3f}s"

    # Special token ids required by the Qwen4 model.
    assert tok.encode("<|endoftext|>") == [248044]
    assert tok.encode("<|im_start|>") == [248045]
    assert tok.encode("<|im_end|>") == [248046]
    assert tok.encode("<|endoftext|><|im_start|><|im_end|>") == [
        248044,
        248045,
        248046,
    ]

    # Allow-special=False must not produce special token ids, but must still
    # round-trip the literal text.
    for special_text in ("<|im_end|>", "<|im_start|>", "<think>", "</think>"):
        ids = tok.encode(special_text, allow_special=False)
        assert not (set(ids) & tok.special_ids), (special_text, ids)
        assert tok.decode(ids) == special_text, (special_text, ids, tok.decode(ids))

    # English round-trip.
    en = "The capital of France is"
    en_ids = tok.encode(en)
    assert en_ids, en_ids
    assert tok.decode(en_ids) == en
    assert [tok.id_to_token[i] for i in en_ids] == [
        "The",
        "Ġcapital",
        "Ġof",
        "ĠFrance",
        "Ġis",
    ]

    # Multilingual / emoji / whitespace / contractions / code / combining marks.
    samples = [
        "Hello, world!",
        "<|im_start|>user\nHi<|im_end|>\n",
        "日本語のテスト",
        "中文测试：你好，世界！",
        "한국어 테스트",
        "Привет мир",
        "مرحبا بالعالم",
        "नमस्ते दुनिया",
        "café naïve résumé",
        "e\u0301 combining mark",
        "😀🚀👍🏽👨‍👩‍👧‍👦",
        "  hello",
        "   hello",
        "\n\n  leading and trailing  \t\n",
        "don't I'm we'll they've he'd",
        "def foo(x):\n    return x * 2  # comment\n",
        "\u00a0non-breaking space\u2003em space",
    ]
    for s in samples:
        ids = tok.encode(s)
        got = tok.decode(ids)
        assert got == s, f"round-trip failed: {s!r} -> {ids} -> {got!r}"

    # Every base byte token maps back to exactly one byte.
    for b in range(256):
        tid = tok.vocab[_BYTE_ENCODER[b]]
        assert tok.token_to_bytes(tid) == bytes([b]), (b, tid)

    # Incremental decoding: split a 4-byte emoji into individual byte tokens
    # and ensure no premature U+FFFD is emitted.
    emoji = "😀"
    byte_ids = [tok.vocab[_BYTE_ENCODER[b]] for b in emoji.encode("utf-8")]
    inc = IncrementalDetokenizer(tok)
    out = ""
    for i, tid in enumerate(byte_ids):
        piece = inc.feed(tid)
        assert "\ufffd" not in piece, f"premature replacement at byte {i}: {piece!r}"
        out += piece
    out += inc.finish()
    assert out == emoji, (out, emoji)

    # Incremental decoding across normal tokenization matches full decode.
    for s in samples:
        if s in ("<|im_start|>user\nHi<|im_end|>\n",):
            continue
        ids = tok.encode(s)
        inc = IncrementalDetokenizer(tok)
        streamed = "".join(inc.feed(i) for i in ids) + inc.finish()
        assert streamed == s, (s, streamed)

    # Special tokens decode literally when not skipped.
    assert tok.decode([248045, 248046]) == "<|im_start|><|im_end|>"
    assert tok.decode([248046], skip_special_tokens=True) == ""

    print(f"OK: {len(tok.vocab)} vocab, {len(tok.merge_ranks)} merges")
    print("tokenizer tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
