# SPDX-License-Identifier: Apache-2.0
"""Stdlib-only Qwen4 byte-level BPE tokenizer.

Loads the HuggingFace ``tokenizer.json`` format (BPE model, byte-level
pre-tokenizer, added/special tokens) and reproduces the Qwen4 split regex
without relying on a regex engine that understands ``\\p{L}`` / ``\\p{M}`` /
``\\p{N}``.  Runtime dependencies are Python's standard library only.
"""

from __future__ import annotations

import codecs
import json
import unicodedata
from typing import Iterable


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte-to-unicode table used by the ByteLevel pre-tokenizer."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


_BYTE_ENCODER = _bytes_to_unicode()
_BYTE_DECODER = {v: k for k, v in _BYTE_ENCODER.items()}

# Unicode White_Space property.  Python's str.isspace() additionally treats
# U+001C..U+001F as whitespace, unlike Rust/Unicode regex \s.
_WHITESPACE_RANGES = (
    (0x0009, 0x000D),
    (0x0020, 0x0020),
    (0x0085, 0x0085),
    (0x00A0, 0x00A0),
    (0x1680, 0x1680),
    (0x2000, 0x200A),
    (0x2028, 0x2029),
    (0x202F, 0x202F),
    (0x205F, 0x205F),
    (0x3000, 0x3000),
)


def _is_space(ch: str) -> bool:
    cp = ord(ch)
    for lo, hi in _WHITESPACE_RANGES:
        if lo <= cp <= hi:
            return True
    return False


def _cat(ch: str) -> str:
    return unicodedata.category(ch)


def _is_letter(ch: str) -> bool:
    return _cat(ch)[0] == "L"


def _is_mark(ch: str) -> bool:
    return _cat(ch)[0] == "M"


def _is_number(ch: str) -> bool:
    return _cat(ch)[0] == "N"


def _is_letter_or_mark(ch: str) -> bool:
    c = _cat(ch)[0]
    return c == "L" or c == "M"


def _is_punct_piece_char(ch: str) -> bool:
    """[^\\s\\p{L}\\p{M}\\p{N}]"""
    c = _cat(ch)[0]
    return not (_is_space(ch) or c in ("L", "M", "N"))


def _contraction_length(text: str, i: int) -> int:
    """Length of (?i:'s|'t|'re|'ve|'m|'ll|'d) match at i, or 0."""
    if text[i] != "'":
        return 0
    n = len(text)

    def low(pos: int) -> str:
        if pos >= n:
            return ""
        ch = text[pos].lower()
        return ch if len(ch) == 1 else ""

    c1 = low(i + 1)
    if c1 in ("s", "t", "m", "d"):
        return 2
    c2 = low(i + 2)
    if c1 == "r" and c2 == "e":
        return 3
    if c1 == "v" and c2 == "e":
        return 3
    if c1 == "l" and c2 == "l":
        return 3
    return 0


def _split_qwen(text: str) -> list[str]:
    """Emulate the tokenizer.json Split pre-tokenizer regex.

    Pattern:
      (?i:'s|'t|'re|'ve|'m|'ll|'d)
      |[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+
      |\\p{N}
      | ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*
      |\\s*[\\r\\n]+
      |\\s+(?!\\S)
      |\\s+
    """
    pieces: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        start = i
        ch = text[i]

        # 1. English contractions.
        clen = _contraction_length(text, i)
        if clen:
            i += clen
            pieces.append(text[start:i])
            continue

        # 2. [^\r\n L N]?[L M]+
        if _is_letter_or_mark(ch):
            i += 1
            while i < n and _is_letter_or_mark(text[i]):
                i += 1
            pieces.append(text[start:i])
            continue
        if (
            ch not in ("\r", "\n")
            and not _is_letter(ch)
            and not _is_number(ch)
            and i + 1 < n
            and _is_letter_or_mark(text[i + 1])
        ):
            i += 2
            while i < n and _is_letter_or_mark(text[i]):
                i += 1
            pieces.append(text[start:i])
            continue

        # 3. \p{N}  (a single number character)
        if _is_number(ch):
            i += 1
            pieces.append(text[start:i])
            continue

        # 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        j = i
        if text[j] == " ":
            if j + 1 < n and _is_punct_piece_char(text[j + 1]):
                j += 1
        if j < n and _is_punct_piece_char(text[j]):
            j += 1
            while j < n and _is_punct_piece_char(text[j]):
                j += 1
            while j < n and text[j] in ("\r", "\n"):
                j += 1
            i = j
            pieces.append(text[start:i])
            continue

        # 5. \s*[\r\n]+
        if _is_space(ch):
            k = i
            while k < n and _is_space(text[k]):
                k += 1
            last_nl = -1
            for p in range(i, k):
                if text[p] in ("\r", "\n"):
                    last_nl = p
            if last_nl >= 0:
                i = last_nl + 1
                pieces.append(text[start:i])
                continue
            # 6. \s+(?!\S)
            if k == n:
                i = k
            elif k - i >= 2:
                i = k - 1
            else:
                # 7. \s+
                i = k
            pieces.append(text[start:i])
            continue

        # Fallback (should be unreachable because every character matches
        # one of the alternatives above).
        i += 1
        pieces.append(text[start:i])

    return pieces


class Tokenizer:
    """Byte-level BPE tokenizer loaded from a HF tokenizer.json."""

    def __init__(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.config_path = path
        model = data.get("model") or {}
        if model.get("type") != "BPE":
            raise ValueError(
                f"unsupported tokenizer model type: {model.get('type')!r}"
            )

        vocab: dict[str, int] = model.get("vocab") or {}
        self.vocab = vocab
        size = 0
        for tid in vocab.values():
            if tid + 1 > size:
                size = tid + 1

        added = data.get("added_tokens") or []
        self.added_tokens: list[dict] = added
        self.special_tokens: dict[str, int] = {}
        self.special_ids: set[int] = set()
        self.added_token_map: dict[int, str] = {}
        for item in added:
            content = item.get("content", "")
            tid = int(item.get("id", -1))
            if tid < 0:
                continue
            self.added_token_map[tid] = content
            if tid + 1 > size:
                size = tid + 1
            if item.get("special", False):
                self.special_tokens[content] = tid
                self.special_ids.add(tid)

        self.id_to_token: list[str | None] = [None] * size
        for tok, tid in vocab.items():
            if 0 <= tid < size:
                self.id_to_token[tid] = tok
        for tid, content in self.added_token_map.items():
            self.id_to_token[tid] = content

        # BPE merge ranks: pair of symbols -> rank (lower merges first).
        self.merge_ranks: dict[tuple[str, str], int] = {}
        merges = model.get("merges") or []
        for rank, merge in enumerate(merges):
            if isinstance(merge, str):
                parts = merge.split(" ")
                if len(parts) != 2:
                    continue
                a, b = parts
            elif isinstance(merge, (list, tuple)) and len(merge) == 2:
                a, b = str(merge[0]), str(merge[1])
            else:
                continue
            self.merge_ranks[(a, b)] = rank

        self.ignore_merges = bool(model.get("ignore_merges", False))
        self.unk_token = model.get("unk_token")
        self.unk_id = self.vocab.get(self.unk_token) if self.unk_token else None
        self.byte_fallback = bool(model.get("byte_fallback", False))

        # Matching added tokens: all content strings, longest match at each
        # position.  Special tokens are only matched if allow_special=True.
        entries: list[tuple[str, int, bool]] = []
        for item in added:
            content = item.get("content", "")
            tid = int(item.get("id", -1))
            if content and tid >= 0:
                entries.append((str(content), tid, bool(item.get("special", False))))
        entries.sort(key=lambda x: len(x[0]), reverse=True)
        self._added_entries = entries
        self._bpe_cache: dict[str, list[int]] = {}

        # Sanity: find a byte token for every byte for byte_fallback if ever
        # needed.  The Qwen vocabulary includes all 256 base byte symbols.
        self._byte_token_ids = {
            b: self.vocab.get(_BYTE_ENCODER[b])
            for b in range(256)
        }

    # -- encoding ---------------------------------------------------------

    def _encode_bytes_to_symbols(self, text: str) -> str:
        return "".join(_BYTE_ENCODER[b] for b in text.encode("utf-8"))

    def _bpe(self, piece: str) -> list[int]:
        mapped = self._encode_bytes_to_symbols(piece)
        if not mapped:
            return []
        cached = self._bpe_cache.get(mapped)
        if cached is not None:
            return cached

        if self.ignore_merges:
            direct = self.vocab.get(mapped)
            if direct is not None:
                ids = [direct]
                if len(self._bpe_cache) < 200000:
                    self._bpe_cache[mapped] = ids
                return ids

        symbols = list(mapped)
        if len(symbols) == 1:
            tid = self.vocab.get(symbols[0])
            if tid is None:
                tid = self.unk_id
            ids = [tid] if tid is not None else []
            self._bpe_cache[mapped] = ids
            return ids

        ranks = self.merge_ranks
        while len(symbols) > 1:
            best_rank: int | None = None
            best_pos = -1
            for pos in range(len(symbols) - 1):
                r = ranks.get((symbols[pos], symbols[pos + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pos = pos
            if best_pos < 0:
                break
            symbols[best_pos : best_pos + 2] = [
                symbols[best_pos] + symbols[best_pos + 1]
            ]

        ids: list[int] = []
        for sym in symbols:
            tid = self.vocab.get(sym)
            if tid is None:
                if self.byte_fallback:
                    raw = b"".join(
                        _BYTE_DECODER[c].to_bytes(1, "little")
                        for c in sym
                        if c in _BYTE_DECODER
                    )
                    if raw:
                        ids.extend(
                            x
                            for b in raw
                            if (x := self._byte_token_ids.get(b)) is not None
                        )
                        continue
                if self.unk_id is not None:
                    ids.append(self.unk_id)
            else:
                ids.append(tid)

        if len(self._bpe_cache) < 200000:
            self._bpe_cache[mapped] = ids
        return ids

    def _split_added(self, text: str, allow_special: bool) -> list[tuple[str, int | None]]:
        """Split text around added tokens.  Returns (text_or_empty, id_or_None)."""
        entries = self._added_entries
        if not entries or not text:
            return [(text, None)]
        out: list[tuple[str, int | None]] = []
        n = len(text)
        i = 0
        plain_start = 0
        while i < n:
            match = None
            for content, tid, is_special in entries:
                if is_special and not allow_special:
                    continue
                if text.startswith(content, i):
                    match = (content, tid)
                    break
            if match is not None:
                content, tid = match
                if plain_start < i:
                    out.append((text[plain_start:i], None))
                out.append(("", tid))
                i += len(content)
                plain_start = i
            else:
                i += 1
        if plain_start < n:
            out.append((text[plain_start:], None))
        return out

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        """Encode text into token ids.  Matches HF tokenizers BPE + ByteLevel."""
        if not text:
            return []
        ids: list[int] = []
        for chunk, added_id in self._split_added(text, allow_special):
            if added_id is not None:
                ids.append(added_id)
                continue
            if not chunk:
                continue
            for piece in _split_qwen(chunk):
                ids.extend(self._bpe(piece))
        return ids

    def encode_ordinary(self, text: str) -> list[int]:
        return self.encode(text, allow_special=False)

    # -- decoding ---------------------------------------------------------

    def _token_bytes(self, token_id: int, skip_special_tokens: bool) -> bytes:
        if self.added_token_map.get(token_id) is not None:
            if skip_special_tokens and token_id in self.special_ids:
                return b""
            return self.added_token_map[token_id].encode("utf-8")
        tok = self.id_to_token[token_id] if 0 <= token_id < len(self.id_to_token) else None
        if tok is None:
            return b""
        out = bytearray()
        for ch in tok:
            b = _BYTE_DECODER.get(ch)
            if b is not None:
                out.append(b)
            else:
                # Added/non-byte characters (should be rare in vocab).
                out.extend(ch.encode("utf-8"))
        return bytes(out)

    def token_to_bytes(self, token_id: int, skip_special_tokens: bool = False) -> bytes:
        return self._token_bytes(token_id, skip_special_tokens)

    def decode(self, token_ids: Iterable[int], skip_special_tokens: bool = False) -> str:
        raw = bytearray()
        for tid in token_ids:
            raw.extend(self._token_bytes(int(tid), skip_special_tokens))
        return bytes(raw).decode("utf-8", "replace")

    def detokenize(self, token_ids: Iterable[int], skip_special_tokens: bool = False) -> str:
        return self.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def incremental_detokenizer(
        self, skip_special_tokens: bool = False
    ) -> "IncrementalDetokenizer":
        return IncrementalDetokenizer(self, skip_special_tokens=skip_special_tokens)

    def token_id(self, content: str) -> int | None:
        if content in self.special_tokens:
            return self.special_tokens[content]
        return self.vocab.get(content)


class IncrementalDetokenizer:
    """Streaming UTF-8-aware detokenizer.

    Incomplete multi-byte UTF-8 sequences at the end of a token are buffered
    until the remaining bytes arrive; genuinely invalid bytes become U+FFFD
    only when decoded.
    """

    def __init__(self, tokenizer: Tokenizer, skip_special_tokens: bool = False):
        self.tokenizer = tokenizer
        self.skip_special_tokens = skip_special_tokens
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")

    def feed(self, token_id: int) -> str:
        raw = self.tokenizer.token_to_bytes(int(token_id), self.skip_special_tokens)
        if not raw:
            return ""
        return self._decoder.decode(raw, final=False)

    def finish(self) -> str:
        return self._decoder.decode(b"", final=True)

    # Friendly aliases.
    push = feed
    flush = finish


__all__ = ["Tokenizer", "IncrementalDetokenizer"]
