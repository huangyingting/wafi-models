"""Bounded, deterministic decode-first dual-view normalization for WaFi ML models.

Inspired by both our v1 error analysis (nearly half of missed attacks were URL-encoded)
and Harness's JEV security-control findings ("decode first, then score" — preventing
missed Base64/Hex/URL attacks AND eliminating ~36% FPR on benign encoded payloads).

Designed to be O(N), zero-regex-backtracking, and byte-exact mirrorable in ~40 lines
of pure Rust matching `wafi-semantic::decode`.
"""

from __future__ import annotations

import base64
import html
import re
import urllib.parse
from typing import Tuple


_SLOT_PREFIX_RE = re.compile(r"^(\[SLOT:[A-Z0-9_]+\]\s+\[METHOD:[A-Z]+\]\s+)")
_PIPE_PREFIX_RE = re.compile(r"^([A-Z0-9_]+\|[A-Z]+\|)")
_JSON_UESC_RE = re.compile(r"\\u00([2-7][0-9a-fA-F])")
_B64_CAND_RE = re.compile(r"(?<![A-Za-z0-9+/=_-])([A-Za-z0-9+/_-]{12,512}={0,2})(?![A-Za-z0-9+/=_-])")
_HEX_CAND_RE = re.compile(r"(?<![0-9a-fA-F])([0-9a-fA-F]{12,512})(?![0-9a-fA-F])")


def _decode_json_ascii_unicode(s: str) -> str:
    """Decode printable ASCII JSON `\\u00XX` escapes (e.g. `\\u007b\\u007b` -> `{{`)."""
    if "\\u00" not in s and "\\U00" not in s:
        return s
    return _JSON_UESC_RE.sub(lambda m: chr(int(m.group(1), 16)), s)


def split_model_prefix(text: str) -> Tuple[str, str]:
    """Split `[SLOT:...] [METHOD:...] ` (or `SLOT|METHOD|`) prefix from raw payload value."""
    m = _SLOT_PREFIX_RE.match(text)
    if m:
        return m.group(1), text[m.end() :]
    m2 = _PIPE_PREFIX_RE.match(text)
    if m2:
        return m2.group(1), text[m2.end() :]
    return "", text


def _is_meaningful_printable_ascii(raw: bytes) -> bool:
    if len(raw) < 5:
        return False
    printable = 0
    alpha = 0
    syntax = 0
    for b in raw:
        if (0x20 <= b <= 0x7E) or b in (0x09, 0x0A, 0x0D):
            printable += 1
            if (0x41 <= b <= 0x5A) or (0x61 <= b <= 0x7A):
                alpha += 1
            elif b in b"'\"<>(){}[];$=/\\|&`":
                syntax += 1
    return (printable / len(raw)) >= 0.90 and (alpha >= 2 or syntax >= 2)


def _try_decode_b64(token: str) -> str | None:
    if len(token) < 12 or len(token) > 512:
        return None
    # Skip pure hex tokens (handled by hex decoder) or plain lowercase words without mixed charset
    if all(c in "0123456789abcdefABCDEF" for c in token):
        return None
    if token.isalpha() and (token.islower() or token.isupper()):
        return None
    padded = token.replace("-", "+").replace("_", "/")
    rem = len(padded) % 4
    if rem == 1:
        return None
    if rem:
        padded += "=" * (4 - rem)
    try:
        raw = base64.b64decode(padded, validate=True)
    except Exception:
        return None
    if not _is_meaningful_printable_ascii(raw):
        return None
    decoded = raw.decode("ascii", errors="ignore").strip()
    if len(decoded) < 5 or decoded == token:
        return None
    return decoded[:384]


def _try_decode_hex(token: str) -> str | None:
    if len(token) < 12 or len(token) > 512 or (len(token) % 2) != 0:
        return None
    try:
        raw = bytes.fromhex(token)
    except Exception:
        return None
    if not _is_meaningful_printable_ascii(raw):
        return None
    decoded = raw.decode("ascii", errors="ignore").strip()
    return decoded[:384] if len(decoded) >= 5 else None


def normalize_payload_value(value: str, *, plus_as_space: bool = False, max_chars: int = 16384) -> str:
    """Apply bounded 2-pass URL + 1-pass HTML decoding and append dual-view B64/Hex views."""
    s = value[:max_chars]
    # Pass 1 & 2: bounded URL percent-decoding (handles single & double URL encoding)
    for _ in range(2):
        if "%" not in s and not (plus_as_space and "+" in s):
            break
        dec = urllib.parse.unquote_plus(s) if plus_as_space else urllib.parse.unquote(s)
        if dec == s:
            break
        s = dec
    # Bounded HTML entity decoding (&lt;, &#x3c;, &#60;, etc.)
    if "&" in s and ";" in s:
        s = html.unescape(s)
    # Bounded JSON ASCII Unicode escape decoding (\u007b -> {, \u003c -> <, etc.)
    s = _decode_json_ascii_unicode(s)

    # Dual-view inline Base64 / Hex decode (never drops raw text; appends decoded view so both
    # encoded attacks AND encoded benign phrases become transparent!)
    extras = []
    scan_slice = s[:4096]
    for m in _B64_CAND_RE.finditer(scan_slice):
        dec_b64 = _try_decode_b64(m.group(1))
        if dec_b64:
            extras.append(f"[B64:] {dec_b64}")
            if len(extras) >= 2:
                break
    if len(extras) < 2:
        for m in _HEX_CAND_RE.finditer(scan_slice):
            dec_hex = _try_decode_hex(m.group(1))
            if dec_hex:
                extras.append(f"[HEX:] {dec_hex}")
                if len(extras) >= 2:
                    break

    if extras:
        return f"{s} " + " ".join(extras)
    return s


def normalize_for_ml(model_input: str) -> str:
    """Normalize a formatted `[SLOT:...] [METHOD:...] <value>` model input deterministically."""
    prefix, val = split_model_prefix(model_input)
    plus_as_space = ("[SLOT:QUERY]" in prefix) or ("[SLOT:BODY_ARG]" in prefix) or prefix.startswith(("QUERY|", "BODY_ARG|"))
    norm = normalize_payload_value(val, plus_as_space=plus_as_space)
    return prefix + norm


def strip_inline_comments(text: str) -> str | None:
    """`un/**/ion` -> `un ion` and `/*!50000select*/` -> `select`; None when nothing changes.

    One linear scan. An unterminated comment is kept as text.
    """
    if "/*" not in text:
        return None
    out: list[str] = []
    pos = 0
    while (start := text.find("/*", pos)) != -1:
        end = text.find("*/", start + 2)
        if end == -1:
            break
        out.append(text[pos:start])
        inner = text[start + 2 : end]
        out.append(inner[1:].lstrip("0123456789") if inner.startswith("!") else " ")
        pos = end + 2
    return "".join(out) + text[pos:] if pos else None


def extract_decoded_views(model_input: str) -> list[str]:
    """Return `[normalized_main_view, *independent_decoded_subviews]`.

    Scoring each decoded Base64/Hex sub-view independently (and taking `max`) eliminates
    n-gram dilution where a long encoded wrapper drowns out a short decoded exploit,
    while keeping benign encoded strings clean (both raw and decoded views are benign).
    """
    prefix, val = split_model_prefix(model_input)
    plus_as_space = ("[SLOT:QUERY]" in prefix) or ("[SLOT:BODY_ARG]" in prefix) or prefix.startswith(("QUERY|", "BODY_ARG|"))
    s = val[:16384]
    for _ in range(2):
        if "%" not in s and not (plus_as_space and "+" in s):
            break
        dec = urllib.parse.unquote_plus(s) if plus_as_space else urllib.parse.unquote(s)
        if dec == s:
            break
        s = dec
    if "&" in s and ";" in s:
        s = html.unescape(s)
    s = _decode_json_ascii_unicode(s)

    views = [prefix + s]
    if (plain := strip_inline_comments(s)) is not None:
        views.append(prefix + plain)
    scan_slice = s[:4096]
    sub_count = 0
    for m in _B64_CAND_RE.finditer(scan_slice):
        dec_b64 = _try_decode_b64(m.group(1))
        if dec_b64:
            # Also apply URL/HTML decode once on decoded B64 content
            inner = normalize_payload_value(dec_b64, plus_as_space=plus_as_space, max_chars=512)
            views.append(prefix + inner)
            sub_count += 1
            if sub_count >= 2:
                break
    if sub_count < 2:
        for m in _HEX_CAND_RE.finditer(scan_slice):
            dec_hex = _try_decode_hex(m.group(1))
            if dec_hex:
                inner = normalize_payload_value(dec_hex, plus_as_space=plus_as_space, max_chars=512)
                views.append(prefix + inner)
                sub_count += 1
                if sub_count >= 2:
                    break
    return views
