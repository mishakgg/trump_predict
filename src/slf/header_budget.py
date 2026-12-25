"""Fit `[EVENT_META]` + `[RECENT_POSTS]` headers into a token budget without losing the newest posts.

Posts are stored oldest -> newest, so slicing `header_ids[:cap]` throws away the MOST RECENT posts
and the closing `[/RECENT_POSTS]` tag. These helpers drop whole posts, oldest first, instead.
"""

from __future__ import annotations

import re
from typing import Any, List, Optional

_POSTS_BLOCK_RE = re.compile(r"\[RECENT_POSTS\]\n(.*)\n\[/RECENT_POSTS\]", flags=re.DOTALL)
# Every item line starts with `<SOURCE> [timestamp] ` (see `format_context_header`).
_ITEM_START_RE = re.compile(r"\n(?=<[A-Z_]+> \[)")


def drop_title(header: str) -> str:
    """Remove the TITLE line: archive titles can be written after the event."""
    return re.sub(r"^TITLE:.*\n?", "", header, count=1, flags=re.MULTILINE)


def resolve_header_cap(max_seq_len: int, max_header_tokens: Optional[int] = None) -> int:
    """Header token cap used for training windows of `max_seq_len`."""
    cap = max_header_tokens if max_header_tokens is not None else max(64, max_seq_len // 3)
    return min(cap, max_seq_len - 16)


def _n_tokens(tokenizer: Any, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def fit_header_to_budget(tokenizer: Any, header: str, max_tokens: int) -> str:
    """Drop the oldest posts until `header` fits in `max_tokens`; metadata and tags are kept.

    Headers that already fit are returned unchanged. If the metadata alone exceeds the budget the
    result has no posts and may still be too long, so callers keep their own hard limit.
    """
    if not header or _n_tokens(tokenizer, header) <= max_tokens:
        return header
    m = _POSTS_BLOCK_RE.search(header)
    if m is None:
        return header
    items: List[str] = _ITEM_START_RE.split(m.group(1))

    def _with_newest(k: int) -> str:
        body = "\n".join(items[len(items) - k :]) if k > 0 else "<NO_RECENT_POSTS>"
        return f"{header[: m.start(1)]}{body}{header[m.end(1) :]}"

    lo, hi = 0, len(items) - 1  # all items are known not to fit
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _n_tokens(tokenizer, _with_newest(mid)) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return _with_newest(lo)


def encode_speech_prefix(
    tokenizer: Any,
    header: str,
    max_tokens: int,
    *,
    speaker_tag: str = "[TRUMP]: ",
) -> List[int]:
    """Encode `header + blank line + speaker tag` within `max_tokens`, always ending in the tag."""
    header = (header or "").strip()
    if not header:
        return [int(t) for t in tokenizer.encode(speaker_tag, add_special_tokens=False)]
    suffix = f"\n\n{speaker_tag}"
    ids = tokenizer.encode(
        fit_header_to_budget(tokenizer, header + suffix, max_tokens), add_special_tokens=False
    )
    if len(ids) > max_tokens:  # metadata alone is over budget: cut it, never the tag
        tail = tokenizer.encode(suffix, add_special_tokens=False)
        ids = list(ids[: max(0, max_tokens - len(tail))]) + list(tail)
    return [int(t) for t in ids]
