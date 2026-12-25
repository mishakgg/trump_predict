"""Word n-gram containment between transcripts, for finding the same event in two sources.

Shingles are hashed to uint64 with a fixed random linear hash over token ids, so a corpus of 12M
words fits in about 100 MB. Tokens drop case, punctuation and fillers (`textnorm.match_tokens`),
which keeps a machine transcript and a human transcript of one event close.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np

from slf.media.textnorm import match_tokens


class Shingler:
    def __init__(self, n: int = 5, seed: int = 20261225):
        self.n = n
        self.vocab: Dict[str, int] = {}
        rng = np.random.default_rng(seed)
        self.mult = (rng.integers(1, 2**63 - 1, size=n, dtype=np.int64).astype(np.uint64) << np.uint64(1)) | np.uint64(1)

    def ids(self, text: str) -> np.ndarray:
        v = self.vocab
        return np.fromiter((v.setdefault(t, len(v) + 1) for t in match_tokens(text)), dtype=np.uint64)

    def hashes(self, text: str) -> np.ndarray:
        """Sorted unique hashes of the text's word n-grams (empty if shorter than n words)."""
        ids = self.ids(text)
        if len(ids) < self.n:
            return np.zeros(0, dtype=np.uint64)
        win = np.lib.stride_tricks.sliding_window_view(ids, self.n)
        with np.errstate(over="ignore"):
            h = (win * self.mult).sum(axis=1, dtype=np.uint64)
            h ^= h >> np.uint64(31)
        return np.unique(h)


def containment(a: np.ndarray, b: np.ndarray) -> float:
    """Share of a's shingles that are also in b (both sorted unique)."""
    if len(a) == 0 or len(b) == 0:
        return 0.0
    return float(np.isin(a, b, assume_unique=True).mean())


class ContainmentIndex:
    """Union of many documents' shingles, for 'how much of this text appears anywhere in that set'."""

    def __init__(self, shingler: Shingler):
        self.shingler = shingler
        self._parts: list = []
        self.hashes: Optional[np.ndarray] = None

    def add(self, texts: Iterable[str]) -> "ContainmentIndex":
        for t in texts:
            self._parts.append(self.shingler.hashes(t))
        return self

    def freeze(self) -> "ContainmentIndex":
        self.hashes = np.unique(np.concatenate(self._parts)) if self._parts else np.zeros(0, dtype=np.uint64)
        self._parts = []
        return self

    def containment(self, h: np.ndarray) -> float:
        assert self.hashes is not None, "call freeze() first"
        return containment(h, self.hashes)
