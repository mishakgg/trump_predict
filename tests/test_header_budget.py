"""Headers over budget must lose their OLDEST posts, never the newest ones or the closing tags."""

from __future__ import annotations

import re
from typing import List

import pytest

from slf.data.build_corpus import format_context_header
from slf.header_budget import encode_speech_prefix, fit_header_to_budget
from slf.training.sft_lora import prepare_speech_chunks


class _WordTokenizer:
    """Reversible word/whitespace tokenizer (slow path, no offsets)."""

    is_fast = False
    eos_token_id = 0

    def __init__(self) -> None:
        self.vocab: List[str] = ["<eos>"]

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        out = []
        for piece in re.findall(r"\s+|\S+", text):
            if piece not in self.vocab:
                self.vocab.append(piece)
            out.append(self.vocab.index(piece))
        return out

    def decode(self, ids: List[int]) -> str:
        return "".join(self.vocab[i] for i in ids)


def _header(n_posts: int = 20) -> str:
    posts = [
        {
            "platform": "TRUTH_SOCIAL",
            "created_at_utc": f"2025-06-{10 + i // 4:02d}T{(i % 4) * 5:02d}:00:00Z",
            "text": f"POST{i:02d} " + "word " * 40,
        }
        for i in range(n_posts)
    ]
    return format_context_header("2025-06-16", "2025-06-16T00:00:00Z", "RALLY", "Ohio", "Rally", posts)


def _posts(text: str) -> List[int]:
    return [int(x) for x in re.findall(r"POST(\d\d)", text)]


@pytest.mark.parametrize("budget", [200, 500, 900])
def test_keeps_the_newest_posts_and_tags(budget: int) -> None:
    tok = _WordTokenizer()
    fitted = fit_header_to_budget(tok, _header(), budget)
    kept = _posts(fitted)
    assert len(tok.encode(fitted)) <= budget
    assert kept == list(range(20 - len(kept), 20)) and 0 < len(kept) < 20
    assert fitted.startswith("[EVENT_META]") and fitted.endswith("[/RECENT_POSTS]")
    # Maximal: one more post would not have fitted
    assert len(tok.encode(fit_header_to_budget(tok, _header(len(kept) + 1), 10**9))) > budget


def test_short_and_postless_headers_are_untouched() -> None:
    tok = _WordTokenizer()
    assert fit_header_to_budget(tok, _header(), 10**6) == _header()
    assert fit_header_to_budget(tok, _header(0), 3) == _header(0)
    assert "<NO_RECENT_POSTS>" in fit_header_to_budget(tok, _header(), 30)


def test_training_windows_all_carry_the_newest_post() -> None:
    tok = _WordTokenizer()
    rec = {
        "doc_id": "d",
        "context_header": _header(),
        "turns": [{"speaker": "TRUMP", "text": " ".join(f"w{i}" for i in range(1500))}],
    }
    chunks = prepare_speech_chunks([rec], tok, max_seq_len=1200, overlap_tokens=100, max_header_tokens=500)
    assert len(chunks) > 1
    for ch in chunks:
        head = tok.decode(ch.input_ids[:500])
        assert 19 in _posts(head) and 0 not in _posts(head)
        assert "[/RECENT_POSTS]\n\n" in head


@pytest.mark.parametrize("budget", [20, 300, 10**6])
def test_speech_prefix_always_ends_with_the_speaker_tag(budget: int) -> None:
    tok = _WordTokenizer()
    ids = encode_speech_prefix(tok, _header(), budget)
    assert len(ids) <= budget
    assert tok.decode(ids).endswith("\n\n[TRUMP]: ")
    assert tok.decode(encode_speech_prefix(tok, "", budget)) == "[TRUMP]: "
