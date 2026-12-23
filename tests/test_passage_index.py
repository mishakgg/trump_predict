from __future__ import annotations

import pytest

pytest.importorskip("sklearn")

from slf.data.passage_index import PassageIndex, add_passages_to_header


def _sp(doc_id: str, date: str, story: str, pad: str) -> dict:
    filler = " ".join(f"{pad}{i}" for i in range(150))
    return {"doc_id": doc_id, "speech_date": date, "genre": "RALLY", "trump_text": f"{filler} {story} {filler}"}


STORY = "the snake was half frozen and the tender woman took him in beside the fire and he bit her anyway"
CORPUS = [
    _sp("old", "2024-01-01", STORY, "a"),
    _sp("new", "2025-01-01", STORY, "b"),
    _sp("other", "2024-06-01", "we will drill baby drill and energy prices go way down very fast", "c"),
    {**_sp("tw", "2024-06-02", STORY, "d"), "genre": "TWITTER_DAILY"},
]


def test_returns_the_continuation_of_the_same_story_from_the_past_only() -> None:
    idx = PassageIndex(CORPUS, match_words=60, follow_words=60, stride_words=20, max_df=1.0)
    q = "the snake was half frozen and the tender woman"
    hits = idx.search(q, before_day="2025-01-01", k=3)
    assert hits[0]["doc_id"] == "old" and "bit her anyway" in hits[0]["text"]
    assert all(h["date"] < "2025-01-01" for h in hits)
    assert {h["doc_id"] for h in idx.search(q, before_day="2025-06-01", k=5)} >= {"old", "new"}
    assert not any(h["doc_id"] == "tw" for h in idx.search(q, before_day="2026-01-01", k=9))
    assert idx.search(q, before_day="2025-01-01", k=3, exclude_doc_ids={"old"}) == [] or \
        idx.search(q, before_day="2025-01-01", k=3, exclude_doc_ids={"old"})[0]["doc_id"] == "other"


def test_best_passage_sits_next_to_the_transcript() -> None:
    ps = [{"date": "2024-02-02", "text": "best"}, {"date": "2024-01-01", "text": "second"}]
    out = add_passages_to_header("[EVENT_META]\n[/EVENT_META]\n\n", ps)
    assert out.index("second") < out.index("best") < out.index("[/RELATED_PASSAGES]")
    assert add_passages_to_header("H\n\n", []) == "H"
