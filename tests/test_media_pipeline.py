"""CPU tests for the media pipeline: filters, text cleanup, matching, voice decisions, dates, v4 build."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from slf.media import catalog
from slf.media.assemble import gate, header_date, media_doc, text_dates
from slf.media.build_v4 import build_v4
from slf.media.discover import parse_duration, parse_rss
from slf.media.overlap import ContainmentIndex, Shingler, containment
from slf.media.speaker import (attribute_words, attribution_vs_reference, build_reference, choose_tau,
                               decide_speakers)
from slf.media.textnorm import clean_asr_text, collapse_loops, style_stats


# --------------------------------------------------------------------------- catalog

def test_title_rules() -> None:
    src = catalog.by_id()
    pod = next(s for s in catalog.SOURCES if s.kind == "podcast" and s.require_trump_in_title)
    wh = src["yt_whitehouse"]
    keep = ["Donald Trump | This Past Weekend w/ Theo Von #524", "#2219 - Donald Trump",
            "President Trump on the Economy, Elon and 2024 (Full Interview)"]
    for t in keep:
        assert catalog.title_reason(t, pod) is None, t
    assert catalog.title_reason("President Trump Delivers Remarks at the White House", wh) is None
    assert catalog.title_reason("President Trump Signs an Executive Order on AI", wh) is None
    drops = {"Shane Gillis does his Trump impression": "imitation_or_edit",
             "AI Trump voice reads the news": "imitation_or_edit",
             "Trump's funniest moments compilation": "imitation_or_edit",
             "Eric Trump joins the show": "other_family_member",
             "Why Trump won the election": "about_not_with",
             "The economy this week": "no_trump_in_title"}
    for t, why in drops.items():
        assert catalog.title_reason(t, pod) == why, t
    lara = next(s for s in catalog.SOURCES if s.source_id.startswith("pod_lara_trump"))
    assert catalog.title_reason("A conversation with President Donald Trump", lara) is None
    assert catalog.title_reason("Eric and I talk about the campaign", lara) == "title_must_failed"
    assert catalog.length_reason(60, pod) == "too_short" and catalog.length_reason(3600, pod) is None
    assert catalog.date_reason("2024-03-01T00:00:00Z", wh) == "before_source_window"
    seed = next(s for s in catalog.SOURCES if s.kind == "seed" and s.expect_year == 2023)
    assert seed.needs_review and catalog.date_reason("2020-05-01T00:00:00Z", seed) == "seed_year_mismatch"


def test_rss_parsing() -> None:
    xml = b"""<?xml version="1.0"?><rss xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd"><channel>
      <item><title>#2219 - Donald Trump</title><pubDate>Fri, 25 Oct 2024 22:00:00 -0400</pubDate>
        <enclosure url="https://cdn.example/ep2219.mp3" length="123" type="audio/mpeg"/><guid>ep-2219</guid>
        <itunes:duration>2:58:44</itunes:duration></item>
      <item><title>No audio</title></item></channel></rss>"""
    items = parse_rss(xml)
    assert len(items) == 1
    it = items[0]
    assert it["published_utc"] == "2024-10-26T02:00:00Z" and it["duration_s"] == 2 * 3600 + 58 * 60 + 44
    assert it["guid"] == "ep-2219" and it["audio_bytes"] == 123
    assert parse_duration("62:03") == 3723 and parse_duration("3723") == 3723 and parse_duration("x") is None


# --------------------------------------------------------------------------- text cleanup

def test_clean_asr_text() -> None:
    assert clean_asr_text("Um, we're going to, uh, win. [Applause] Thanks for watching!") == "We're going to, win."
    loop = " ".join(["Thank you."] * 50)
    assert clean_asr_text(loop).count("Thank you") == 4  # a two-word loop keeps 4 copies, not 50
    real = "very, very, very bad. We will win, we will win, we will win."
    assert collapse_loops(real) == real
    st = style_stats("Uh so so we, we won. Big win.")
    assert st["fillers_per_1k"] > 0 and st["immediate_repeats_per_1k"] > 0


# --------------------------------------------------------------------------- matching

def test_containment_survives_asr_noise() -> None:
    sh = Shingler(n=5)
    rng = np.random.default_rng(0)
    vocab = [f"w{i}" for i in range(400)]
    human = " ".join(rng.choice(vocab, 3000))
    words = human.split()
    noisy = " ".join(("um " + w if i % 37 == 0 else w) for i, w in enumerate(words) if i % 50)  # 2% deletions, fillers
    other = " ".join(rng.choice(vocab, 3000))
    h, n, o = sh.hashes(human), sh.hashes(noisy), sh.hashes(other)
    assert containment(h, h) == 1.0
    assert containment(n, h) > 0.85
    assert containment(o, h) < 0.05
    idx = ContainmentIndex(sh).add([human, other]).freeze()
    assert idx.containment(n) > 0.85


# --------------------------------------------------------------------------- voices and words

def _vec(seed: int, base=None, noise=0.15) -> np.ndarray:
    r = np.random.default_rng(seed)
    v = r.normal(size=64) if base is None else base + noise * r.normal(size=64)
    return v / np.linalg.norm(v)


TRUMP_VOICE = _vec(1)


def _asr(trump_emb, host_emb, overlap=True):
    words_t = [[0.0 + 0.5 * i, 0.4 + 0.5 * i, f" t{i}", 0.9] for i in range(20)]   # 0-10 s
    words_h = [[10.5 + 0.5 * i, 10.9 + 0.5 * i, f" h{i}", 0.9] for i in range(10)]  # 10.5-15.5 s
    segs = [{"start": 0, "end": 10, "text": "", "avg_logprob": -0.2, "no_speech_prob": 0.01, "compression_ratio": 1.5, "words": words_t},
            {"start": 10.5, "end": 15.5, "text": "", "avg_logprob": -0.3, "no_speech_prob": 0.01, "compression_ratio": 1.4, "words": words_h},
            {"start": 16, "end": 20, "text": "", "avg_logprob": -2.0, "no_speech_prob": 0.9, "compression_ratio": 3.0,
             "words": [[16.0, 16.4, " junk", 0.1]]}]
    turns = [[0.0, 10.2, "SPEAKER_00"], [10.3, 15.6, "SPEAKER_01"]]
    if overlap:
        turns.append([9.0, 10.2, "SPEAKER_01"])  # host talks over the end of the answer
    return {"segments": segs, "turns": turns, "speaker_seconds": {"SPEAKER_00": 600.0, "SPEAKER_01": 300.0},
            "speaker_embeddings": {"SPEAKER_00": list(trump_emb), "SPEAKER_01": list(host_emb)}}


def test_decide_and_attribute() -> None:
    ref = build_reference([_vec(s, TRUMP_VOICE) for s in range(10, 20)])
    asr = _asr(_vec(99, TRUMP_VOICE), _vec(7))
    dec = decide_speakers(asr, ref["centroid"], tau=0.6)
    assert dec["trump_labels"] == ["SPEAKER_00"] and not dec["ambiguous_labels"]
    turns, st = attribute_words(asr, dec["trump_labels"])
    assert [t["speaker"] for t in turns] == ["TRUMP", "OTHER"]
    assert st["dropped_overlap"] == 2 and st["dropped_quality"] == 1 and st["trump_words"] == 18
    # A voice just under the threshold with a minute of speech makes the recording ambiguous
    s = dec["scores"]["SPEAKER_00"]
    amb = decide_speakers(asr, ref["centroid"], tau=s + 0.01, band=0.05)
    assert amb["trump_labels"] == [] and amb["ambiguous_labels"] == ["SPEAKER_00"]


def test_attribution_against_reference_and_tau() -> None:
    ref = build_reference([_vec(s, TRUMP_VOICE) for s in range(10, 20)])
    asr = _asr(_vec(99, TRUMP_VOICE), _vec(7), overlap=False)
    gold = [{"speaker": "TRUMP", "text": " ".join(f"t{i}" for i in range(20))},
            {"speaker": "OTHER", "text": " ".join(f"h{i}" for i in range(10))}]
    turns, _ = attribute_words(asr, ["SPEAKER_00"])
    m = attribution_vs_reference(turns, gold)
    assert m["precision"] == 1.0 and m["recall"] == 1.0
    bad, _ = attribute_words(asr, ["SPEAKER_00", "SPEAKER_01"])
    assert attribution_vs_reference(bad, gold)["precision"] < 0.7
    pick = choose_tau([{"asr": asr, "ref_turns": gold}], ref["centroid"], [-1.0, 0.5, 0.95, 0.999])
    assert pick["met_target"] and pick["tau"] == 0.5  # -1 also accepts the host


# --------------------------------------------------------------------------- dates and gates

def test_header_dates() -> None:
    assert text_dates("Recorded October 25, 2024 in Austin") == [__import__("datetime").date(2024, 10, 25)]
    live = {"live_start_utc": "2024-10-26T01:30:00Z", "published_utc": "2024-10-27T00:00:00Z", "medium": "event_stream"}
    assert str(header_date(live)[0]) == "2024-10-25"
    off = {"published_utc": "2025-05-02T15:00:00Z", "medium": "official"}
    assert header_date(off) == (__import__("datetime").date(2025, 5, 1), "published_minus_1d")
    pod = {"published_utc": "2024-10-26T02:00:00Z", "medium": "podcast", "title": "#2219 - Donald Trump", "description": ""}
    assert header_date(pod) == (__import__("datetime").date(2024, 10, 11), "published_minus_14d")
    pod["description"] = "Recorded on October 25, 2024."
    assert header_date(pod)[1] == "date_in_text"


def test_gate_rejects_straddle_and_merged_voices() -> None:
    dec = {"trump_labels": ["A"], "ambiguous_labels": [], "scores": {"A": 0.8}}
    attr = {"dropped_frac": 0.05, "mean_logprob": -0.2, "words": 900, "trump_words": 800, "other_words": 100}
    turns = [{"speaker": "TRUMP", "text": "word " * 400}]
    asr = {"speaker_seconds": {"A": 500.0, "B": 100.0}}
    rec = {"published_utc": "2025-11-10T12:00:00Z", "medium": "podcast", "title": "x", "description": ""}
    assert gate(rec, asr, dec, attr, turns) == "split_straddle"  # header date falls in train, publication in val
    rec["published_utc"] = "2024-06-01T12:00:00Z"
    assert gate(rec, asr, dec, attr, turns) is None
    assert gate(rec, {"speaker_seconds": {"A": 1000.0, "B": 5.0}}, dec, attr, turns) == "interview_with_one_voice"


# --------------------------------------------------------------------------- v4 build

def _row(doc_id, day, text, genre="RALLY", split="train"):
    return {"sample_id": f"{split}_{doc_id}", "doc_id": doc_id, "genre": genre, "speech_date": day, "split": split,
            "speech_timestamp_utc": f"{day}T00:00:00Z", "trump_text": text, "turns": [{"speaker": "TRUMP", "text": text}]}


def _media(mid, day_pub, text, medium="podcast", kind="rss", rights="research_use", live=None):
    rec = {"media_id": mid, "published_utc": f"{day_pub}T12:00:00Z", "live_start_utc": live, "medium": medium,
           "title": f"Interview {mid}", "description": "", "channel": "Show", "genre_hint": "INTERVIEW", "kind": kind,
           "rights": rights, "source_id": "s", "url": "u", "tier": 2, "duration_s": 3600}
    turns = [{"speaker": "OTHER", "text": "Question?"}, {"speaker": "TRUMP", "text": text}]
    dec = {"scores": {"A": 0.8}, "trump_labels": ["A"]}
    attr = {"words": 1, "trump_words": 1, "other_words": 0, "dropped_frac": 0.0, "mean_logprob": -0.2}
    return media_doc(rec, {"model": "large-v3"}, turns, attr, dec)


def test_build_v4(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    vocab = [f"w{i}" for i in range(2000)]
    txt = lambda: " ".join(rng.choice(vocab, 600))
    rally = txt()
    proc, media_dir, pilot = tmp_path / "p", tmp_path / "m", tmp_path / "pilot"
    proc.mkdir(), media_dir.mkdir()
    base = [_row(f"b{i}", f"2023-0{1 + i % 9}-1{i % 9}", txt()) for i in range(30)] + [_row("rally1", "2024-06-01", rally)]
    val = [_row("v1", "2025-12-01", txt(), split="val")]
    prosp = [_row("p1", "2026-05-01", txt(), split="test_prospective")]
    for name, rows in (("sft_train_v3_clean.jsonl", base), ("sft_val_v2.jsonl", val), ("eval_prospective_v2.jsonl", prosp)):
        with (proc / name).open("w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    posts = [("1", "TRUTH_SOCIAL", "2024-05-08T10:00:00Z", "early post"), ("2", "TRUTH_SOCIAL", "2024-05-20T10:00:00Z", "late post")]
    pd.DataFrame(posts, columns=["post_id", "platform", "created_at_utc", "text"]).to_parquet(proc / "social_clean.parquet")

    interview = txt()
    docs = [
        _media("a1", "2024-05-25", interview),                                   # new: kept, header before 2024-05-11
        _media("a2", "2024-05-26", interview, kind="youtube"),                   # same interview on YouTube: dropped
        _media("a3", "2024-06-02", rally, medium="event_stream", kind="youtube", live="2024-06-01T23:00:00Z"),  # in corpus
        _media("a4", "2013-03-01", txt()),                                       # before June 2015: pre2015 arm only
        _media("a5", "2025-12-20", txt()),                                       # validation window: eval_extra
    ]
    with (media_dir / "media_docs.jsonl").open("w") as f:
        f.writelines(json.dumps(d) + "\n" for d in docs)

    rep = build_v4(proc, media_dir, pilot_dir=pilot)
    assert rep["added"] == {"train": 1, "pre2015": 1, "val": 1, "test_prospective": 0}
    assert rep["dropped"] == {"duplicate_recording": 1, "already_in_corpus": 1}
    v4 = [json.loads(x) for x in (proc / "sft_train_v4.jsonl").open()]
    new = [r for r in v4 if r["doc_id"] == "media_a1"]
    assert len(v4) == len(base) + 1 and len(new) == 1
    assert "early post" in new[0]["context_header"] and "late post" not in new[0]["context_header"]
    assert new[0]["speech_date"] == "2024-05-11" and new[0]["turns"][0]["speaker"] == "OTHER"
    pre = [json.loads(x) for x in (proc / "sft_train_v4_pre2015.jsonl").open()]
    assert any(r["doc_id"] == "media_a4" and r["split"] == "train" for r in pre)
    extra = [json.loads(x) for x in (proc / "eval_extra_v4.jsonl").open()]
    assert [r["doc_id"] for r in extra] == ["media_a5"] and extra[0]["split"] == "val"
    assert rep["pilot"]["v3_clean"]["docs"] <= rep["pilot"]["v4"]["docs"]


def test_choose_media_set() -> None:
    from slf.eval.compare_arms import choose_media_set

    def arm(bpbs):  # per_doc rows: [doc_id, ?, bpb, bytes]
        return {"per_doc": {st: [[f"d{i}", 0, b, 100] for i, b in enumerate(bpbs)]
                            for st in ("val_with_header", "prospective_with_header")}}

    base = [0.70, 0.72, 0.74, 0.71]
    better = [b - 0.01 for b in base]
    rep = {"arms": {"v3_clean": arm(base), "v4": arm(better), "v4_pre2015": arm([b + 0.005 for b in better])}}
    assert choose_media_set(rep)["choice"] == "v4"
    rep["arms"]["v4"] = arm([b + 0.01 for b in base])
    assert choose_media_set(rep)["choice"] == "v3_clean"


def test_app_debates_enter_v4_as_human_transcripts(tmp_path: Path) -> None:
    from slf.data.fetch_app import is_trump_debate_listing
    from slf.media.build_v4 import human_transcript_docs

    assert is_trump_debate_listing("Republican Candidates Debate in Cleveland, Ohio", "2015-08-06")
    assert not is_trump_debate_listing("Vice Presidential Debate in New York City", "2024-10-01")
    assert not is_trump_debate_listing("Presidential Debate in St. Louis", "2004-10-08")
    body = "KELLY: Mr. Trump, your answer?\nTRUMP: " + "We will win big. " * 30 + "\nBUSH: I disagree with that."
    pd.DataFrame([{"doc_id": "app_debate_cleveland", "speech_date": "2015-08-06", "title": "Republican Candidates Debate in Cleveland, Ohio",
                   "raw_genre": "DEBATE", "body_text": body}]).to_parquet(tmp_path / "deb.parquet")
    docs = human_transcript_docs(tmp_path / "deb.parquet")
    assert len(docs) == 1 and docs[0]["genre"] == "DEBATE" and docs[0]["media"]["kind"] == "human_transcript"
    turns = json.loads(docs[0]["turns_json"])
    assert [t["speaker"] for t in turns] == ["OTHER", "TRUMP", "OTHER"]


def test_talk_show_titles_need_sign_he_is_on() -> None:
    radio = catalog.by_id()["pod_the_sean_hannity_show"]
    assert radio.require_with_him
    on = ["#2219 - Donald Trump", "Donald Trump | This Past Weekend w/ Theo Von #524", "President Trump Joins Hugh Hewitt",
          "Hour 2: President Trump joins the show", "EXCLUSIVE: President Trump sits down with Sean",
          "Full Send Podcast ft. Donald Trump", "Trump calls in to talk tariffs"]
    off = ["Trump's tariffs are crushing markets", "Trump fires back at critics", "Trump, Iran and the economy",
           "Kirk: Trump is right about Greenland"]
    for t in on:
        assert catalog.title_reason(t, radio) is None, t
    for t in off:
        assert catalog.title_reason(t, radio) == "no_sign_he_is_on", t
    gov = catalog.by_id()["yt_whitehouse"]
    assert not gov.require_with_him and catalog.title_reason("President Trump Delivers Remarks", gov) is None


def test_priority_and_refilter(tmp_path: Path) -> None:
    from slf.media.discover import refilter
    from slf.media.download import priority_key

    rows = [{"media_id": "new", "tier": 2, "published_utc": "2026-12-20T00:00:00Z"},
            {"media_id": "old", "tier": 2, "published_utc": "2018-01-01T00:00:00Z"},
            {"media_id": "mid", "tier": 2, "published_utc": "2024-10-26T00:00:00Z"},
            {"media_id": "val", "tier": 2, "published_utc": "2025-12-01T00:00:00Z"},
            {"media_id": "gov", "tier": 1, "published_utc": "2026-12-01T00:00:00Z"}]
    assert [r["media_id"] for r in sorted(rows, key=priority_key)] == ["gov", "mid", "old", "val", "new"]

    cands = [{"media_id": "a", "source_id": "pod_the_sean_hannity_show", "title": "Trump fires back at critics",
              "duration_s": 3600, "published_utc": "2024-01-01T00:00:00Z", "approved": True},
             {"media_id": "b", "source_id": "pod_the_sean_hannity_show", "title": "President Trump joins Sean",
              "duration_s": 3600, "published_utc": "2024-01-02T00:00:00Z", "approved": True}]
    with (tmp_path / "candidates.jsonl").open("w") as f:
        f.writelines(json.dumps(c) + "\n" for c in cands)
    rep = refilter(tmp_path)
    assert rep["approved"] == 1 and rep["dropped"] == {"no_sign_he_is_on": 1}
    back = {r["media_id"]: r for r in map(json.loads, (tmp_path / "candidates.jsonl").open())}
    assert back["a"]["approved"] is False and back["a"]["dropped_reason"] == "no_sign_he_is_on" and back["b"]["approved"]
