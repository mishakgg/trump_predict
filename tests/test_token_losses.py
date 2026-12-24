from __future__ import annotations

import argparse

import numpy as np
import pytest

from slf.eval import token_losses as tl
from slf.training.sft_lora import drop_recent_posts_from_header, prepare_speech_chunks

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.qwen3_5")


def byte_tokenizer():
    """One token per byte, so every length in a test can be counted by hand."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    t = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}, merges=[]))
    t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    return PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<pad>", eos_token="<eos>")


def tiny_qwen(vocab_size: int = 260):
    from transformers import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen3_5TextConfig(vocab_size=vocab_size, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2,
                            num_key_value_heads=1, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=2,
                            linear_key_head_dim=16, linear_value_head_dim=16, tie_word_embeddings=False)
    lm = Qwen3_5ForCausalLM(cfg).float().eval()
    torch.nn.init.normal_(lm.lm_head.weight, std=0.3)  # losses that differ clearly between tokens
    return lm


def speech(i: int = 0, day: str = "2026-04-01", turns=None, posts: int = 2, **kw) -> dict:
    turns = turns or [("TRUMP", "Thank you. China was ripping us off."), ("OTHER", "Sir, what about Iran?"), ("TRUMP", "Iran wants a deal.\n\nThey do.")]
    items = [f"<TRUTH_SOCIAL> [{day}T0{j}:00:00Z] post {j} of s{i}" for j in range(posts)] or ["<NO_RECENT_POSTS>"]
    header = "\n".join(["[EVENT_META]", f"DATE: {day}", f"TITLE: Remarks {i}", f"LOCATION: place{i}", "[/EVENT_META]", "[RECENT_POSTS]", *items, "[/RECENT_POSTS]"])
    return {"doc_id": f"s{i}", "genre": "RALLY", "speech_date": day, "context_header": header,
            "turns": [{"speaker": s, "text": t} for s, t in turns], "trump_text": "\n\n".join(t for s, t in turns if s == "TRUMP"), **kw}


def test_conditions_change_only_the_posts() -> None:
    a, b = speech(0), speech(1, "2026-08-01")
    h = tl.condition_headers(a, b)
    assert h["correct"] == a["context_header"]
    assert h["no_posts"] == drop_recent_posts_from_header(a["context_header"]) and "<NO_RECENT_POSTS>" in h["no_posts"]
    assert "post 0 of s1" in h["wrong_date"] and "of s0" not in h["wrong_date"]
    meta = a["context_header"].split("[RECENT_POSTS]")[0]
    assert all(x.startswith(meta) for x in h.values())
    assert all("TITLE" not in x and "LOCATION: place0" in x for x in tl.condition_headers(a, b, no_title=True).values())


def test_donor_is_far_away_has_posts_and_does_not_change() -> None:
    pool = [speech(i, f"2026-{m:02d}-01") for i, m in enumerate(range(3, 11))] + [speech(99, "2026-10-01", posts=0)]
    for r in pool:
        d = tl.pick_donor(r, pool, seed=0)
        assert abs(int(d["speech_date"][5:7]) - int(r["speech_date"][5:7])) >= 2 and d["doc_id"] != "s99"
        assert d["doc_id"] == tl.pick_donor(r, pool[::-1], seed=0)["doc_id"]
    with pytest.raises(ValueError):
        tl.pick_donor(pool[0], pool[:2], seed=0)


def test_tokens_and_offsets_are_those_with_a_training_loss() -> None:
    tok, r = byte_tokenizer(), speech(turns=[("OTHER", "Hi"), ("TRUMP", "Café — ok."), ("OTHER", "Why?"), ("TRUMP", "Because.")])
    t = tl.trump_tokens(tok, r)
    assert t["text"] == r["trump_text"] and t["n_bytes"] == len("Café — ok.Because.".encode())
    assert tok.decode([t["ids"][i] for i in t["at"]]) == "Café — ok.Because."
    assert set(t["turn"].tolist()) == {0, 1}
    last = t["turn"] == 1
    assert "".join(t["text"][s:e] for s, e in zip(t["start"][last], t["end"][last])) == "Because."


def test_long_speech_is_scored_once_in_the_windows_of_training() -> None:
    tok = byte_tokenizer()
    r = speech(turns=[("TRUMP", "abcdefghij " * 40), ("OTHER", "question " * 5), ("TRUMP", "klmnopqrst " * 30)])
    kw = dict(max_seq_len=400, overlap_tokens=80, max_header_tokens=300)
    train = prepare_speech_chunks([r], tok, normalize_weights=False, **kw)
    header, t = tl.encode_header(tok, r["context_header"], 400, 300), tl.trump_tokens(tok, r)
    ours = tl.speech_windows(len(t["ids"]), t["at"], len(header), 400, 80)
    assert len(ours) == len(train) > 3
    for (start, end, at), c in zip(ours, train):
        assert c.input_ids[: len(header)] == header and c.input_ids[len(header) :][: end - start] == t["ids"][start:end]
        assert [i + len(header) - start for i in at] == [i for i, x in enumerate(c.labels) if x != -100]
    assert sorted(np.concatenate([w[2] for w in ours]).tolist()) == t["at"].tolist()


def test_loss_matches_a_full_forward_pass_and_is_paired() -> None:
    tok, lm = byte_tokenizer(), tiny_qwen()
    r, donor = speech(0), speech(1, "2026-08-01", posts=3)
    z = tl.score_speech(lm, tok, r, donor)
    t = tl.trump_tokens(tok, r)
    for c, h in tl.condition_headers(r, donor).items():
        ids = tl.encode_header(tok, h) + t["ids"]
        with torch.no_grad():
            lp = torch.log_softmax(lm(input_ids=torch.tensor([ids])).logits[0], -1)
        off = len(ids) - len(t["ids"])
        want = [-float(lp[off + i - 1, t["ids"][i]]) for i in t["at"]]
        assert z[f"nll_{c}"] == pytest.approx(want, abs=1e-4)
    assert len(z["token_ids"]) == len(z["start"]) == len(z["turn"]) and abs(z["nll_correct"] - z["nll_wrong_date"]).max() > 1e-3


def test_slices_do_not_change_the_loss() -> None:
    lm, body = tiny_qwen(), list(range(50))
    a, b = (tl.window_nll(lm, [1, 2, 3], body, np.arange(5, 50), slice_tokens=k) for k in (4, 512))
    assert a == pytest.approx(b, abs=1e-5)


def score_args(tmp_path, **kw):
    d = dict(speeches=tmp_path / "s.jsonl", genres=None, max_docs=None, out_dir=tmp_path / "out", model_id="m", adapter=None,
             precision="bf16", conditions=list(tl.CONDITIONS), drop_title=False, seed=0)
    return argparse.Namespace(**{**d, **kw})


def test_score_resumes_and_refuses_other_settings(tmp_path, monkeypatch) -> None:
    import json

    (tmp_path / "s.jsonl").write_text("".join(json.dumps(speech(i, f"2026-{m:02d}-01")) + "\n" for i, m in enumerate((3, 5, 7, 9))))
    calls = []
    real = tl.score_speech
    monkeypatch.setattr(tl, "score_speech", lambda m, t, r, d, **k: calls.append(r["doc_id"]) or real(m, t, r, d, **k))
    lm, tok = tiny_qwen(), byte_tokenizer()
    tl.run_score(score_args(tmp_path, max_docs=2), lm, tok)
    assert calls == ["s0", "s3"]
    tl.run_score(score_args(tmp_path), lm, tok)
    assert sorted(calls) == ["s0", "s1", "s2", "s3"]  # each speech once
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["run.json", "s0.npz", "s1.npz", "s2.npz", "s3.npz"]
    z = np.load(tmp_path / "out" / "s0.npz")
    assert z["nll_correct"].dtype == np.float32 and str(z["donor_id"]) != "s0"
    with pytest.raises(SystemExit, match="drop_title"):
        tl.run_score(score_args(tmp_path, drop_title=True), lm, tok)
    r = tl.analyze(sorted((tmp_path / "out").glob("*.npz")), "rules", n_boot=50)
    assert r["n_speeches"] == 4 and sum(c["n_tokens"] for c in r["classes"].values()) == r["n_tokens"]


def test_no_posts_alone_needs_no_speech_with_posts(tmp_path) -> None:
    import json

    rows = [speech(i, f"2026-0{i + 3}-01", posts=0) for i in range(2)]
    rows[1]["context_header"] = rows[1]["context_header"].split("\n[RECENT_POSTS]")[0]  # no posts block at all
    (tmp_path / "s.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    lm, tok = tiny_qwen(), byte_tokenizer()
    tl.run_score(score_args(tmp_path, conditions=["no_posts"]), lm, tok)
    files = sorted((tmp_path / "out").glob("*.npz"))
    z = np.load(files[0])
    assert len(files) == 2 and [k for k in z if k.startswith("nll_")] == ["nll_no_posts"] and str(z["donor_id"]) == ""
    full = tl.score_speech(lm, tok, rows[0], speech(9, "2026-09-01"))
    assert z["nll_no_posts"] == pytest.approx(full["nll_no_posts"], abs=1e-5)
    with pytest.raises(SystemExit, match="correct, wrong_date"):
        tl.analyze(files, "rules")


def test_word_classes_first_use_and_stage_notes() -> None:
    text = "We love Biden and China. Biden spent 20 billion quickly on the wall [ Laughter ]"
    words = {text[s:e]: c for s, e, c in tl._rule_words(text)}
    assert words["China"] == "places" and words["20"] == words["billion"] == "numbers" and words["quickly"] == "other_content"
    assert words["wall"] == "other_nouns" and words["the"] == words["We"] == "function_words" and words["."] == "punctuation"
    # tokens with a leading space, as Qwen makes them, belong to the word that follows
    at = [(7, 13), (17, 23), (24, 30), (69, 78)]
    assert [text[s:e] for s, e in at] == [" Biden", " China", " Biden", " Laughter"]
    cls, first = tl.classify_tokens(text, *np.asarray(at).T, tl._rule_words(text))
    assert [tl.CLASSES[c] for c in cls] == ["person_org_names", "places", "other_nouns", "stage_notes"]  # rough rule: a capital after a full stop
    assert first.tolist() == [True, True, False, True]


def test_analysis_finds_a_gain_that_sits_in_names_only(tmp_path) -> None:
    text, starts = "We saw Biden and Biden", [0, 2, 6, 12, 16]
    ends = starts[1:] + [22]
    rng = np.random.default_rng(0)
    for i in range(6):
        base = rng.uniform(1, 5, 5).astype(np.float32)
        gain = np.array([0, 0, 2, 0, 1]) * np.log(2)  # bits: 2 on the first use of the name, 1 on the repeat
        np.savez_compressed(tmp_path / f"d{i}.npz", start=starts, end=ends, nll_correct=base, nll_no_posts=base + gain, nll_wrong_date=base,
                            text=np.frombuffer(text.encode(), dtype=np.uint8), n_bytes=len(text), doc_id=f"d{i}")
    r = tl.analyze(sorted(tmp_path.glob("*.npz")), "rules", n_boot=100)
    names = r["classes"]["person_org_names"]
    assert names["n_tokens"] == 12 and names["token_share"] == pytest.approx(0.4)
    assert names["gain_vs_no_posts"]["value"] == pytest.approx(1.5, abs=1e-4) and names["share_of_gain_vs_no_posts"]["value"] == pytest.approx(1.0, abs=1e-4)
    assert r["classes"]["function_words"]["gain_vs_no_posts"]["value"] == pytest.approx(0, abs=1e-4)
    assert r["first_or_repeat"]["repeat"]["gain_vs_no_posts"]["value"] == pytest.approx(1.0, abs=1e-4)
    assert r["class_by_use"]["person_org_names / first"]["gain_vs_no_posts"]["value"] == pytest.approx(2.0, abs=1e-4)
    assert r["bpb_gain_vs_no_posts"]["value"] == pytest.approx(3 / len(text), abs=1e-5)
    assert r["bpb_gain_vs_wrong_date"]["value"] == pytest.approx(0, abs=1e-6)
    tl.print_report(r)
