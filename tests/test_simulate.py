from __future__ import annotations

import gzip
import json
import re

import numpy as np
import pytest

from slf.rl.keyword_pilot import MentionRates
from slf.sim import score as sc
from slf.sim import simulate as sm
from slf.training.sft_lora import prepare_speech_chunks

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.qwen3_5")

from test_token_losses import byte_tokenizer, speech, tiny_qwen  # noqa: E402

SMALL = dict(max_seq_len=300, overlap=40, max_header_tokens=250)


class FakeBackend:
    """Returns text from a list of answers, repeated to the requested length, and remembers the prompts."""

    def __init__(self, tok, answers):
        self.tok, self.answers, self.prompts, self.max_new = tok, list(answers), [], []

    def generate(self, prompts, max_new):
        out = []
        for p, n in zip(prompts, max_new):
            text = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
            self.prompts.append(p)
            self.max_new.append(n)
            out.append((self.tok.encode(text, add_special_tokens=False) * n)[:n])
        return out


def corpus(n: int = 12, words: int = 30):
    """One speech per month from January 2025, each longer than the one before."""
    return [speech(i, f"{2025 + i // 12}-{i % 12 + 1:02d}-05", turns=[("TRUMP", "word " * (words + i))]) for i in range(n)]


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


# ---------------------------------------------------------------- simulate.py


def test_lengths_come_only_from_earlier_speeches_of_the_genre() -> None:
    rows = corpus()
    rows[2]["genre"] = "GAGGLE"
    rows.append(speech(50, "2025-02-20", turns=[("TRUMP", "too short")]))
    target = {**rows[6], "trump_text": "x " * 5000}
    past = sm.PastLengths(byte_tokenizer(), [*rows, target, speech(51, target["speech_date"], turns=[("TRUMP", "same day " * 40)])], min_words=30)
    want = [len(rows[i]["trump_text"]) for i in (0, 1, 3, 4, 5)]
    assert past.before(target) == want
    assert set(past.draw(target, 50, seed=0)) <= set(want) and past.draw(target, 50, 0) == past.draw(target, 50, 0) != past.draw(target, 50, 1)
    past.last = 2
    assert past.before(target) == want[-2:]
    with pytest.raises(SystemExit):
        past.draw(rows[0], 4, seed=0)


def test_prompt_is_the_start_of_the_training_window_and_ignores_the_speech(tmp_path) -> None:
    tok, rows = byte_tokenizer(), corpus()
    runs = []
    for k, target in enumerate((rows[-1], {**rows[-1], "trump_text": "secret " * 900, "turns": [{"speaker": "TRUMP", "text": "secret " * 900}]})):
        b = FakeBackend(tok, ["and we win "])
        out = tmp_path / str(k)
        out.mkdir()
        sm.simulate([target], sm.PastLengths(tok, [*rows[:-1], target], 30), b, tok, out, n_sims=3, **SMALL)
        runs.append((b.prompts, b.max_new))
    assert runs[0] == runs[1]
    window = prepare_speech_chunks([rows[-1]], tok, max_seq_len=300, overlap_tokens=40, max_header_tokens=250)[0].input_ids
    first = runs[0][0][0]
    assert window[: len(first)] == first and tok.decode(first).endswith("[/RECENT_POSTS]\n\n[TRUMP]:")


def test_long_simulations_continue_in_training_windows(tmp_path) -> None:
    tok, rows = byte_tokenizer(), corpus(words=100)
    b = FakeBackend(tok, ["abcdefg "])
    sm.simulate([rows[-1]], sm.PastLengths(tok, rows, 30), b, tok, tmp_path, n_sims=2, **SMALL)
    sims = read(tmp_path / "s11.jsonl.gz")
    assert [s["sim"] for s in sims] == [0, 1] and all(s["n_tokens"] == s["target_len"] > 400 for s in sims)
    header = sm.encode_header(tok, rows[-1]["context_header"], 300, 250)
    assert all(p[: len(header)] == header and len(p) + n <= 300 for p, n in zip(b.prompts, b.max_new))
    assert {len(p) for p in b.prompts} == {len(header) + 8, len(header) + 40}  # tag only, then 40 tokens of overlap
    assert len(sims[0]["text"]) == pytest.approx(sims[0]["target_len"], abs=2)


def test_no_other_speaker_in_the_output(tmp_path) -> None:
    tok, rows = byte_tokenizer(), corpus()
    b = FakeBackend(tok, ["We win.\n[OTHER]: Sir? ", "Great.\n\n[TRUMP]: So ", "Fine <eos> more ", "all good "])
    out = sm.simulate([rows[-1]], sm.PastLengths(tok, rows, 30), b, tok, tmp_path, n_sims=3, **{**SMALL, "max_seq_len": 400})
    sims = read(tmp_path / "s11.jsonl.gz")
    assert [s["text"].split(".")[0].split(" all")[0] for s in sims] == ["We win", "Great", "Fine"]
    assert not any(re.search(r"OTHER|TRUMP|eos", s["text"]) for s in sims) and out["cuts"] == 3
    assert all(s["n_tokens"] == s["target_len"] and s["cuts"] == 1 for s in sims)


def test_a_simulation_that_never_stops_changing_speaker_is_given_up(tmp_path) -> None:
    tok, rows = byte_tokenizer(), corpus()
    sm.simulate([rows[-1]], sm.PastLengths(tok, rows, 30), FakeBackend(tok, ["\n[OTHER]: Sir? "]), tok, tmp_path, n_sims=1, **SMALL)
    s = read(tmp_path / "s11.jsonl.gz")[0]
    assert s["text"] == "" and s["n_tokens"] == 0 < s["target_len"] and s["cuts"] == sm.MAX_CUTS


def test_real_model_never_samples_banned_tokens(tmp_path) -> None:
    tok, lm, rows = byte_tokenizer(), tiny_qwen(), corpus()
    banned = sm.banned_tokens(tok, 260)
    assert tok.eos_token_id in banned and tok.encode("\n")[0] in banned and 259 in banned and tok.encode("a")[0] not in banned
    free = sm.TorchBackend(lm, [], tok.pad_token_id).generate([tok.encode("hello")] * 3, [200] * 3)
    assert set(banned) & {t for x in free for t in x}  # without the ban this model does sample them
    b = sm.TorchBackend(lm, banned, tok.pad_token_id, batch_size=3)
    prompts = [tok.encode("hello"), tok.encode("hello"), tok.encode("hi")]
    out = b.generate(prompts, [30, 5, 60])
    assert [len(x) for x in out] == [30, 5, 60] and out[0][:5] != out[1]
    assert not set(banned) & {t for x in out for t in x}
    sm.simulate(rows[-2:], sm.PastLengths(tok, rows, 30), b, tok, tmp_path, n_sims=2, **SMALL)
    assert all(s["n_tokens"] == s["target_len"] and "\n" not in s["text"] for i in (10, 11) for s in read(tmp_path / f"s{i}.jsonl.gz"))


def test_only_a_plain_paragraph_break_may_be_sampled() -> None:
    pieces = ["a", "\n", "\n\n", "\n\n\n", ".\n", " \n\n", "\r\n", " [", "<eos>"]

    class Tok:
        all_special_ids = [8]
        get_added_vocab = staticmethod(lambda: {"<eos>": 8})
        __len__ = lambda self: len(pieces)
        decode = staticmethod(lambda ids: pieces[ids[0]])

    assert sm.banned_tokens(Tok(), 11) == [1, 3, 4, 5, 6, 8, 9, 10]


def test_resume_and_time_limit(tmp_path) -> None:
    tok, rows = byte_tokenizer(), corpus()
    past = sm.PastLengths(tok, rows, 30)
    assert sm.simulate(rows[-3:], past, FakeBackend(tok, ["x "]), tok, tmp_path, n_sims=2, max_minutes=0, **SMALL)["speeches"] == 0
    assert not list(tmp_path.iterdir())
    sm.simulate(rows[-1:], past, FakeBackend(tok, ["x "]), tok, tmp_path, n_sims=2, **SMALL)
    before = (tmp_path / "s11.jsonl.gz").read_bytes()
    b = FakeBackend(tok, ["y "])
    assert sm.simulate(rows[-3:], past, b, tok, tmp_path, n_sims=2, max_active=2, **SMALL)["speeches"] == 2
    assert (tmp_path / "s11.jsonl.gz").read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["s10.jsonl.gz", "s11.jsonl.gz", "s9.jsonl.gz"]


def test_merged_checkpoint_equals_base_plus_adapter(tmp_path) -> None:
    peft = pytest.importorskip("peft")
    pytest.importorskip("accelerate")
    from transformers import AutoModelForCausalLM

    tiny_qwen().to(torch.bfloat16).save_pretrained(tmp_path / "base")
    byte_tokenizer().save_pretrained(tmp_path / "base")
    m = peft.get_peft_model(AutoModelForCausalLM.from_pretrained(tmp_path / "base", dtype=torch.bfloat16),
                            peft.LoraConfig(r=2, target_modules=["q_proj", "in_proj_qkv", "up_proj"], task_type="CAUSAL_LM"))
    for n, p in m.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.3)
    m.save_pretrained(tmp_path / "adapter")
    path = sm.merge_adapter(str(tmp_path / "base"), str(tmp_path / "adapter"), tmp_path / "merged")
    ids = torch.arange(40)[None]
    with torch.no_grad():
        want, got, base = (x.eval()(input_ids=ids).logits.float() for x in (
            m, AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16), AutoModelForCausalLM.from_pretrained(tmp_path / "base", dtype=torch.bfloat16)))
    assert (want - got).abs().max() < 0.2 * (want - base).abs().max()
    with pytest.raises(SystemExit):
        sm.merge_adapter("another model", str(tmp_path / "adapter"), tmp_path / "merged")


def test_simulate_command_with_an_adapter(tmp_path) -> None:
    peft = pytest.importorskip("peft")
    pytest.importorskip("accelerate")
    tiny_qwen().save_pretrained(tmp_path / "base")
    byte_tokenizer().save_pretrained(tmp_path / "base")
    peft.get_peft_model(tiny_qwen(), peft.LoraConfig(r=2, target_modules=["q_proj"], task_type="CAUSAL_LM")).save_pretrained(tmp_path / "adapter")
    (tmp_path / "s.jsonl").write_text("".join(json.dumps(r) + "\n" for r in corpus()[1:]))
    (tmp_path / "h.jsonl").write_text(json.dumps(corpus()[0]) + "\n")
    (tmp_path / "ids.txt").write_text("s3\ns7\n")
    cmd = ["--speeches", str(tmp_path / "s.jsonl"), "--history", str(tmp_path / "h.jsonl"), "--model-id", str(tmp_path / "base"), "--adapter",
           str(tmp_path / "adapter"), "--out-dir", str(tmp_path / "out"), "--doc-ids", str(tmp_path / "ids.txt"), "--min-words", "20", "--n-sims", "2"]
    sm.main([*cmd, "--dry-run"])
    assert not (tmp_path / "out").exists()
    sm.main([*cmd, "--backend", "torch"])
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["run.json", "s3.jsonl.gz", "s7.jsonl.gz"]
    assert len(read(tmp_path / "out" / "s3.jsonl.gz")) == 2
    with pytest.raises(SystemExit, match="seed"):
        sm.main([*cmd, "--backend", "torch", "--seed", "1"])


def test_speeches_are_picked_evenly_or_by_id() -> None:
    rows = corpus()
    assert [r["doc_id"] for r in sm.pick_speeches(rows, n=3, min_words=30)] == ["s0", "s6", "s11"]
    assert [r["doc_id"] for r in sm.pick_speeches(rows, doc_ids=["s4", "s2"])] == ["s4", "s2"]
    assert sm.pick_speeches(rows, n=3, min_words=40)[0]["doc_id"] == "s10" and not sm.pick_speeches(rows, n=3, genres=["SPEECH"])


# ---------------------------------------------------------------- score.py


def test_labels_use_whole_words_aliases_and_min_count(tmp_path) -> None:
    (tmp_path / "t.json").write_text(json.dumps([{"term": "China", "aliases": ["chinese"]}, {"term": "China", "aliases": ["Chinese"], "min_count": 3},
                                                 {"term": "U.S."}, {"term": "sleepy joe"}]))
    terms = sc.load_terms(tmp_path / "t.json")
    assert [t["name"] for t in terms] == ["China", "China x3", "U.S.", "sleepy joe"]
    y = sc.mention_matrix(["CHINA, china and the Chinese.", "Chinatown in the U.S. is nice", "Sleepy Joe"], terms)
    assert y.astype(int).tolist() == [[1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    (tmp_path / "bank.json").write_text(json.dumps({"keywords": [{"keyword": "wars", "aliases": ["war", "wars"], "train_doc_hits": 3}]}))
    assert sc.mention_matrix(["the war is over"], sc.load_terms(tmp_path / "bank.json")).tolist() == [[True]]


def test_mention_rates_support_min_count() -> None:
    m = MentionRates([{"speech_date": f"2025-01-0{i}", "genre": "RALLY", "trump_text": "tax " * i} for i in range(1, 5)])
    row = {"keyword": "tax", "speech_date": "2025-02-01", "genre": "RALLY"}
    assert m(row)["rate_all"] == pytest.approx(5 / 6) and m({**row, "min_count": 3})["rate_all"] == pytest.approx(3 / 6)


def test_walk_forward_uses_only_earlier_speeches() -> None:
    rng = np.random.default_rng(0)
    x, days = rng.normal(size=(10, 6, 2)), [f"2026-04-{d:02d}" for d in (1, 2, 3, 4, 5, 6, 7, 7, 8, 9)]
    y = (x[..., 0] + rng.normal(size=(10, 6)) > 0).astype(float)
    a = sc.walk_forward(x, y, days, min_speeches=4)
    assert np.isnan(a[:4]).all() and np.isfinite(a[4:]).all()
    y2 = y.copy()
    y2[6:] = 1 - y2[6:]  # labels of the 7th and later
    b = sc.walk_forward(x, y2, days, min_speeches=4)
    assert np.array_equal(a[4:8], b[4:8]) and not np.allclose(a[8:], b[8:])  # both speeches of the 7th are unaffected


def _world(n=40, m=64, seed=0, informed=True):
    """Two terms said in half of all speeches at random. Informed simulations contain exactly the terms that will be said."""
    rng = np.random.default_rng(seed)
    text = lambda s: "we talk a lot today " * 3 + " ".join(w for w, k in zip(("golf", "wind"), s) if k)
    speeches, sims = [], {}
    for i in range(3 * n):
        said = rng.random(2) < 0.5
        day = np.datetime64("2025-01-01") + np.timedelta64(3 * i, "D")
        speeches.append({"doc_id": f"d{i}", "genre": "RALLY", "speech_date": str(day), "trump_text": text(said)})
        if i >= 2 * n:
            sims[f"d{i}"] = [{"doc_id": f"d{i}", "sim": j, "target_len": 5, "n_tokens": 5, "text": text(said if informed else rng.random(2) < 0.5)} for j in range(m)]
    terms = [{"name": w, "keyword": w, "aliases": [w], "min_count": 1} for w in ("golf", "wind")]
    return speeches[: 2 * n], speeches[2 * n :], sims, terms


def test_report_on_a_case_with_a_known_answer(capsys) -> None:
    past, now, sims, terms = _world()
    r, rows = sc.evaluate(now, terms, past, sims, min_words=5)
    assert r["n_pairs"] == 80 == len(rows) and r["n_sims"] == 64
    a, w = r["all_speeches"], r["walk_forward"]
    assert a["sims"]["brier"] == pytest.approx((0.5 / 65) ** 2, abs=1e-5) and a["rates"]["brier"] == pytest.approx(0.25, abs=0.03)
    assert a["sims"]["gain_vs_rates"]["ci_lo"] > 0.2
    assert w["n_speeches"] == 32 and w["combined"]["gain_vs_rates_refit"]["ci_lo"] > 0.15
    assert r["by_n_sims"]["16"]["sims_gain_vs_rates"]["mean"] == pytest.approx(a["rates"]["brier"] - (0.5 / 17) ** 2, abs=1e-4)
    assert set(r["by_n_sims"]) == {"16", "32", "64"} and sum(b["n"] for b in r["by_frequency"]) == 80
    assert rows[0]["combined"] is None and rows[-1]["combined"] is not None
    sc.print_report(r)
    assert "40 speeches x 2 terms" in capsys.readouterr().out


def test_uninformed_simulations_do_not_win() -> None:
    past, now, sims, terms = _world(informed=False)
    r, _ = sc.evaluate(now, terms, past, sims, min_words=5)
    assert abs(r["all_speeches"]["sims"]["gain_vs_rates"]["mean"]) < 0.02 and r["walk_forward"]["combined"]["gain_vs_rates_refit"]["ci_lo"] < 0


def test_fit_only_speeches_train_the_combiner_but_are_not_scored() -> None:
    past, now, sims, terms = _world()
    r, rows = sc.evaluate(now[20:], terms, past, sims, fit_only=now[:20], min_words=5)
    assert r["n_speeches"] == r["walk_forward"]["n_speeches"] == 20 and {x["doc_id"] for x in rows} == {s["doc_id"] for s in now[20:]}


def test_repeated_text_is_visible_by_position() -> None:
    d = sc.text_drift([" ".join(f"w{i}" for i in range(1000)) + " " + "we will win so much " * 200])
    assert [x["words_from"] for x in d] == [0, 1000] and d[0]["repeated_4grams"] == 0 and d[0]["distinct_words"] == 1
    assert d[1]["repeated_4grams"] > 0.98 and d[1]["distinct_words"] < 0.01


def test_command_line_from_files(tmp_path, capsys) -> None:
    past, now, sims, terms = _world(n=20, m=8)
    dump = lambda name, rs: (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in rs))
    dump("past.jsonl", past); dump("now.jsonl", now)
    (tmp_path / "terms.json").write_text(json.dumps([{"term": "golf"}, {"term": "wind"}]))
    (tmp_path / "sims").mkdir()
    for d, rs in sims.items():
        with gzip.open(tmp_path / "sims" / f"{d}.jsonl.gz", "wt", encoding="utf-8") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rs))
    base = ["--speeches", str(tmp_path / "now.jsonl"), "--history", str(tmp_path / "past.jsonl"), "--terms", str(tmp_path / "terms.json"), "--min-words", "5"]
    sc.main([*base, "--sims", str(tmp_path / "sims"), "--out", str(tmp_path / "r.json")])
    sc.main([*base, "--out", str(tmp_path / "rates.json")])
    assert json.loads((tmp_path / "r.json").read_text())["n_sims"] == 8 and "sims" not in json.loads((tmp_path / "rates.json").read_text())["all_speeches"]
    assert len((tmp_path / "r.rows.jsonl").read_text().splitlines()) == 40 and "Brier" in capsys.readouterr().out
