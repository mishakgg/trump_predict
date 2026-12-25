from __future__ import annotations

import argparse
import json
import math

import pytest

from slf.baselines.frontier import FrontierEvaluator
from slf.eval import frontier_benchmark as fb


def _speech(i: int) -> dict:
    return {
        "doc_id": f"s{i}", "genre": "RALLY", "speech_date": f"2026-04-{i + 1:02d}",
        "context_header": "[EVENT_META]\nDATE: x\n[/EVENT_META]\n[RECENT_POSTS]\n"
        + "\n".join(f"<TRUTH_SOCIAL> [2026-04-01T0{j}:00:00Z] post{j} " + "z" * 400 for j in range(9)) + "\n[/RECENT_POSTS]",
        "turns": [{"speaker": "OTHER", "text": "reporterword " * 30}, {"speaker": "TRUMP", "text": " ".join(f"alpha beta{chr(97 + j % 26)}," for j in range(80))},
                  {"speaker": "OTHER", "text": "secret question"}, {"speaker": "TRUMP", "text": "short answer"}],
    }


def test_questions_are_fixed_spread_and_do_not_show_the_answer() -> None:
    sp = [_speech(i) for i in range(6)]
    a, b = fb.build_questions(sp, 15), fb.build_questions(sp[::-1], 15)
    assert a == b and len({q["qid"] for q in a}) == 15
    assert len({q["doc_id"] for q in a[:6]}) == 6
    full = "".join(s.text for s in fb.build_speech_segments(sp[0], include_context=False))
    for q in a:
        t = q["full"]["transcript"]
        assert full.startswith(t) and fb.normalize_word(full[len(t) :].split()[0]) == q["target"]
        assert "reporterword" != q["target"] and "secret" not in t
        assert t.endswith(q["matched"]["transcript"])


def test_matched_header_keeps_the_newest_posts() -> None:
    h = fb.short_header(_speech(0)["context_header"])
    assert "post8" in h and "post4" in h and "post3" not in h and h.endswith("[/RECENT_POSTS]") and "DATE: x" in h


def test_split_words_are_joined_and_spellings_merged() -> None:
    lp = math.log
    cands = [([" immig", "ration", " is"], [lp(.3), lp(.9), lp(.5)]), ([" the", " best"], [lp(.2), lp(.9)]), ([" The", " x"], [lp(.15), lp(.1)]),
             ([" don", "'t", " know"], [lp(.1), lp(1.), lp(.1)])]
    assert fb.rank_words(cands) == ["the", "immigration", "don't"]


def _args(tmp_path, **kw):
    d = dict(dir=tmp_path, limit=None, provider="openai", model_id="m", name="m", max_tokens_total=0, workers=4,
             max_usd=0.0, price_in=0.0, price_out=0.0, reasoning_effort=None, max_output_tokens=fb.MAX_OUTPUT_TOKENS)
    return argparse.Namespace(**{**d, **kw})


def test_api_never_passes_the_cap_and_resumes_from_cache(tmp_path) -> None:
    fb.write_jsonl(tmp_path / "questions.jsonl", fb.build_questions([_speech(i) for i in range(6)], 40))
    calls = []

    def fake(req):
        calls.append(1)
        return json.dumps({"top5": ["alpha", "b", "c", "d", "e"]}), fb.pessimistic_tokens(req) - 80, 20

    ev = lambda: FrontierEvaluator("openai", "m", cache_path=tmp_path / "cache_m.jsonl", provider_fn=fake)
    one = fb.run_api(_args(tmp_path, max_tokens_total=8000), ev())
    assert 0 < one["answered"] < 40 and one["tokens_used"] <= 8000
    n = len(calls)
    two = fb.run_api(_args(tmp_path, max_tokens_total=8000), ev())
    assert two["tokens_used"] <= 8000 and len(calls) - n <= 1 and two["answered"] >= one["answered"]


def test_dollar_cap_holds_even_when_every_call_uses_all_its_output(tmp_path) -> None:
    fb.write_jsonl(tmp_path / "questions.jsonl", fb.build_questions([_speech(i) for i in range(6)], 40))
    spent = []

    def fake(req):
        i, o = fb.pessimistic_tokens(req) - req.max_tokens, req.max_tokens
        spent.append((i * 2 + o * 10) / 1e6)
        return json.dumps({"top5": ["alpha"]}), i, o

    kw = dict(max_usd=0.1, price_in=2.0, price_out=10.0, max_output_tokens=1000)
    ev = lambda: FrontierEvaluator("openai", "m", cache_path=tmp_path / "cache_m.jsonl", provider_fn=fake, reasoning_effort="low")
    one = fb.run_api(_args(tmp_path, **kw), ev())
    assert 0 < one["answered"] < 40 and sum(spent) <= 0.1 and sum(spent) <= one["usd_used"] + 1e-4 and one["usd_used"] <= 0.1
    fb.run_api(_args(tmp_path, **kw), ev())
    assert sum(spent) <= 0.1  # a rerun does not get a new budget
    with pytest.raises(SystemExit):
        fb.run_api(_args(tmp_path, max_usd=1.0), ev())


def test_reasoning_models_get_effort_and_no_temperature(tmp_path) -> None:
    from types import SimpleNamespace as N
    seen = {}

    def create(**kw):
        seen.update(kw)
        return N(choices=[N(message=N(content="{}"))], usage=N(prompt_tokens=1, completion_tokens=1))

    pytest.importorskip("openai")
    ev = FrontierEvaluator("openai", "gpt-6.2-sol", cache_path=tmp_path / "c.jsonl", reasoning_effort="low")
    ev._client, ev._get_api_key = N(chat=N(completions=N(create=create))), lambda: "x"
    ev._call_live_provider(fb.FrontierRequest("next_word", "openai", "gpt-6.2-sol", "s", "u", 0.0, 1000))
    assert seen["reasoning_effort"] == "low" and seen["max_completion_tokens"] == 1000 and "temperature" not in seen and "max_tokens" not in seen


def test_api_errors_hide_the_key_and_stop(tmp_path) -> None:
    fb.write_jsonl(tmp_path / "questions.jsonl", fb.build_questions([_speech(i) for i in range(6)], 40))

    def fail(req):
        raise ValueError("401 bad key sk-proj-abc_123-xyz")

    ev = FrontierEvaluator("openai", "m", cache_path=tmp_path / "c.jsonl", provider_fn=fail, max_retries=0)
    with pytest.raises(SystemExit) as e:
        fb.run_api(_args(tmp_path, max_tokens_total=10**6, workers=1), ev)
    assert "sk-proj" not in str(e.value) and "sk-proj" not in (tmp_path / "usage_m.json").read_text()


def test_report_compares_on_common_questions(tmp_path) -> None:
    qs = fb.build_questions([_speech(i) for i in range(6)], 12)
    fb.write_jsonl(tmp_path / "questions.jsonl", qs)
    fb.write_jsonl(tmp_path / "answers_27b_sft.jsonl", [{"qid": q["qid"], "top5": [q["target"]]} for q in qs])
    fb.write_jsonl(tmp_path / "answers_gpt.jsonl", [{"qid": q["qid"], "top5": ["zzz", q["target"]]} for q in qs[:6]])
    r = fb.make_report(tmp_path, "27b_sft")["arms"]["gpt"]
    assert r["n"] == r["common"]["n"] == 6 and r["top1"] == 0 and r["top5"] == 1 and r["common"]["ref_minus_arm_top1"]["mean"] == 1


def test_shared_prompt_cache_matches_scoring_each_candidate_from_scratch(monkeypatch) -> None:
    """On the real architecture (linear + full attention layers), copying the cache must not change anything."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers.models.qwen3_5")
    from transformers import PreTrainedTokenizerFast, Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    t = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}, merges=[]))
    t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, pad_token="!", eos_token='"')
    torch.manual_seed(0)
    lm = Qwen3_5ForCausalLM(Qwen3_5TextConfig(
        vocab_size=256, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
        head_dim=16, linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16, linear_value_head_dim=16)).float().eval()
    assert "linear_attention" in lm.config.layer_types and "full_attention" in lm.config.layer_types
    seen = {}
    monkeypatch.setattr(fb, "rank_words", lambda c, k=5: seen.setdefault("c", c) and [])
    fb.predict_words(lm, tok, "Thank you very much, it is great")
    ids = tok.encode("Thank you very much, it is great")
    assert len(seen["c"]) > 3
    with torch.no_grad():
        for texts, lps in seen["c"]:
            seq = list(ids)
            for text, lp in zip(texts, lps):
                full = torch.log_softmax(lm(input_ids=torch.tensor([seq]), use_cache=False).logits[0, -1].float(), -1)
                match = [i for i in range(256) if abs(float(full[i]) - lp) < 1e-3 and tok.decode([i]) == text]
                assert match, (text, lp)
                seq.append(match[0])
