from __future__ import annotations

import argparse
import copy

import numpy as np
import pytest

from slf.rl.keyword_pilot import (
    KeywordForecaster, MentionRates, brier_rewards, context_text, grpo_prompt, parse_prob, pick_rows,
)


def _row(**kw):
    r = {"keyword": "china", "aliases": ["china", "chinese"], "genre": "RALLY", "speech_date": "2025-01-10",
         "context_header": "[EVENT_META]\nDATE: x\n[/EVENT_META]\n[RECENT_POSTS]\n" + "\n".join(
             f"<TWITTER> [2025-01-0{i}T00:00:00Z] post{i} " + "z" * 300 for i in range(1, 10)) + "\n[/RECENT_POSTS]",
         "prefix_text": "thank you", "label": 1, "doc_id": "d", "task_id": "t",
         "rates": {"rate_all": .5, "rate_genre": .5, "rate_last30": .5, "rate_last10": .5}}
    return {**r, **kw}


def test_rates_use_only_earlier_days_and_whole_words() -> None:
    sp = [("2025-01-01", "chinese steel"), ("2025-01-02", "chinatown"), ("2025-01-10", "china"), ("2025-02-01", "china")]
    m = MentionRates([{"speech_date": d, "genre": "RALLY", "trump_text": t} for d, t in sp])
    assert m(_row())["rate_all"] == pytest.approx((1 + 1) / (2 + 2))
    assert m(_row(speech_date="2025-03-01"))["rate_all"] == pytest.approx((3 + 1) / (4 + 2))


def test_prompt_keeps_newest_posts_and_answer_parsing() -> None:
    txt = context_text(_row(), max_post_chars=700)
    assert "post9" in txt and "post1 " not in txt and "[/RECENT_POSTS]" in txt and "[EVENT_META]" in txt
    assert grpo_prompt(_row()).endswith("Reason:")
    assert parse_prob(" common. PROB: 0.85\n\nTerm") == (0.85, 19)
    assert parse_prob("PROB: 1")[0] == 0.99 and parse_prob("PROB: 45")[0] is None and parse_prob("maybe")[0] is None
    assert brier_rewards([0.9, 0.1, None], 1.0).tolist() == pytest.approx([-0.01, -0.81, -1.0])


def test_rows_spread_over_speeches_and_labels() -> None:
    rows = [_row(doc_id=f"d{i % 10}", label=(i // 10) % 2, task_id=str(i)) for i in range(200)]
    got = pick_rows(rows, 40, 0)
    assert len({r["task_id"] for r in got}) == 40
    assert {sum(r["doc_id"] == f"d{i}" for r in got) for i in range(10)} == {4}
    assert sum(r["label"] for r in got) == 20


@pytest.mark.parametrize("method", ["grpo", "bce"])
def test_training_moves_only_the_keyword_adapter(tmp_path, method) -> None:
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    t = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}, merges=[]))
    t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=t, pad_token="!", eos_token='"')
    torch.manual_seed(0)
    base = transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=256, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        max_position_embeddings=4096))
    peft.get_peft_model(copy.deepcopy(base), peft.LoraConfig(target_modules=["q_proj"], task_type="CAUSAL_LM")).save_pretrained(str(tmp_path))
    fc = KeywordForecaster(base, tok, str(tmp_path), method, max_len=300)
    before = {n: p.detach().clone() for n, p in fc.model.named_parameters()}
    opt = torch.optim.AdamW(fc.trainable, lr=1e-2)
    args = argparse.Namespace(group_size=3, max_new_tokens=8, micro_batch=2, kl_beta=0.02, adv_floor=0.1)
    if method == "grpo":  # an untrained model never writes PROB, so script the samples
        ids = fc.encode(grpo_prompt(_row()))
        comps = [(" PROB: 0.9", 0.9), (" no PROB: 0.2", 0.2), (" hm", None)]
        group = [{"ids": ids + tok.encode(s), "prompt_len": len(ids), "prob": p} for s, p in comps]
        real_sample = fc.sample
        got = real_sample(["short", "a much longer prompt"], 2, 5, 1.0)
        assert [len(g) for g in got] == [2, 2] and got[0][0]["ids"][:5] == fc.encode("short")
        fc.sample = lambda prompts, *a: [[dict(c) for c in group] for _ in prompts]
        with torch.no_grad():
            lp = [float(fc.completion_logprob(group, 1.0)[0])]
            solo = float(fc.completion_logprob(group[:1], 1.0)[0])
        assert lp[0] == pytest.approx(solo, abs=1e-3)  # padding does not change the score
    fc.train_step([_row(), _row(label=0)], opt, args)
    changed = {n for n, p in fc.model.named_parameters() if not torch.equal(p, before[n])}
    assert changed and all(".kw." in n for n in changed)


def test_sampling_cuts_right_after_the_answer(tmp_path) -> None:
    class Tok:
        pad_token_id = 0
        def encode(self, s, add_special_tokens=False): return [ord(c) for c in s]
        def decode(self, ids): return "".join(chr(i) for i in ids)
        def batch_decode(self, x): return [self.decode(r) for r in x.tolist()]

    torch = pytest.importorskip("torch")

    class Model:
        def eval(self): pass
        def generate(self, input_ids, **kw):
            comp = torch.tensor([[ord(c) for c in " ok PROB: 0.75\nTerm: x"]])
            return torch.cat([input_ids, comp], 1)

    fc = KeywordForecaster.__new__(KeywordForecaster)
    fc.tok, fc.model, fc.max_len, fc.device = Tok(), Model(), 50, "cpu"
    got = fc.sample(["hello"], 1, 30, 1.0)[0][0]
    assert got["prob"] == 0.75 and got["text"] == " ok PROB: 0.75"
    assert np.array(got["ids"][got["prompt_len"] :]).tolist() == [ord(c) for c in " ok PROB: 0.75"]


def test_interrupted_run_reuses_only_matching_predictions(tmp_path) -> None:
    import json

    from slf.rl.keyword_pilot import load_saved_predictions

    f = tmp_path / "p.jsonl"
    f.write_text("".join(json.dumps({"run": "a", "set": "dev", "task_id": t, "label": 1, "rates": .1, "before": b, "last+rates": .5}) + "\n"
                         for t, b in (("x", .3), ("y", .4))))
    rows = {"dev": [{"task_id": "x"}, {"task_id": "y"}]}
    preds = {"dev": {"rates": np.array([.9, .9])}}
    load_saved_predictions(f, rows, preds, "other settings")
    assert set(preds["dev"]) == {"rates"}
    load_saved_predictions(f, rows, preds, "a")
    assert preds["dev"]["before"].tolist() == [.3, .4] and set(preds["dev"]) == {"rates", "before"}
    preds = {"dev": {}}
    load_saved_predictions(f, {"dev": rows["dev"][::-1]}, preds, "a")
    assert preds == {"dev": {}}
