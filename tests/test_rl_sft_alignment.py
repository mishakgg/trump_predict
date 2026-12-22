"""RL reward prompts must be token-for-token what SFT trains on, scoring only TRUMP words."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from slf.data.build_corpus import format_context_header
from slf.rl.reward import encode_rl_query, format_sft_aligned_rl_prompt, prompt_cache_key
from slf.rl.states import cut_speech_into_states
from slf.training.sft_lora import IGNORE_INDEX, prepare_speech_chunks

POSTS = [
    {"platform": "TRUTH_SOCIAL", "created_at_utc": "2025-05-01T10:00:00Z", "text": "Tariffs are working! " * 40},
    {"platform": "TWITTER", "created_at_utc": "2025-05-02T11:00:00Z", "text": "See you all in Ohio."},
]
ITEMS = [
    {"item_id": f"p{i}", "source": p["platform"].lower(), "timestamp": p["created_at_utc"], "text": p["text"]}
    for i, p in enumerate(POSTS)
]


def _record(posts=POSTS, n_turns: int = 30, answer_words: int = 60) -> dict:
    turns = []
    for t in range(n_turns):
        turns.append({"speaker": "OTHER", "text": f"Mr. President, question {t} about reporter{t}?"})
        words = [f"answer{t}x{i}" for i in range(answer_words)]
        # Turns with internal paragraph breaks, like the parsed transcripts
        turns.append({"speaker": "TRUMP", "text": " ".join(words[:30]) + ".\n\n" + " ".join(words[30:]) + "."})
    header = format_context_header("2025-05-03", "2025-05-03T18:00:00Z", "PRESS_CONF", "Ohio", "News Conference", posts)
    return {
        "doc_id": "d1", "speech_date": "2025-05-03", "speech_timestamp_utc": "2025-05-03T18:00:00Z",
        "has_exact_time": True, "genre": "PRESS_CONF", "location": "Ohio", "title": "News Conference",
        "context_header": header, "turns": turns,
        "trump_text": "\n\n".join(t["text"] for t in turns if t["speaker"] == "TRUMP"),
    }


@pytest.fixture(scope="module")
def tok():
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    t = tokenizers.Tokenizer(tokenizers.models.BPE())
    t.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = tokenizers.decoders.ByteLevel()
    rec = _record()
    t.train_from_iterator(
        [rec["context_header"], rec["trump_text"], "\n[OTHER]: Mr. President \n[TRUMP]: "] * 3,
        tokenizers.trainers.BpeTrainer(
            vocab_size=600, special_tokens=["<eos>"], initial_alphabet=tokenizers.pre_tokenizers.ByteLevel.alphabet()
        ),
    )
    return transformers.PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<eos>", pad_token="<eos>")


def test_rl_query_equals_the_sft_token_sequence(tok) -> None:
    rec = _record()
    sft = prepare_speech_chunks([rec], tok, max_seq_len=10**6, max_header_tokens=10**5)[0]
    state = cut_speech_into_states(rec, split_name="rl_train")[0]
    header, spans = format_sft_aligned_rl_prompt(state, ITEMS)
    ids, scored, _ = encode_rl_query(tok, header, spans, 10**6)

    # Identical input tokens up to the end of the target, and only tokens SFT also supervises
    assert ids[: scored[-1] + 1] == sft.input_ids[: scored[-1] + 1]
    assert all(sft.labels[p] != IGNORE_INDEX for p in scored)
    supervised = [p for p in range(scored[0], scored[-1] + 1) if sft.labels[p] != IGNORE_INDEX]
    assert supervised == scored


def test_other_speakers_are_context_only(tok) -> None:
    states = cut_speech_into_states(_record(), split_name="rl_train")
    assert len(states) >= 2
    for st in states:
        spans = json.loads(st["target_spans_json"])
        scored_text = "".join(t for t, s in spans if s)
        assert any(not s and "Mr. President" in t for t, s in spans)  # questions stay visible
        assert "Mr. President" not in scored_text and "[TRUMP]" not in scored_text
        # Turns are scored back to back, so compare with whitespace removed
        assert "".join(scored_text.split()) == "".join(st["target_text"].split())
        assert len(st["target_text"].split()) == 288
        assert "\n\n" in st["prompt_prefix"] and "[OTHER]: " in st["prompt_prefix"]
        assert st["target_utf8_bytes"] == len(scored_text.encode("utf-8"))
        header, body = format_sft_aligned_rl_prompt(st, [])
        ids, scored, n_bytes = encode_rl_query(tok, header, body, 10**6)
        assert "".join(tok.decode([ids[p] for p in scored]).split()) == "".join(scored_text.split())
        assert n_bytes == st["target_utf8_bytes"]


def test_question_before_an_answer_goes_into_the_prefix() -> None:
    # Checkpoint 300 is the first word of a new TRUMP turn (60 words per answer)
    st = cut_speech_into_states(_record(), split_name="rl_train")[0]
    assert st["prompt_prefix"].endswith("about reporter5?\n[TRUMP]: ")
    assert json.loads(st["target_spans_json"])[0][0].startswith("answer5x0")


def test_long_other_turns_cannot_blow_up_the_window() -> None:
    rec = _record()
    long_turn = {"speaker": "OTHER", "text": " ".join(["statement"] * 3000)}
    rec["turns"].insert(14, long_turn)  # right after checkpoint 0's first 120 target words
    ids = [s["state_id"] for s in cut_speech_into_states(rec, split_name="rl_train")]
    assert "d1__s00" not in ids and "d1__s01" in ids  # too little left to score; later ids are stable


def test_overlong_queries_drop_the_oldest_prefix_only(tok) -> None:
    st = cut_speech_into_states(_record(), split_name="rl_train")[1]
    header, spans = format_sft_aligned_rl_prompt(st, ITEMS)
    full, scored, n_bytes = encode_rl_query(tok, header, spans, 10**6)
    cap = len(full) - 200
    ids, pos, n_bytes2 = encode_rl_query(tok, header, spans, cap)
    n_head = len(tok.encode(header, add_special_tokens=False))
    assert len(ids) == cap and n_bytes == n_bytes2
    assert ids[:n_head] == full[:n_head] and ids[n_head:] == full[n_head + 200 :]
    assert [ids[p] for p in pos] == [full[p] for p in scored]
    with pytest.raises(ValueError, match="max_seq_len"):
        encode_rl_query(tok, header, spans, n_head + 50)


def test_old_states_and_stale_scores_are_rejected() -> None:
    with pytest.raises(KeyError, match="Rebuild"):
        format_sft_aligned_rl_prompt({"state_id": "s", "prefix_text": "a", "target_text": "b"}, [])
    spans = [("a", False), ("b", True)]
    assert prompt_cache_key(["x"], "h", spans) != prompt_cache_key(["x"], "h2", spans)
    assert prompt_cache_key(["x", "y"], "h", spans) == prompt_cache_key(["y", "x"], "h", spans)


def test_reward_service_matches_a_direct_computation(tok, tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    from slf.rl.reward import FrozenForecasterRewardService

    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(
        transformers.LlamaConfig(
            vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, max_position_embeddings=16384,
        )
    ).to(torch.bfloat16).eval()
    model.save_pretrained(str(tmp_path / "m"))
    tok.save_pretrained(str(tmp_path / "m"))
    svc = FrozenForecasterRewardService(
        model_id=str(tmp_path / "m"), adapter_path=None, model_tag="t", cache_path=tmp_path / "c.sqlite",
        batch_size=3, max_seq_len=16384,
    )
    st = cut_speech_into_states(_record(), split_name="rl_train")[0]
    queries = [(st, []), (st, ITEMS[:1]), (st, ITEMS)]  # different lengths, so batching pads
    got = svc.score_batch(queries)
    for (state, items), bpb in zip(queries, got):
        header, spans = format_sft_aligned_rl_prompt(state, items)
        ids, scored, n_bytes = encode_rl_query(tok, header, spans, 16384)
        with torch.no_grad():
            lp = torch.log_softmax(model(input_ids=torch.tensor([ids])).logits[0].float(), dim=-1)
        nll = -sum(float(lp[p - 1, ids[p]]) for p in scored)
        assert math.isclose(bpb, nll / (n_bytes * math.log(2.0)), rel_tol=5e-3)
    calls = svc.total_forward_calls
    assert svc.score_batch(queries) == got and svc.total_forward_calls == calls  # cached
    svc.close()


def test_v2_builder_recuts_eval_states_from_v1_speech_ids(tmp_path: Path) -> None:
    pd = pytest.importorskip("pandas")
    from slf.rl.candidates_v2 import build_rl_v2_dataset

    def _doc(doc_id: str, date: str, genre: str = "RALLY") -> dict:
        r = _record()
        r.update(doc_id=doc_id, speech_date=date, speech_timestamp_utc=f"{date}T18:00:00Z", genre=genre)
        return r

    corpus, proc, v1, out = (tmp_path / n for n in ("corpus", "proc", "v1", "out"))
    for d in (corpus, proc, v1 / "states"):
        d.mkdir(parents=True)
    split_docs = {
        "sft_train_v2.jsonl": [_doc("tr1", "2024-05-01"), _doc("hist", "2024-06-01")],
        "sft_val_v2.jsonl": [_doc("val", "2025-12-01")],
        "eval_prospective_v2.jsonl": [_doc("pro", "2026-04-01")],
    }
    for name, docs in split_docs.items():
        (corpus / name).write_text("\n".join(json.dumps(d) for d in docs), encoding="utf-8")
    posts = [
        {"post_id": f"{m}_{i}", "platform": "TRUTH_SOCIAL", "created_at_utc": f"{m}-{20 + i % 8}T0{i}:00:00Z",
         "text": " ".join(f"post{m}{i}w{j}" for j in range(12)), "engagement_z": 0.0}
        for m in ("2024-04", "2024-05", "2025-11", "2026-03")
        for i in range(9)
    ]
    pd.DataFrame(posts).to_parquet(corpus / "social_enriched.parquet")
    # v1 states in the OLD format: only their doc_ids may be reused
    for sp, did in (("rl_val_historical", "hist"), ("rl_val_chrono", "val"), ("rl_prospective_locked", "pro")):
        pd.DataFrame([{"state_id": f"{did}__s00", "doc_id": did, "prefix_text": "old", "target_text": "old"}]).to_parquet(
            v1 / "states" / f"{sp}.parquet"
        )
    build_rl_v2_dataset(processed_dir=proc, v2_corpus_dir=corpus, v1_rl_dir=v1, out_dir=out)
    for sp, did in (("rl_train", "tr1"), ("rl_val_historical", "hist"), ("rl_val_chrono", "val"), ("rl_prospective_locked", "pro")):
        df = pd.read_parquet(out / "states" / f"{sp}.parquet")
        assert set(df["doc_id"]) == {did} and len(df) >= 2
        for st in df.to_dict(orient="records"):
            format_sft_aligned_rl_prompt(st, [])
            assert st["target_text"] != "old" and st["pool_size"] >= 8
