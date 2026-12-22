"""The RL report must separate speeches the forecaster trained on, and compare with its own SFT header."""

from __future__ import annotations

import json

import pytest

from slf.rl.eval import evaluate_selectors
from slf.rl.reward import format_sft_aligned_rl_prompt

HEADER = "[EVENT_META]\nDATE: x\n[/EVENT_META]\n[RECENT_POSTS]\n<TWITTER> [2025-12-01T00:00:00Z] hi\n[/RECENT_POSTS]"


class _Tok:
    def encode(self, text, add_special_tokens=False):
        return text.split()


class _Service:
    """Items help by 0.02 on in-sample speeches and hurt by 0.01 on held-out ones."""

    tokenizer = _Tok()

    def score_batch(self, queries):
        out = []
        for st, items in queries:
            if st.get("header_override") is not None:
                out.append(0.75)
            else:
                delta = -0.02 if st["year_bucket"] == "2016-2019" else 0.01
                out.append(0.76 + (delta if any(i["source"] == "news_headline" for i in items) else 0.0))
        return out


class _NewsPolicy:
    def eval(self):
        pass

    def select_topk(self, state, pool, k):
        return [i for i, it in enumerate(pool) if it["source"] == "news_headline"][:k]


def _state(i: int, bucket: str) -> dict:
    return {
        "state_id": f"{bucket}{i}", "doc_id": f"{bucket}{i}", "year_bucket": bucket, "event_meta": "[EVENT_META]\n[/EVENT_META]",
        "prompt_prefix": "a b", "target_spans_json": json.dumps([[" c d", True]]), "sft_context_header": HEADER,
    }


def _report(states):
    pool = [{"item_id": f"p{i}", "source": "twitter", "timestamp": f"2025-01-0{i+1}", "text": "x"} for i in range(4)]
    pool += [{"item_id": f"n{i}", "source": "news_headline", "timestamp": f"2025-01-0{i+1}", "text": "y"} for i in range(4)]
    return evaluate_selectors(
        service=_Service(), states=states, pools_map={s["doc_id"]: {"candidates": pool} for s in states},
        k_values=[4], policies={"pol": (_NewsPolicy(), 4)},
    )


def test_gain_on_training_speeches_cannot_pass_the_gate() -> None:
    states = [_state(i, "2016-2019") for i in range(8)] + [_state(i, "2025-2026_val") for i in range(4)]
    rep = _report(states)
    pol = rep["policies"]["pol"]
    assert pol["gain_over_recent"]["mean"] == pytest.approx(0.01)
    assert pol["gain_over_recent_heldout"]["mean"] == pytest.approx(-0.01)
    assert pol["gain_over_recent_heldout"]["n_speeches"] == rep["n_speeches_heldout"] == 4
    assert pol["decision_gate"]["passes_gate"] is False


def test_sft_header_is_scored_as_its_own_baseline() -> None:
    rep = _report([_state(i, "2025-2026_val") for i in range(3)])
    assert rep["sft_header"]["mean_bpb_heldout"] == pytest.approx(0.75)
    assert rep["by_k"]["4"]["most_recent"]["gain_over_sft_header_heldout"]["mean"] == pytest.approx(-0.01)


def test_header_override_replaces_the_header_only() -> None:
    st = _state(0, "2025-2026_val")
    plain, spans = format_sft_aligned_rl_prompt(st, [])
    header, spans2 = format_sft_aligned_rl_prompt({**st, "header_override": HEADER + "\n\n"}, [])
    assert header == HEADER + "\n\n" and spans2 == spans and header != plain
    with pytest.raises(ValueError):
        format_sft_aligned_rl_prompt({**st, "header_override": HEADER}, [{"item_id": "a", "text": "t"}])
