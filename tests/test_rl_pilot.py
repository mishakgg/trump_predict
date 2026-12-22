"""CPU unit tests for the Arm A RL Context-Selection Pilot (`slf.rl`)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from slf.rl.candidates import CandidatePoolBuilder, audit_pools_strict
from slf.rl.eval import check_arm_a_decision_gate, select_most_recent_k
from slf.rl.policy import compute_grpo_group_advantages
from slf.rl.reward import (
    RewardCache,
    canonical_subset_key,
    format_sft_aligned_rl_prompt,
    speech_cluster_bootstrap_ci,
)
from slf.rl.states import cut_speech_into_states


def test_strict_prior_day_candidate_pool_and_audit():
    social_df = pd.DataFrame(
        [
            {"post_id": "p1", "platform": "TRUTH_SOCIAL", "created_at_utc": "2025-05-01T10:00:00Z", "text": "Great rally in Michigan coming up soon!"},
            {"post_id": "p2", "platform": "TRUTH_SOCIAL", "created_at_utc": "2025-05-02T23:59:00Z", "text": "Tariffs will protect American auto workers!"},
            # Same-day post MUST be excluded by strictly-prior-day filter!
            {"post_id": "p_same_day", "platform": "TRUTH_SOCIAL", "created_at_utc": "2025-05-03T01:00:00Z", "text": "Same day leak post should never appear!"},
            # Future post MUST be excluded!
            {"post_id": "p_future", "platform": "TRUTH_SOCIAL", "created_at_utc": "2025-05-04T09:00:00Z", "text": "Future post after speech!"},
        ]
    )
    speeches = [
        {"doc_id": "sp_prev", "speech_date": "2025-04-20", "genre": "RALLY", "location": "Detroit, Michigan", "title": "Previous Rally", "trump_text": " ".join(["Michigan"] * 120)},
        {"doc_id": "sp_cur", "speech_date": "2025-05-03", "genre": "RALLY", "location": "Grand Rapids, Michigan", "title": "Current Rally", "trump_text": " ".join(["America"] * 120)},
    ]
    builder = CandidatePoolBuilder(social_df, speeches)
    pool = builder.build_pool_for_speech(speeches[1])
    ids = {it["item_id"] for it in pool}
    assert "p1" in ids and "p2" in ids and "sp_sp_prev" in ids
    assert "p_same_day" not in ids
    assert "p_future" not in ids

    audit = audit_pools_strict({"sp_cur": {"speech_date": "2025-05-03", "candidates": pool}})
    assert audit["audit_passed"] is True
    assert audit["leakage_violations"] == 0


def test_prompt_always_sorts_items_in_timestamp_order():
    state = {
        "speech_date": "2025-05-03",
        "speech_timestamp_utc": "2025-05-03T00:00:00Z",
        "genre": "RALLY",
        "location": "Michigan",
        "title": "Test Rally",
        "event_meta": "[EVENT_META]\nDATE: 2025-05-03\n[/EVENT_META]",
        "prompt_prefix": "[TRUMP]: Hello Michigan",
        "target_spans_json": '[[" we love our auto workers", true]]',
    }
    # Pass out-of-order selection
    items = [
        {"item_id": "b", "source": "truth_social", "timestamp": "2025-05-02T12:00:00Z", "text": "Second post"},
        {"item_id": "a", "source": "truth_social", "timestamp": "2025-05-01T08:00:00Z", "text": "First post"},
    ]
    header, spans = format_sft_aligned_rl_prompt(state, items)
    assert header.index("First post") < header.index("Second post")
    assert spans == [("[TRUMP]: Hello Michigan", False), (" we love our auto workers", True)]

    header_empty, _ = format_sft_aligned_rl_prompt(state, [])
    assert "<NO_RECENT_POSTS>" in header_empty


def test_grpo_advantages_and_decision_gate_and_cache(tmp_path: Path):
    adv = compute_grpo_group_advantages([0.01, 0.02, 0.03, 0.04])
    assert abs(sum(adv)) < 1e-6
    assert adv[-1] > adv[0]
    assert compute_grpo_group_advantages([0.05, 0.05, 0.05]) == [0.0, 0.0, 0.0]

    # Cache round-trip
    cache = RewardCache(tmp_path / "c.sqlite")
    key = canonical_subset_key(["b", "a"])
    assert key == "a|b"
    cache.put_many([("4b", "s1", key, 0.742)])
    assert math.isclose(cache.get("4b", "s1", "a|b"), 0.742)
    cache.close()

    # Speech bootstrap CI
    ci = speech_cluster_bootstrap_ci(["sp1", "sp1", "sp2", "sp2", "sp3", "sp3"], [0.01, 0.012, 0.008, 0.011, 0.009, 0.010])
    assert ci["ci_lo"] > 0.0 and ci["n_speeches"] == 3

    # Decision gate: only held-out speeches decide
    eras = {"2016-2019": {"mean": 0.006}, "2020-2022": {"mean": 0.004}, "2023-2025": {"mean": -0.001}}
    good = {"mean": 0.007, "ci_lo": 0.002, "ci_hi": 0.012, "n_speeches": 30}
    weak = {"mean": 0.003, "ci_lo": -0.001, "ci_hi": 0.007, "n_speeches": 30}

    def gate(overall, heldout, header=None):
        return check_arm_a_decision_gate(
            overall_gain_vs_recent=overall, by_year_bucket_vs_recent=eras,
            heldout_gain_vs_recent=heldout, heldout_gain_vs_sft_header=header,
        )

    assert gate(weak, good)["passes_gate"] is True
    in_sample_only = gate(good, weak)
    assert in_sample_only["passes_gate"] is False and in_sample_only["legacy_pooled_gate"]["passes_gate"] is True
    assert gate(good, good, header=weak)["passes_gate"] is False
    assert gate(good, {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n_speeches": 0})["passes_gate"] is False


def test_cut_speech_into_states():
    sp = {
        "doc_id": "d1",
        "speech_date": "2024-09-15",
        "genre": "RALLY",
        "trump_text": " ".join(f"word{i}" for i in range(3000)),
    }
    states = cut_speech_into_states(sp, split_name="rl_train")
    assert len(states) >= 4
    assert states[0]["year_bucket"] == "2023-2025"
    assert states[0]["target_utf8_bytes"] > 500


def test_rl_v2_features_hybrid_anchors_and_5source_pool():
    from slf.rl.candidates_v2 import CandidatePoolBuilderV2
    from slf.rl.policy_v2 import (
        NUM_STRUCTURED_FEATURES,
        extract_candidate_features,
        get_anchored_recent_indices,
    )

    social_df = pd.DataFrame(
        [
            {"post_id": "p1", "platform": "TRUTH_SOCIAL", "created_at_utc": "2025-05-01T10:00:00Z", "text": "Great rally in Michigan coming up soon!", "engagement_z": 1.2},
            {"post_id": "p2", "platform": "TRUTH_SOCIAL", "created_at_utc": "2025-05-02T22:00:00Z", "text": "Tariffs will protect American auto workers!", "engagement_z": 2.1},
            {"post_id": "p_leak", "platform": "TRUTH_SOCIAL", "created_at_utc": "2025-05-03T00:05:00Z", "text": "Same day leak post!", "engagement_z": 0.5},
        ]
    )
    dcpd_df = pd.DataFrame(
        [
            {"doc_id": "dcpd_off_1", "date_iso": "2025-05-02", "doc_type": "executive_order", "title": "Auto Tariffs Order", "locations": "Washington, DC", "text": "Executive Order on domestic auto manufacturing and steel tariffs."},
            {"doc_id": "dcpd_off_leak", "date_iso": "2025-05-03", "doc_type": "statement", "title": "Same day", "locations": "DC", "text": "Same day statement leak!"},
        ]
    )
    news_df = pd.DataFrame(
        [
            {"headline_id": "news_2025-05-02_00", "date_iso": "2025-05-02", "is_us_priority": True, "text": "United States announces new 25% tariff on imported steel and automobiles."},
            {"headline_id": "news_2025-05-03_00", "date_iso": "2025-05-03", "is_us_priority": True, "text": "Same day news leak!"},
        ]
    )
    speeches = [
        {"doc_id": "sp_prev", "speech_date": "2025-04-20", "genre": "RALLY", "location": "Detroit, Michigan", "title": "Detroit Rally", "trump_text": " ".join(["Michigan auto tariffs workers"] * 80)},
        {"doc_id": "sp_cur", "speech_date": "2025-05-03", "genre": "RALLY", "location": "Grand Rapids, Michigan", "title": "Grand Rapids Rally", "trump_text": " ".join(["America"] * 80)},
    ]
    builder = CandidatePoolBuilderV2(social_df=social_df, speech_records=speeches, dcpd_written_df=dcpd_df, news_df=news_df)
    pool = builder.build_pool_for_speech(speeches[1])
    sources = {it["source"] for it in pool}
    ids = {it["item_id"] for it in pool}
    assert {"truth_social", "prior_speech_excerpt", "dcpd_official", "news_headline"}.issubset(sources)
    assert "p_leak" not in ids and "dcpd_off_leak" not in ids and "news_2025-05-03_00" not in ids
    assert audit_pools_strict({"sp_cur": {"speech_date": "2025-05-03", "candidates": pool}})["audit_passed"] is True

    state = {"location": "Grand Rapids, Michigan", "prefix_text": "We love our Michigan auto workers and steel tariffs"}
    feats = extract_candidate_features(state, pool)
    assert feats.shape == (len(pool), NUM_STRUCTURED_FEATURES)
    assert np.isfinite(feats).all()

    anc = get_anchored_recent_indices(pool, anchor_recent_k=2)
    assert len(anc) == 2
    assert all(pool[i]["source"] == "truth_social" for i in anc)


def test_post_stage4_priorities_causality_and_dynamic_pool():
    from slf.rl.arm_c_keywords import compute_causal_historical_priors
    from slf.rl.candidates_v2 import CandidatePoolBuilderV2
    from slf.rl.dynamic_retrieval import build_dynamic_pool_for_state
    from slf.training.em_context_sft import format_em_multisource_header

    # 1. Causal historical priors must strictly use dates < speech_date
    tr = [
        {"doc_id": "d1", "speech_date": "2025-01-10", "genre": "RALLY", "keyword": "tariffs", "label": 1, "context_header": "tariffs news", "prefix_text": ""},
        {"doc_id": "d2", "speech_date": "2025-02-10", "genre": "RALLY", "keyword": "tariffs", "label": 0, "context_header": "", "prefix_text": ""},
    ]
    va = [{"doc_id": "d3", "speech_date": "2025-03-10", "genre": "RALLY", "keyword": "tariffs", "label": 1, "context_header": "tariffs", "prefix_text": "we love tariffs"}]
    te = [{"doc_id": "d4", "speech_date": "2025-04-10", "genre": "RALLY", "keyword": "tariffs", "label": 0, "context_header": "", "prefix_text": ""}]
    pr = compute_causal_historical_priors(tr, va, te)
    assert pr["train"].shape == (2, 9)
    assert pr["val"].shape == (1, 9) and pr["val"][0, 3] == 1.0 and pr["val"][0, 4] == 1.0
    # On d1 (earliest date), zero prior speeches exist -> Laplace prior = 2/4 = 0.5
    assert math.isclose(float(pr["train"][0, 0]), 0.5, rel_tol=1e-5)
    # On d2 (after 1 positive on d1), rate_all = (1+2)/(1+4) = 0.6
    assert math.isclose(float(pr["train"][1, 0]), 0.6, rel_tol=1e-5)

    # 2. Dynamic live-prefix pool must block same-day leakage and respect live prefix
    social_df = pd.DataFrame([
        {"post_id": "s1", "platform": "TRUTH_SOCIAL", "created_at_utc": "2025-05-01T10:00:00Z", "text": "Steel tariffs protect Ohio workers", "engagement_z": 1.0},
        {"post_id": "s_leak", "platform": "TRUTH_SOCIAL", "created_at_utc": "2025-05-03T00:01:00Z", "text": "Same day leak", "engagement_z": 0.0},
    ])
    builder = CandidatePoolBuilderV2(social_df=social_df, speech_records=[])
    st = {"state_id": "sp1__s00", "doc_id": "sp1", "speech_date": "2025-05-03", "location": "Ohio", "title": "Rally", "prefix_text": "talking about steel tariffs in Ohio"}
    dyn = build_dynamic_pool_for_state(builder, st)
    assert [it["item_id"] for it in dyn] == ["s1"]

    # 3. EM multi-source header preserves ascending timestamp order
    hdr = format_em_multisource_header(
        {"speech_date": "2025-05-03", "genre": "RALLY", "location": "Ohio", "title": "Rally"},
        [
            {"item_id": "b", "source": "news_headline", "timestamp": "2025-05-02T00:00:00Z", "text": "News item"},
            {"item_id": "a", "source": "dcpd_official", "timestamp": "2025-05-01T00:00:00Z", "text": "EO item"},
        ],
    )
    assert "<DCPD_OFFICIAL>" in hdr and "<NEWS_HEADLINE>" in hdr
    assert hdr.index("EO item") < hdr.index("News item")

    # 4. Arm C2 Brier prob parser (CPU-safe) & Priority #5 chunked CE (when torch is available)
    from slf.rl.arm_c_keywords import parse_brier_prob

    assert math.isclose(parse_brier_prob("He posted about border security. PROB: 0.78"), 0.78, rel_tol=1e-5)
    assert math.isclose(parse_brier_prob("Unlikely topic, probability = 12%"), 0.12, rel_tol=1e-5)
    assert parse_brier_prob("no number here") is None

    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        return

    from slf.eval.causal_ttt import _chunked_ce_mean_trainable, _chunked_ce_sum_and_temp_grid

    logits = torch.randn(30, 17, requires_grad=True)
    targets = torch.randint(0, 17, (30,))
    ce_sum, g_sums = _chunked_ce_sum_and_temp_grid(logits.detach(), targets, temp_grid=(0.9, 1.0, 1.1), slice_len=7)
    ref_sum = float(F.cross_entropy(logits.detach().float(), targets, reduction="sum").item())
    assert math.isclose(ce_sum, ref_sum, rel_tol=1e-5)
    assert math.isclose(g_sums[1.0], ref_sum, rel_tol=1e-5)
    tr_loss = _chunked_ce_mean_trainable(logits, targets, slice_len=7)
    tr_loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
