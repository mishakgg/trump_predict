"""Regression tests for the Post-Stage-4 orchestrator, dynamic retrieval and Arm C2."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from slf.rl import run_post_stage4 as orch
from slf.rl.dynamic_retrieval import (
    bind_states_to_dynamic_pools,
    evenly_spaced_states,
    states_union_for_sizes,
)


def _touch_policy(rl_dir: Path, name: str) -> Path:
    p = rl_dir / "runs" / name / "best_policy"
    p.mkdir(parents=True)
    return p


def _write_verdict(rl_dir: Path, best: str) -> None:
    (rl_dir / "eval").mkdir(parents=True, exist_ok=True)
    # Same key that `run_pilot_v2.py` writes
    (rl_dir / "eval" / "arm_a_v2_gate_verdict.json").write_text(json.dumps({"best_run": best}))


def test_winning_policy_follows_the_verdict(tmp_path: Path) -> None:
    want = _touch_policy(tmp_path, "V2_free_k8")
    _touch_policy(tmp_path, "V2_hybrid_4r4rl")  # the old fallback always returned this one
    _write_verdict(tmp_path, "V2_free_k8")
    assert orch.resolve_winning_v2_policy(tmp_path) == want


def test_missing_winner_checkpoint_is_an_error(tmp_path: Path) -> None:
    _touch_policy(tmp_path, "V2_hybrid_4r4rl")
    _write_verdict(tmp_path, "V2_free_k8")
    with pytest.raises(FileNotFoundError):
        orch.resolve_winning_v2_policy(tmp_path)


def test_verdict_key_matches_the_writer() -> None:
    src = (Path(orch.__file__).parent / "run_pilot_v2.py").read_text(encoding="utf-8")
    assert '"best_run": best_rname' in src


def test_em_stage_command_is_accepted_by_the_sft_parser(tmp_path: Path, monkeypatch) -> None:
    from slf.training.sft_lora import build_arg_parser

    _touch_policy(tmp_path / "rl", "V2_free_k8")
    _write_verdict(tmp_path / "rl", "V2_free_k8")
    cmds = []
    monkeypatch.setattr(orch, "_run", lambda cmd, name, env_extra=None: cmds.append([str(c) for c in cmd]) or 0.0)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_post_stage4",
            "--drive-root", str(tmp_path),
            "--rl-v2-dir", str(tmp_path / "rl"),
            "--v2-corpus-dir", str(tmp_path),
            "--processed-dir", str(tmp_path),
            "--out-dir", str(tmp_path / "out"),
            "--adapter-9b", str(tmp_path / "adapter"),
            "--stages", "p1",
        ],
    )
    orch.main()
    sft = [c for c in cmds if "slf.training.sft_lora" in c]
    assert len(sft) == 1
    args = build_arg_parser().parse_args(sft[0][3:])
    assert args.model_key == "9b-base"


def _states(n: int) -> pd.DataFrame:
    return pd.DataFrame({"state_id": [f"d{i // 6}__s{i}" for i in range(n)], "doc_id": [f"d{i // 6}" for i in range(n)]})


@pytest.mark.parametrize("n", [292, 268, 282])  # chrono / historical / prospective split sizes
def test_pools_cover_every_eval_size(n: int) -> None:
    df = _states(n)
    built = set(states_union_for_sizes(df, [40, 80])["state_id"])
    for size in (40, 80):
        assert set(evenly_spaced_states(df, size)["state_id"]) <= built


def test_missing_pools_raise_instead_of_shrinking_the_eval_set() -> None:
    df = _states(292)
    only_80 = {s: {} for s in evenly_spaced_states(df, 80)["state_id"]}
    eval_40 = evenly_spaced_states(df, 40).to_dict(orient="records")
    assert sum(st["state_id"] in only_80 for st in eval_40) == 12  # what the old code kept
    with pytest.raises(ValueError, match="28/40"):
        bind_states_to_dynamic_pools(eval_40, only_80)
    bound = bind_states_to_dynamic_pools(eval_40, {st["state_id"]: {} for st in eval_40})
    assert len(bound) == 40
    assert bound[0]["doc_id"] == eval_40[0]["state_id"] and bound[0]["_speech_doc_id"] == eval_40[0]["doc_id"]


def test_arm_c2_policy_stacks_on_sft_and_backprops(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    from slf.rl.arm_c_keywords import activate_lora_stack, sequence_mean_logprob

    torch.manual_seed(0)
    base = transformers.LlamaForCausalLM(
        transformers.LlamaConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4
        )
    )
    sft = peft.get_peft_model(
        copy.deepcopy(base), peft.LoraConfig(r=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    )
    for n, p in sft.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.5)
    sft.save_pretrained(str(tmp_path))

    for p in base.parameters():
        p.requires_grad_(False)
    x = torch.randint(0, 64, (1, 12))
    base.eval()
    base_logits = base(x).logits.detach()
    model = peft.PeftModel.from_pretrained(base, str(tmp_path), adapter_name="sft_ref", is_trainable=False).eval()
    sft_logits = model(x).logits.detach()
    model.add_adapter(
        "kw_grpo", peft.LoraConfig(r=8, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")
    )

    activate_lora_stack(model, ["sft_ref", "kw_grpo"], trainable=["kw_grpo"])
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(".kw_grpo." in n for n in trainable)
    # A fresh kw_grpo adapter is a zero delta, so the policy must start exactly at SFT, not at base.
    start = model(x).logits.detach()
    assert torch.allclose(start, sft_logits, atol=1e-5)
    assert not torch.allclose(start, base_logits, atol=1e-2)

    with torch.no_grad():
        gen = model.generate(
            input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=6, do_sample=True,
            num_return_sequences=4, pad_token_id=0,
        )
    activate_lora_stack(model, ["sft_ref"])
    assert not any(p.requires_grad for p in model.parameters())
    with torch.no_grad():
        ref_lp = sequence_mean_logprob(model, gen, 12)
    activate_lora_stack(model, ["sft_ref", "kw_grpo"], trainable=["kw_grpo"])
    params = {n: p for n, p in model.named_parameters()}
    before = {n: p.detach().clone() for n, p in params.items()}
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    pol_lp = sequence_mean_logprob(model, gen, 12)
    adv = torch.tensor([1.0, -1.0, 0.5, -0.5])
    (-(adv * pol_lp).mean() + 0.05 * (pol_lp - ref_lp).pow(2).mean()).backward()
    opt.step()
    changed = {n for n, p in params.items() if not torch.equal(p, before[n])}
    assert changed and all(".kw_grpo." in n for n in changed)
