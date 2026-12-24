"""Runs every pilot stage on fake Drive files with a tiny random model."""

import argparse
import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.qwen3_5")

from bridge_toy import WordEncoder, WordTokenizer, tiny_lm  # noqa: E402
from slf.bridge.run_pilot import STAGES, Pilot  # noqa: E402
from slf.bridge.train import Memory, Prompter  # noqa: E402


def fake_drive(root):
    rng = np.random.default_rng(0)
    words = [f"w{i}" for i in range(60)]
    say = lambda n: " ".join(rng.choice(words, n))
    days = pd.date_range("2025-05-20", "2026-04-20", freq="2D").strftime("%Y-%m-%d")
    p = root / "data/processed"
    p.mkdir(parents=True)
    pd.DataFrame([{"post_id": f"ts_{d}_{h}", "platform": "TRUTH_SOCIAL", "created_at_utc": f"{d}T{h}:00:00Z", "text": say(12), "is_repost": False}
                  for d in days for h in ("11", "19")]).to_parquet(p / "social_clean.parquet")
    pd.DataFrame([{"headline_id": f"news_{d}", "date_iso": d, "text": say(8)} for d in days]).to_parquet(p / "daily_news_headlines.parquet")
    pd.DataFrame([{"doc_id": f"off_{d}", "date_iso": d, "title": "Order", "text": say(8)} for d in days]).to_parquet(p / "dcpd_official_written.parquet")
    for name, part in (("sft_train_v2", days[:60]), ("sft_val_v2", days[60:100]), ("eval_prospective_v2", days[100:])):
        with (p / f"{name}.jsonl").open("w") as f:
            for d in part:
                f.write(json.dumps({"doc_id": f"sp_{d}", "speech_date": d, "genre": "RALLY", "trump_text": say(80)}) + "\n")


class ToyPilot(Pilot):
    def load_models(self):
        self.text = WordEncoder()
        self.store.emb = self.text.pooled(self.store.text).numpy()
        self.lm = tiny_lm()
        self.prompter = Prompter(WordTokenizer(), self.store)
        self.memory = Memory(self.store, self.text, self.prompter)
        self.layers, self.lm_dim = (1, 2), 64
        self.val, self.test = self.split["val"][:6], self.split["test"][:6]

    def overfit(self):
        return {"passed": True}  # needs a real model; covered by the training test


def test_every_stage_runs_and_is_skipped_when_done(tmp_path):
    fake_drive(tmp_path)
    args = argparse.Namespace(root=str(tmp_path), out=None, stages=list(STAGES), redo=[], n_eval=6, n_credit=2, epochs=1,
                              rl_passes=60, step_cost=0.0005, seeds=1, force_rl=True)
    ToyPilot(args).run()
    out = tmp_path / "outputs/bridge_pilot"
    for s in STAGES:
        assert (out / f"{s}.json").exists(), s
    ev = json.loads((out / "eval.json").read_text())
    assert set(ev["val"]["bpb"]) == {"none", "text_posts", "text_posts16", "text_all", "encoder", "encoder_wrong", "placebo", "posts+encoder", "posts+placebo", "posts16+encoder"}
    beats = [ev["val"]["gains"][f"encoder over {b}"]["lo"] > 0 for b in ("none", "placebo", "text_posts16")]
    assert ev["gate_passed"] == all(beats) and json.loads((out / "data.json").read_text())["leakage"].startswith("none")
    assert set(json.loads((out / "rl.json").read_text())["mean_return"]) == {"group", "turn_gain", "gate_path", "gate_sweep"}
    again = ToyPilot(args)
    again.load_data = lambda: pytest.fail("finished stages must be skipped")
    again.run()


def test_rl_stops_when_the_encoder_fails_its_gate(tmp_path):
    fake_drive(tmp_path)
    out = tmp_path / "outputs/bridge_pilot"
    out.mkdir(parents=True)
    for s in STAGES[:-1]:
        (out / f"{s}.json").write_text(json.dumps({"gate_passed": False}))
    ToyPilot(argparse.Namespace(root=str(tmp_path), out=None, stages=list(STAGES), redo=[], n_eval=4, force_rl=False)).run()
    assert not (out / "rl.json").exists()
