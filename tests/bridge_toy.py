"""Toy world for the gated context encoder: a tiny random Qwen3.5 and events with known relevance.

Each day has one topic. Yesterday's news names it; posts, documents and speeches name random topics.
A target post repeats its topic word, so only news from the last day helps.
"""

from __future__ import annotations

import hashlib

import numpy as np
import torch

from slf.bridge.model import FrozenForecaster
from slf.bridge.store import DAY, EventStore, Target, end_of_eastern_day, split_of
from slf.bridge.train import Memory, Prompter

VOCAB = 512
TOPICS = ["tariff", "border", "china", "economy", "court", "israel", "media", "energy"]


def word_id(w: str) -> int:
    return 2 + int(hashlib.md5(w.encode()).hexdigest(), 16) % (VOCAB - 2)


class WordTokenizer:
    is_fast = False

    def encode(self, text, add_special_tokens=False):
        return [word_id(w) for w in text.split()]

    def decode(self, ids):
        return " ".join("word" for _ in ids)


class WordEncoder:
    dim = 32

    def __init__(self):
        self.table = torch.randn(VOCAB, self.dim, generator=torch.Generator().manual_seed(0))

    def tokens(self, texts):
        ids = [[word_id(w) for w in t.split()][:24] or [0] for t in texts]
        width = max(map(len, ids))
        x = torch.tensor([i + [0] * (width - len(i)) for i in ids])
        mask = torch.tensor([[1] * len(i) + [0] * (width - len(i)) for i in ids]).bool()
        return self.table[x] * mask[..., None], mask

    def pooled(self, texts):
        x, mask = self.tokens(texts)
        return torch.nn.functional.normalize(x.sum(1), dim=-1)


def tiny_lm(seed=0):
    from transformers import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3_5TextConfig(
        vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_num_key_heads=4, linear_num_value_heads=4, tie_word_embeddings=False,
    )
    lm = Qwen3_5ForCausalLM(cfg).float()
    torch.nn.init.normal_(lm.lm_head.weight, std=0.1)
    return FrozenForecaster(lm)


def toy_world(days=240, seed=0, two_causes=False):
    """With `two_causes`, the third word is the topic of yesterday's official document."""
    rng = np.random.default_rng(seed)
    start = end_of_eastern_day("2025-01-01")
    items, targets = [], []
    for d in range(days):
        day = str(np.datetime64("2025-01-02") + np.timedelta64(d, "D"))
        topic = TOPICS[rng.integers(len(TOPICS))]
        midnight = end_of_eastern_day(day)
        items.append({"item_id": f"n{d}", "source": "news", "text": f"news about {topic}", "stamp": day, "avail": midnight})
        other = {s: TOPICS[rng.integers(len(TOPICS))] for s in ("official", "speech")}
        for source, tag in (("official", "order"), ("speech", "talk")):
            items.append({"item_id": f"{source}{d}", "source": source, "stamp": day, "avail": midnight,
                          "text": f"{tag} on {other[source]}"})
        for h in range(2):
            items.append({"item_id": f"ts_{d}_{h}", "source": "post", "stamp": day, "avail": midnight + 3600 * h,
                          "text": f"post on {TOPICS[rng.integers(len(TOPICS))]}"})
        ts = midnight + 12 * 3600.0  # the day after the news
        for j in range(4):
            targets.append(Target(f"t{d:04d}_{j}", ts + j, f"{topic} {topic} {other['official'] if two_causes else topic}", split_of(ts) or "encoder"))
    store = EventStore(items)
    enc = WordEncoder()
    store.emb = enc.pooled(store.text).numpy()
    prompter = Prompter(WordTokenizer(), store)
    warm = [t for t in targets if t.ts > start + 40 * DAY]
    cut = int(0.75 * len(warm))
    return store, prompter, Memory(store, enc, prompter), warm[:cut], warm[cut:]
