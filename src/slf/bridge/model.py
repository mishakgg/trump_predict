"""Gated context encoder: many context items enter a frozen LM through gated cross-attention.

    item text -> frozen text encoder -> resampler (a few vectors per item) -> item gate in (0, 1)
              -> cross-attention after a few LM layers, each behind a tanh gate that starts at 0

Two properties the credit method relies on:
  - A gate multiplies its item's attention weight, next to a null slot of fixed weight whose value
    is zero. Gate 0 removes the item exactly; all gates 0 gives back the unmodified LM exactly.
  - The output is a smooth function of the gates everywhere, including at 0.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from slf.bridge.store import SOURCES

MAX_SCALE = 6.0


@dataclass
class BridgeConfig:
    lm_dim: int
    text_dim: int
    layers: Tuple[int, ...]
    dim: int = 512
    heads: int = 8
    latents: int = 8
    dropout: float = 0.1


def default_layers(layer_types: Sequence[str], n: int = 4) -> Tuple[int, ...]:
    """`n` evenly spaced full-attention layers, never the last layer."""
    full = [i for i, t in enumerate(layer_types[:-1]) if t == "full_attention"] or list(range(len(layer_types) - 1))
    n = min(n, len(full))
    return tuple(full[round((j + 1) * len(full) / n) - 1] for j in range(n))


def _split(x: Tensor, heads: int) -> Tensor:
    return x.view(*x.shape[:-1], heads, -1).transpose(-3, -2)


class Resampler(nn.Module):
    """Compress the token states of one item into `latents` vectors."""

    def __init__(self, cfg: BridgeConfig) -> None:
        super().__init__()
        self.inp = nn.Linear(cfg.text_dim, cfg.dim)
        self.latents = nn.Parameter(torch.randn(cfg.latents, cfg.dim) * 0.02)
        layer = nn.TransformerDecoderLayer(cfg.dim, cfg.heads, 2 * cfg.dim, cfg.dropout, "gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerDecoder(layer, 2, nn.LayerNorm(cfg.dim))

    def forward(self, tokens: Tensor, mask: Tensor) -> Tensor:
        q = self.latents.expand(len(tokens), -1, -1)
        return self.blocks(q, self.inp(tokens), memory_key_padding_mask=~mask)


class GatedCrossAttention(nn.Module):
    def __init__(self, cfg: BridgeConfig) -> None:
        super().__init__()
        self.heads = cfg.heads
        self.norm = nn.LayerNorm(cfg.lm_dim)
        self.q = nn.Linear(cfg.lm_dim, cfg.dim, bias=False)
        self.kv = nn.Linear(cfg.dim, 2 * cfg.dim, bias=False)
        self.out = nn.Linear(cfg.dim, cfg.lm_dim, bias=False)
        # Attention scores are cosines times a temperature below MAX_SCALE, next to a FIXED null slot.
        # Free dot products sharpen during training until attention saturates at gates of ~1e-5, and
        # then neither path credits nor gate slopes say anything about the gain.
        self.scale = nn.Parameter(torch.zeros(cfg.heads))
        self.null = math.log(4.0 * cfg.latents)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, h: Tensor, memory: Tensor, weight: Tensor) -> Tensor:
        """`weight` (batch x memory slots) is the item gate of each slot; padding has weight 0."""
        q = _split(self.q(self.norm(h.float())), self.heads)
        k, v = (_split(x, self.heads) for x in self.kv(memory).chunk(2, dim=-1))
        s = F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-1, -2)
        s = s * (MAX_SCALE * torch.sigmoid(self.scale)).view(1, -1, 1, 1)
        w = weight[:, None, None, :] * torch.exp(s - self.null)
        w = w / (1.0 + w.sum(-1, keepdim=True))
        o = (w @ v).transpose(1, 2).flatten(2)
        return (torch.tanh(self.gate) * self.out(o)).to(h.dtype)


class ContextBridge(nn.Module):
    def __init__(self, cfg: BridgeConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.resampler = Resampler(cfg)
        self.source = nn.Embedding(len(SOURCES), cfg.dim)
        self.age = nn.Sequential(nn.Linear(2, cfg.dim), nn.GELU(), nn.Linear(cfg.dim, cfg.dim))
        self.query = nn.Linear(cfg.text_dim, cfg.dim)
        self.mix = nn.TransformerEncoderLayer(cfg.dim, cfg.heads, 2 * cfg.dim, cfg.dropout, "gelu", batch_first=True, norm_first=True)
        self.to_gate = nn.Linear(cfg.dim, 1)
        self.cross = nn.ModuleDict({str(i): GatedCrossAttention(cfg) for i in cfg.layers})
        nn.init.zeros_(self.to_gate.weight)
        nn.init.zeros_(self.to_gate.bias)  # item gates start at 0.5; only the layer gates start at 0

    def encode(
        self, tokens: Tensor, token_mask: Tensor, source: Tensor, age_h: Tensor, query: Tensor, item_mask: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """Items of all examples are flat (n x tokens x text_dim), filled into `item_mask` (batch x items).

        Returns memory (batch x items x latents x dim) and gates (batch x items).
        """
        b, n = item_mask.shape
        log_age = torch.log1p(age_h.float())
        tag = self.source(source) + self.age(torch.stack([log_age / 8.0, torch.exp(-age_h.float() / 24.0)], -1))
        lat = self.resampler(tokens.float(), token_mask) + tag[:, None]
        memory = lat.new_zeros(b, n, self.cfg.latents, self.cfg.dim)
        memory[item_mask] = lat
        seq = torch.cat([self.query(query.float())[:, None], memory.mean(2)], 1)
        pad = torch.cat([item_mask.new_zeros(b, 1), ~item_mask], 1)
        gates = torch.sigmoid(self.to_gate(self.mix(seq, src_key_padding_mask=pad))[:, 1:, 0])
        return memory, gates * item_mask

    def attend(self, layer: int, h: Tensor, memory: Tensor, gates: Tensor) -> Tensor:
        b, n, m, d = memory.shape
        weight = gates[:, :, None].expand(b, n, m).reshape(b, n * m)
        return h + self.cross[str(layer)](h, memory.reshape(b, n * m, d), weight)


def _recompute_in_backward(forward: Any) -> Any:
    """Drop a layer's activations and recompute them in the backward pass; without this 4K tokens do not fit an L4.

    Wrapping `forward` keeps the bridge hooks outside the recomputed part. The library's own switch
    would rerun them during backward, when they are already removed.
    """
    def run(hidden: Tensor, *args: Any, **kwargs: Any) -> Any:
        if torch.is_grad_enabled() and hidden.requires_grad:
            return checkpoint(forward, hidden, *args, use_reentrant=False, **kwargs)
        return forward(hidden, *args, **kwargs)
    return run


class FrozenForecaster(nn.Module):
    """Frozen causal LM scored on target tokens, optionally reading a context memory."""

    def __init__(self, lm: Any, pad_id: int = 0, ce_chunk: int = 512) -> None:
        super().__init__()
        self.lm = lm.eval().requires_grad_(False)
        self.head = lm.get_output_embeddings()
        body = lm.model
        self.body = getattr(body, "language_model", body)
        self.pad_id, self.ce_chunk = pad_id, ce_chunk
        for layer in self.body.layers:
            layer.forward = _recompute_in_backward(layer.forward)

    @property
    def device(self) -> torch.device:
        return self.head.weight.device

    @contextlib.contextmanager
    def _reading(self, bridge: Optional[ContextBridge], memory: Optional[Tensor], gates: Optional[Tensor]) -> Iterator[None]:
        hooks = []
        if bridge is not None and memory is not None and memory.shape[1] > 0:
            for i in bridge.cfg.layers:
                def hook(_m: Any, _a: Any, out: Any, i: int = i) -> Any:
                    if isinstance(out, tuple):
                        return (bridge.attend(i, out[0], memory, gates), *out[1:])
                    return bridge.attend(i, out, memory, gates)
                hooks.append(self.body.layers[i].register_forward_hook(hook))
        try:
            yield
        finally:
            for h in hooks:
                h.remove()

    def _ce(self, h: Tensor, y: Tensor) -> Tensor:
        return F.cross_entropy(self.head(h.to(self.head.weight.dtype)).float(), y, reduction="none")

    def nll(
        self, ids: Sequence[Sequence[int]], n_target: Sequence[int],
        bridge: Optional[ContextBridge] = None, memory: Optional[Tensor] = None, gates: Optional[Tensor] = None,
    ) -> Tensor:
        """Summed negative log-likelihood (nats) of the last `n_target` tokens of each sequence."""
        b, width = len(ids), max(map(len, ids))
        x = torch.full((b, width), self.pad_id, dtype=torch.long)
        att = torch.zeros(b, width, dtype=torch.long)
        rows, cols = [], []
        for r, (seq, n) in enumerate(zip(ids, n_target)):
            x[r, : len(seq)] = torch.tensor(seq)
            att[r, : len(seq)] = 1
            rows += [r] * n
            cols += range(len(seq) - n, len(seq))
        x, att = x.to(self.device), att.to(self.device)
        r, c = torch.tensor(rows, device=self.device), torch.tensor(cols, device=self.device)
        with self._reading(bridge, memory, gates):
            h = self.body(input_ids=x, attention_mask=att, use_cache=False).last_hidden_state[r, c - 1]
        parts = []
        for s in range(0, len(r), self.ce_chunk):
            hs, y = h[s : s + self.ce_chunk], x[r, c][s : s + self.ce_chunk]
            parts.append(checkpoint(self._ce, hs, y, use_reentrant=False) if hs.requires_grad else self._ce(hs, y))
        return torch.zeros(b, device=self.device).index_add(0, r, torch.cat(parts))


class TextEncoder:
    """Frozen sentence encoder: token states for the resampler, pooled unit vectors for search."""

    def __init__(self, name: str = "BAAI/bge-small-en-v1.5", device: str = "cuda", max_tokens: int = 96) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name)
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.model = AutoModel.from_pretrained(name, dtype=dtype).to(device).eval().requires_grad_(False)
        self.device, self.max_tokens, self.dim = device, max_tokens, self.model.config.hidden_size

    @torch.no_grad()
    def tokens(self, texts: Sequence[str]) -> Tuple[Tensor, Tensor]:
        enc = self.tok(list(texts), padding=True, truncation=True, max_length=self.max_tokens, return_tensors="pt").to(self.device)
        return self.model(**enc).last_hidden_state.float(), enc["attention_mask"].bool()

    def pooled(self, texts: Sequence[str], batch: int = 512) -> Tensor:
        out = [F.normalize(self.tokens(texts[s : s + batch])[0][:, 0], dim=-1) for s in range(0, len(texts), batch)]
        return torch.cat(out) if out else torch.zeros(0, self.dim)


def save_bridge(path: Any, bridge: ContextBridge, **extra: Any) -> None:
    torch.save({"config": asdict(bridge.cfg), "state": bridge.state_dict(), **extra}, path)


def load_bridge(path: Any, device: Any = "cpu") -> Tuple[ContextBridge, Dict[str, Any]]:
    blob = torch.load(path, map_location=device, weights_only=False)
    bridge = ContextBridge(BridgeConfig(**blob.pop("config"))).to(device)
    bridge.load_state_dict(blob.pop("state"))
    return bridge.eval(), blob
