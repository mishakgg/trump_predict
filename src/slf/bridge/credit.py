"""Gate-path credit: split the likelihood gain of a context over its items by differentiating the LM.

    credit_i = integral over a in [0, 1] of  g_i * d log p(target | gates = a * g) / d gate_i

This is the Aumann-Shapley (integrated-gradients) split of the gain, so the credits sum to
log p(target | g) - log p(target | no context). Attention saturates while the gates are still small,
so the points are spaced exponentially; evenly spaced points miss the steep part and are badly wrong.
Always check `sum_error` on the model at hand before trusting the credits.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor

from slf.bridge.model import ContextBridge, FrozenForecaster


def path_points(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights on [0, 1] after a = (e^{cu} - 1) / (e^c - 1) with c = 6."""
    u, w = np.polynomial.legendre.leggauss(n)
    u, w, c = (u + 1) / 2, w / 2, 6.0
    return np.expm1(c * u) / np.expm1(c), w * c * np.exp(c * u) / np.expm1(c)


def gate_path_credit(
    lm: FrozenForecaster, bridge: ContextBridge, ids: Sequence[Sequence[int]], n_target: Sequence[int],
    memory: Tensor, gates: Tensor, points: int = 8,
) -> Tensor:
    """Credits in nats (batch x items). Costs `points` forward and backward passes for any pool size."""
    memory, gates = memory.detach(), gates.detach()
    credit = torch.zeros_like(gates)
    for a, w in zip(*path_points(points)):
        g = (gates * float(a)).requires_grad_(True)
        with torch.enable_grad():
            nll = lm.nll(ids, n_target, bridge, memory, g).sum()
            credit -= float(w) * gates * torch.autograd.grad(nll, g)[0]
    return credit


@torch.no_grad()
def removal_credit(
    lm: FrozenForecaster, bridge: ContextBridge, ids: Sequence[int], n_target: int,
    memory: Tensor, gates: Tensor, batch: int = 8,
) -> Tensor:
    """Exact loss in log-likelihood when each item of ONE example is removed alone (gate set to 0)."""
    n = gates.shape[-1]
    g = gates.reshape(1, n).repeat(n + 1, 1)
    g[torch.arange(n), torch.arange(n)] = 0.0  # the last row keeps every item
    mem = memory.reshape(1, *memory.shape[-3:])
    out = [
        lm.nll([ids] * len(part), [n_target] * len(part), bridge, mem.expand(len(part), -1, -1, -1), part)
        for part in g.split(batch)
    ]
    nll = torch.cat(out)
    return nll[:-1] - nll[-1]


@torch.no_grad()
def shapley_credit(
    lm: FrozenForecaster, bridge: ContextBridge, ids: Sequence[int], n_target: int,
    memory: Tensor, gates: Tensor, orders: int = 8, batch: int = 16, seed: int = 0,
) -> Tensor:
    """Average exact gain of each item of ONE example over random orders of switching items on.

    The fair reference for overlapping items: single removals give two copies of one fact zero each.
    """
    n = gates.shape[-1]
    rng = torch.Generator().manual_seed(seed)
    perms = [torch.randperm(n, generator=rng).to(gates.device) for _ in range(orders)]
    g = torch.zeros(orders * n + 1, n, device=gates.device)
    for o, p in enumerate(perms):
        for j in range(n):
            g[1 + o * n + j, p[: j + 1]] = gates.reshape(-1)[p[: j + 1]]
    mem = memory.reshape(1, *memory.shape[-3:])
    nll = torch.cat([
        lm.nll([ids] * len(part), [n_target] * len(part), bridge, mem.expand(len(part), -1, -1, -1), part) for part in g.split(batch)
    ])
    out = torch.zeros(n, device=gates.device)
    for o, p in enumerate(perms):
        chain = torch.cat([nll[:1], nll[1 + o * n : 1 + (o + 1) * n]])
        out[p] += (chain[:-1] - chain[1:]) / orders
    return out


def credit_agreement(path: np.ndarray, reference: np.ndarray, gain: float) -> Dict[str, float]:
    """Match between path credits and a reference for one example, and whether they sum to the gain.

    Pearson, not rank, correlation: most items have a credit near 0, so their ranks are noise.
    """
    ok = len(path) > 2 and path.std() > 0 and reference.std() > 0
    return {
        "pearson": float(np.corrcoef(path, reference)[0, 1]) if ok else float("nan"),
        "top1_match": float(np.argmax(path) == np.argmax(reference)),
        "sum_error": float(abs(path.sum() - gain)),
        "gain": float(gain),
    }
