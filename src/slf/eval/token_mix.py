"""Combine models after training, from the per-token losses that `slf.eval.token_losses score` saves.

    python -m slf.eval.token_mix --models 27b=DIR 9b=DIR --val-ids FILE --memory TRAIN.jsonl VAL.jsonl EVAL.jsonl --tokenizer ID

A mixture of probabilities needs only the probability each model gave to the token that was said, so nothing is run again.
Two sources can join the models:
  phrase memory   how often this token followed the same last 1-16 tokens in Trump's earlier speeches. "frozen" memory
                  holds the training speeches only; "live" memory also holds every speech from before the test speech's
                  day, which is what a deployed system would have without any retraining. `--late 7 60` adds live memories
                  whose transcripts arrive that many days after the speech: official ones take about two months.
Mixture weights depend only on how long the match in memory is. They are fitted on validation speeches and never on the
test speeches.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)
ORDERS = (1, 2, 3, 4, 6, 8, 12, 16)
_B = np.uint64(0x9E3779B97F4A7C15 | 1)


def _mix(x: np.ndarray) -> np.ndarray:
    x = (x.astype(np.uint64) + np.uint64(0x1234567)) * np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(31)
    x *= np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(29))


def suffix_hashes(ids: np.ndarray, turn: np.ndarray, orders: Iterable[int]) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """For each n: a hash of tokens [i-n+1 .. i], and whether they lie in one turn."""
    with np.errstate(over="ignore"):
        m, n_tok = _mix(ids), len(ids)
        new = np.r_[True, turn[1:] != turn[:-1]] if n_tok else np.zeros(0, bool)
        pos = np.arange(n_tok) - np.maximum.accumulate(np.where(new, np.arange(n_tok), 0)) if n_tok else np.zeros(0, int)
        h, out, want = np.zeros(n_tok, np.uint64), {}, set(orders)
        for n in range(1, max(want) + 1):
            shifted = np.zeros(n_tok, np.uint64)
            shifted[n - 1 :] = m[: n_tok - n + 1] if n <= n_tok else 0
            h = h * _B + shifted  # the token n-1 back joins at each step
            if n in want:
                out[n] = (h.copy(), pos >= n - 1)
    return out


class PhraseMemory:
    """Counts of every context of length ORDERS, and of the context with the token that followed."""

    def __init__(self, streams: Sequence[Tuple[np.ndarray, np.ndarray]]) -> None:
        turn, shift, ids = [], 0, []
        for i, t in streams:
            ids.append(np.asarray(i)); turn.append(np.asarray(t, dtype=np.int64) + shift)
            shift += int(t[-1]) + 1 if len(t) else 0
        ids, turn = (np.concatenate(x) if x else np.zeros(0, np.int64) for x in (ids, turn))
        self.size = len(ids)
        h = suffix_hashes(ids, turn, {*ORDERS, *(n + 1 for n in ORDERS)}) if self.size else {}
        follows = np.r_[turn[1:] == turn[:-1], False] if self.size else np.zeros(0, bool)
        self.ctx = {n: np.sort(h[n][0][h[n][1] & follows]) for n in ORDERS} if self.size else {}
        self.full = {n: np.sort(h[n + 1][0][h[n + 1][1]]) for n in ORDERS} if self.size else {}

    @staticmethod
    def _count(table: np.ndarray, q: np.ndarray) -> np.ndarray:
        return np.searchsorted(table, q, "right") - np.searchsorted(table, q, "left")

    def counts(self, ids: np.ndarray, turn: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """[order, token]: how often the context before each token was seen, and how often this token followed it."""
        c, f = np.zeros((len(ORDERS), len(ids))), np.zeros((len(ORDERS), len(ids)))
        if not self.size or not len(ids):
            return c, f
        h = suffix_hashes(ids, turn, {*ORDERS, *(n + 1 for n in ORDERS)})
        for k, n in enumerate(ORDERS):
            ok = h[n + 1][1]  # n tokens of context in the same turn, then the token itself
            at = np.flatnonzero(ok)
            c[k, at] = self._count(self.ctx[n], h[n][0][at - 1])
            f[k, at] = self._count(self.full[n], h[n + 1][0][at])
        return c, f


def memory_probability(c: np.ndarray, f: np.ndarray, vocab: int = 150_000, alpha: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Back off from long to short contexts. Returns the probability and the index of the longest seen context (0: none)."""
    p = np.full(c.shape[1], 1.0 / vocab)
    for k in range(len(ORDERS)):
        p = np.where(c[k] > 0, (f[k] + alpha * p) / (c[k] + alpha), p)
    longest = np.where((c > 0).any(0), len(ORDERS) - np.argmax((c > 0)[::-1], axis=0), 0)
    return p, longest


def em_weights(p: np.ndarray, n_iter: int = 200, tol: float = 1e-9) -> np.ndarray:
    """Mixture weights that maximise the likelihood of the tokens. `p` is [token, source]; the problem is concave."""
    w, last = np.full(p.shape[1], 1 / p.shape[1]), -np.inf
    for _ in range(n_iter):
        z = p * w
        s = z.sum(1, keepdims=True)
        w = (z / s).mean(0)
        now = float(np.log(s).mean())
        if now - last < tol:
            break
        last = now
    return w


def fit_mixture(p: np.ndarray, bucket: np.ndarray, n_buckets: int, min_tokens: int = 2000) -> np.ndarray:
    """Weights per bucket; small buckets use the weights of all tokens."""
    everywhere = em_weights(p)
    return np.stack([em_weights(p[bucket == b]) if (bucket == b).sum() >= min_tokens else everywhere for b in range(n_buckets)])


def speech_ci(bits: np.ndarray, size: np.ndarray, n_boot: int = 4000, seed: int = 0) -> List[float]:
    w = np.random.default_rng(seed).multinomial(len(bits), np.full(len(bits), 1 / len(bits)), size=n_boot)
    return [round(float(v), 5) for v in (bits.sum() / size.sum(), *np.percentile((w @ bits) / (w @ size), [2.5, 97.5]))]


def load_dir(path: Path, condition: str) -> Dict[str, Dict[str, Any]]:
    out = {}
    for f in sorted(Path(path).glob("*.npz")):
        z = np.load(f)
        out[str(z["doc_id"])] = {"ids": z["token_ids"].astype(np.int64), "turn": z["turn"].astype(np.int64), "p": np.exp(-z[f"nll_{condition}"].astype(np.float64)),
                                 "bytes": float(z["n_bytes"]), "day": str(z["speech_date"])[:10], "genre": str(z["genre"])}
    return out


def combine(models: Mapping[str, Mapping[str, Dict[str, Any]]], val_ids: set, memories: Mapping[str, Mapping[str, Tuple[np.ndarray, np.ndarray]]]) -> Dict[str, Any]:
    """Fit on validation speeches, report on the others. `memories[name][doc]` = (probability, longest match)."""
    names = list(models)
    docs = sorted(set.intersection(*(set(m) for m in models.values())))
    for d in docs:
        assert all(np.array_equal(models[n][d]["ids"], models[names[0]][d]["ids"]) for n in names), f"different tokens for {d}"
    val, test = [d for d in docs if d in val_ids], [d for d in docs if d not in val_ids]
    size = np.array([models[names[0]][d]["bytes"] for d in test])
    stack = lambda ds, keys: np.concatenate([np.stack([models[k][d]["p"] if k in models else memories[k][d][0] for k in keys], 1) for d in ds])
    owner = np.repeat(np.arange(len(test)), [len(models[names[0]][d]["ids"]) for d in test])
    arms: Dict[str, Tuple[List[str], str]] = {n: ([n], "") for n in names}
    if len(names) > 1:
        arms["all models"] = (names, "")
    for m in memories:
        arms.update({f"{n} + {m}": ([n, m], m) for n in names})
        if len(names) > 1:
            arms[f"all models + {m}"] = ([*names, m], m)
    genre = np.array([models[names[0]][d]["genre"] for d in test])
    bits, res = {}, {"validation_speeches": len(val), "test_speeches": len(test), "test_tokens": int(len(owner)), "arms": {}}
    for arm, (keys, m) in arms.items():
        n_b = len(ORDERS) + 1
        bucket = lambda ds: np.concatenate([memories[m][d][1] for d in ds]) if m else np.zeros(sum(len(models[names[0]][d]["ids"]) for d in ds), int)
        w = fit_mixture(stack(val, keys), bucket(val), n_b if m else 1) if len(keys) > 1 else np.ones((1, 1))
        p = (stack(test, keys) * w[bucket(test)]).sum(1)
        bits[arm] = np.bincount(owner, -np.log2(p), minlength=len(test))
        res["arms"][arm] = {"bits_per_byte": speech_ci(bits[arm], size)}
        if len(keys) > 1:
            res["arms"][arm]["weights"] = {"by_longest_match": ["none", *ORDERS]} if m else {}
            res["arms"][arm]["weights"].update({k: [round(float(v), 3) for v in w[:, i]] for i, k in enumerate(keys)})
    best = min(names, key=lambda n: bits[n].sum())
    res["best_single_model"] = best
    for arm in arms:
        if arm != best:
            gain = bits[best] - bits[arm]
            res["arms"][arm]["gain_over_best_model"] = speech_ci(gain, size)
            res["arms"][arm]["gain_by_type"] = {g: [int((genre == g).sum()), *speech_ci(gain[genre == g], size[genre == g])] for g in sorted(set(genre)) if (genre == g).sum() >= 10}
    return res


def build_memories(tok: Any, paths: Sequence[Path], n_frozen: int, docs: Mapping[str, Dict[str, Any]], late: Sequence[int] = ()) -> Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """Frozen memory from the first `n_frozen` files; live memory adds speeches of all files from before the test day, or
    from at least `late` days before it."""
    from slf.eval.token_losses import load_speeches, trump_tokens

    frozen, later, seen = [], [], set()
    for i, path in enumerate(paths):
        for r in load_speeches(path):
            if r["doc_id"] in seen:
                continue
            seen.add(r["doc_id"])
            t = trump_tokens(tok, r)
            s = (np.asarray(t["ids"], dtype=np.int64)[t["at"]], t["turn"].astype(np.int64))
            if i < n_frozen and r["doc_id"] not in docs:
                frozen.append(s)
            else:
                later.append((str(r["speech_date"])[:10], s))
    base = PhraseMemory(frozen)
    logger.info("frozen memory: %d speeches, %d tokens; %d later speeches", len(frozen), base.size, len(later))
    names = {1: "live memory", **{n: f"live memory, {n} days late" for n in late if n > 1}}
    out: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {"frozen memory": {}, **{v: {} for v in names.values()}}
    old = {doc: base.counts(x["ids"], x["turn"]) for doc, x in docs.items()}
    for doc, (c, f) in old.items():
        out["frozen memory"][doc] = memory_probability(c, f)
    for day in sorted({d["day"] for d in docs.values()}):
        for n, name in names.items():
            last = str(np.datetime64(day) - np.timedelta64(n, "D"))
            new = PhraseMemory([s for d, s in later if d <= last])
            for doc, x in docs.items():
                if x["day"] == day:
                    c2, f2 = new.counts(x["ids"], x["turn"])
                    out[name][doc] = memory_probability(old[doc][0] + c2, old[doc][1] + f2)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", required=True, metavar="NAME=DIR[,DIR]", help="folders written by token_losses score")
    p.add_argument("--val", type=Path, required=True, help="speeches the weights may be fitted on (jsonl)")
    p.add_argument("--memory", type=Path, nargs="+", help="speeches for the phrase memory, training file first (jsonl)")
    p.add_argument("--n-frozen", type=int, default=1, help="how many of the --memory files the models were trained on")
    p.add_argument("--late", type=int, nargs="*", default=[], help="also try live memories whose transcripts arrive this many days late")
    p.add_argument("--tokenizer", default="Qwen/Qwen3.5-9B-Base")
    p.add_argument("--condition", default="correct", choices=["correct", "no_posts", "wrong_date"])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    models = {}
    for m in a.models:
        name, dirs = m.split("=", 1)
        models[name] = {k: v for d in dirs.split(",") for k, v in load_dir(Path(d), a.condition).items()}
        logger.info("%s: %d speeches", name, len(models[name]))
    with a.val.open(encoding="utf-8") as f:
        val_ids = {json.loads(line)["doc_id"] for line in f if line.strip()}
    memories: Dict[str, Any] = {}
    if a.memory:
        from transformers import AutoTokenizer

        shared = set.intersection(*(set(m) for m in models.values()))
        docs = {d: next(iter(models.values()))[d] for d in shared}
        memories = build_memories(AutoTokenizer.from_pretrained(a.tokenizer), a.memory, a.n_frozen, docs, a.late)
    r = combine(models, val_ids, memories)
    a.out.write_text(json.dumps(r, indent=1))
    print(f"weights from {r['validation_speeches']} validation speeches, tested on {r['test_speeches']} ({r['test_tokens']} tokens); best single model: {r['best_single_model']}")
    for arm, x in r["arms"].items():
        g = x.get("gain_over_best_model")
        print(f"  {arm:<28} {x['bits_per_byte'][0]:.4f}" + (f"   gain {g[0]:+.4f} [{g[1]:+.4f}, {g[2]:+.4f}]" if g else ""))


if __name__ == "__main__":
    main()
