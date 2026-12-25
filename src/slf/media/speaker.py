"""Which diarized speaker is Trump, and which words he said.

1. A reference voice: the mean of L2-normalised speaker embeddings that are known to be his (the
   speaker who matches the human transcript's TRUMP turns in government footage, or failing that,
   the dominant speaker of his own speeches), with the least typical 20% left out.
2. Each speaker in a new recording is TRUMP if its cosine to the reference is at least `tau`.
   Speakers just below `tau` (within `band`) with a minute or more of speech make the recording
   ambiguous: it is dropped rather than guessed, since an impression or a similar voice would
   otherwise put another person's words in his mouth.
3. Each word goes to the speaker whose turn covers its midpoint. Words where Trump overlaps someone
   else, words in segments Whisper itself was unsure of, and words with no speaker nearby are dropped.

`attribution_vs_reference` scores the result against a human transcript of the same event, and
`choose_tau` picks the threshold that keeps precision at the target.
"""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from slf.media.textnorm import clean_asr_text, match_tokens

TRUMP, OTHER = "TRUMP", "OTHER"


def unit(v: Sequence[float]) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(a)
    return a / n if n > 0 else a


def build_reference(embeddings: Iterable[Sequence[float]], keep: float = 0.8) -> Dict[str, Any]:
    E = np.stack([unit(e) for e in embeddings])
    if len(E) < 3:
        raise ValueError(f"need at least 3 reference embeddings, got {len(E)}")
    c = unit(E.mean(axis=0))
    cos = E @ c
    k = max(3, int(round(keep * len(E))))
    kept = E[np.argsort(-cos)[:k]]
    c = unit(kept.mean(axis=0))
    cos_all = E @ c
    return {"centroid": c.round(6).tolist(), "n_used": int(k), "n_offered": int(len(E)),
            "cos_p05": float(np.quantile(cos_all, 0.05)), "cos_median": float(np.median(cos_all))}


def dominant_speaker(asr: Mapping[str, Any]) -> Tuple[Optional[str], float, float]:
    secs = asr.get("speaker_seconds") or {}
    if not secs:
        return None, 0.0, 0.0
    lab = max(secs, key=secs.get)
    total = sum(secs.values())
    return lab, secs[lab] / max(total, 1e-9), secs[lab]


def speaker_scores(asr: Mapping[str, Any], centroid: Sequence[float]) -> Dict[str, float]:
    c = unit(centroid)
    return {lab: float(unit(e) @ c) for lab, e in (asr.get("speaker_embeddings") or {}).items()}


def decide_speakers(asr: Mapping[str, Any], centroid: Sequence[float], tau: float, band: float = 0.05,
                    min_seconds: float = 60.0) -> Dict[str, Any]:
    scores = speaker_scores(asr, centroid)
    secs = asr.get("speaker_seconds") or {}
    trump = sorted(l for l, s in scores.items() if s >= tau)
    ambiguous = sorted(l for l, s in scores.items() if tau - band <= s < tau and secs.get(l, 0.0) >= min_seconds)
    return {"scores": {k: round(v, 4) for k, v in scores.items()}, "trump_labels": trump, "ambiguous_labels": ambiguous}


def _segment_ok(seg: Mapping[str, Any], min_logprob: float, max_compression: float, max_no_speech: float) -> bool:
    if float(seg.get("avg_logprob", 0.0)) < min_logprob:
        return False
    if float(seg.get("compression_ratio", 0.0)) > max_compression:
        return False
    if float(seg.get("no_speech_prob", 0.0)) > max_no_speech and float(seg.get("avg_logprob", 0.0)) < -0.5:
        return False
    return True


class _TurnLookup:
    """Which speakers are talking at given times: per speaker, merged intervals searched with numpy."""

    def __init__(self, turns: Sequence[Sequence[Any]]):
        by: Dict[str, List[Tuple[float, float]]] = {}
        for s_, e_, lab in turns:
            by.setdefault(str(lab), []).append((float(s_), float(e_)))
        self.labels = sorted(by)
        self.iv = []
        for lab in self.labels:
            merged: List[List[float]] = []
            for a, b in sorted(by[lab]):
                if merged and a <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], b)
                else:
                    merged.append([a, b])
            m = np.asarray(merged, dtype=np.float64)
            self.iv.append((m[:, 0], m[:, 1]))

    def active_matrix(self, t: np.ndarray) -> np.ndarray:
        """Boolean [len(t), n_labels]: label active at each time."""
        out = np.zeros((len(t), len(self.labels)), dtype=bool)
        for j, (st, en) in enumerate(self.iv):
            k = np.searchsorted(st, t, side="right") - 1
            ok = k >= 0
            out[ok, j] = t[ok] <= en[k[ok]]
        return out

    def distance_matrix(self, t: np.ndarray) -> np.ndarray:
        """Seconds from each time to each label's nearest interval (0 inside)."""
        out = np.full((len(t), len(self.labels)), np.inf)
        for j, (st, en) in enumerate(self.iv):
            k = np.searchsorted(st, t, side="right") - 1
            before = np.where(k >= 0, t - en[np.clip(k, 0, None)], np.inf)
            nxt = np.clip(k + 1, 0, len(st) - 1)
            after = np.where(k + 1 < len(st), st[nxt] - t, np.inf)
            out[:, j] = np.clip(np.minimum(before, after), 0, None)
        return out


def attribute_words(asr: Mapping[str, Any], trump_labels: Iterable[str], min_logprob: float = -1.0,
                    max_compression: float = 2.4, max_no_speech: float = 0.6,
                    max_gap_s: float = 1.0) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    """Turns `[{speaker, text}]` with TRUMP or OTHER, plus counts of kept and dropped words."""
    tl = set(trump_labels)
    look = _TurnLookup(asr.get("turns") or [])
    is_trump = np.array([lab in tl for lab in look.labels], dtype=bool)
    stats = {"words": 0, "trump_words": 0, "other_words": 0, "dropped_quality": 0, "dropped_overlap": 0,
             "dropped_no_speaker": 0, "logprob_sum": 0.0, "kept_segments": 0}
    # Flatten kept words; a dropped segment breaks runs (None marker)
    flat: List[Optional[Tuple[float, str]]] = []
    for seg in asr.get("segments") or []:
        words = seg.get("words") or []
        stats["words"] += len(words)
        if not _segment_ok(seg, min_logprob, max_compression, max_no_speech):
            stats["dropped_quality"] += len(words)
            flat.append(None)
            continue
        stats["kept_segments"] += 1
        stats["logprob_sum"] += float(seg.get("avg_logprob", 0.0))
        flat.extend((0.5 * (float(w[0]) + float(w[1])), str(w[2])) for w in words)
    idx = [i for i, x in enumerate(flat) if x is not None]
    cls_of: Dict[int, Optional[str]] = {}
    if idx and look.labels:
        t = np.array([flat[i][0] for i in idx])
        act = look.active_matrix(t)
        none = ~act.any(axis=1)
        if none.any():
            d = look.distance_matrix(t[none])
            near = d.argmin(axis=1)
            near_ok = d[np.arange(len(near)), near] <= max_gap_s
            sub = np.zeros((none.sum(), len(look.labels)), dtype=bool)
            sub[np.arange(len(near))[near_ok], near[near_ok]] = True
            act[none] = sub
        n_act = act.sum(axis=1)
        n_tr = (act & is_trump).sum(axis=1)
        for k, i in enumerate(idx):
            if n_act[k] == 0:
                stats["dropped_no_speaker"] += 1
                cls_of[i] = None
            elif n_tr[k] == n_act[k]:
                cls_of[i] = TRUMP
            elif n_tr[k] == 0:
                cls_of[i] = OTHER
            else:
                stats["dropped_overlap"] += 1
                cls_of[i] = None
    else:
        stats["dropped_no_speaker"] += len(idx)
    runs: List[Tuple[str, List[str]]] = []
    last: Optional[str] = None
    for i, x in enumerate(flat):
        cls = cls_of.get(i) if x is not None else None
        if cls is None:
            last = None
            continue
        stats["trump_words" if cls == TRUMP else "other_words"] += 1
        if cls == last and runs:
            runs[-1][1].append(x[1])
        else:
            runs.append((cls, [x[1]]))
        last = cls
    turns: List[Dict[str, str]] = []
    for cls, ws in runs:
        txt = clean_asr_text("".join(ws))
        if not txt:
            continue
        if turns and turns[-1]["speaker"] == cls:  # a dropped stretch split one speaker's run
            turns[-1]["text"] = f"{turns[-1]['text']} {txt}"
        else:
            turns.append({"speaker": cls, "text": txt})
    stats["mean_logprob"] = round(stats.pop("logprob_sum") / max(1, stats["kept_segments"]), 4)
    dropped = stats["dropped_quality"] + stats["dropped_overlap"] + stats["dropped_no_speaker"]
    stats["dropped_frac"] = round(dropped / max(1, stats["words"]), 4)
    return turns, stats


def _labelled_tokens(turns: Sequence[Mapping[str, str]]) -> Tuple[List[str], List[str]]:
    toks, labs = [], []
    for t in turns:
        ws = match_tokens(t.get("text", ""))
        toks.extend(ws)
        labs.extend([TRUMP if str(t.get("speaker", "")).upper() == TRUMP else OTHER] * len(ws))
    return toks, labs


def attribution_vs_reference(pred_turns: Sequence[Mapping[str, str]], ref_turns: Sequence[Mapping[str, str]]) -> Dict[str, float]:
    """Word-level agreement with a human transcript of the same event.

    precision: of the predicted-TRUMP words that align to the reference, the share the reference
    gives to TRUMP. recall: of the reference's TRUMP words, the share aligned to predicted-TRUMP words.
    """
    rt, rl = _labelled_tokens(ref_turns)
    pt, pl = _labelled_tokens(pred_turns)
    sm = SequenceMatcher(None, rt, pt, autojunk=False)
    tp = fp = matched = 0
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            matched += 1
            if pl[b + k] == TRUMP:
                if rl[a + k] == TRUMP:
                    tp += 1
                else:
                    fp += 1
    ref_trump = sum(1 for x in rl if x == TRUMP)
    pred_trump = sum(1 for x in pl if x == TRUMP)
    return {"precision": tp / max(1, tp + fp), "recall": tp / max(1, ref_trump), "tp": tp, "fp": fp,
            "ref_trump_words": ref_trump, "pred_trump_words": pred_trump,
            "ref_words_matched": matched / max(1, len(rt)), "pred_trump_unaligned": 1 - (tp + fp) / max(1, pred_trump)}


def choose_tau(items: Sequence[Mapping[str, Any]], centroid: Sequence[float], taus: Sequence[float],
               target_precision: float = 0.99) -> Dict[str, Any]:
    """Pick the lowest tau whose pooled precision meets the target on calibration items.

    Each item: {"asr": asr record, "ref_turns": human transcript turns}.
    """
    rows = []
    cache: Dict[Tuple[int, Tuple[str, ...]], Dict[str, float]] = {}
    for tau in taus:
        tp = fp = ref = 0
        for n, it in enumerate(items):
            labs = tuple(decide_speakers(it["asr"], centroid, tau)["trump_labels"])
            if (n, labs) not in cache:
                turns, _ = attribute_words(it["asr"], labs)
                cache[(n, labs)] = attribution_vs_reference(turns, it["ref_turns"])
            m = cache[(n, labs)]
            tp, fp, ref = tp + m["tp"], fp + m["fp"], ref + m["ref_trump_words"]
        rows.append({"tau": round(float(tau), 3), "precision": tp / max(1, tp + fp), "recall": tp / max(1, ref)})
    ok = [r for r in rows if r["precision"] >= target_precision]
    pick = min(ok, key=lambda r: r["tau"]) if ok else max(rows, key=lambda r: (r["precision"], r["tau"]))
    return {"tau": pick["tau"], "met_target": bool(ok), "target_precision": target_precision, "sweep": rows}
