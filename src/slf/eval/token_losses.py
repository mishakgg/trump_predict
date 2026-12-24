"""Which tokens does the context header help?

  score    loss of every Trump token under three headers, in the same windows, one .npz per speech:
             correct     the speech's own header, repeated in every window as in training
             no_posts    same event metadata, posts emptied the way training's post dropout does it
             wrong_date  same event metadata, posts of another speech at least 60 days away
  analyze  gain of the correct header by word class, first use or repeat, with speech bootstrap CIs

The word classes are fixed here, before any gain is seen. The gain is in bits: `no_posts - correct` is what
the right posts add over none, `wrong_date - correct` is what they add over posts from another time.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import time
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from slf.header_budget import drop_title, fit_header_to_budget, resolve_header_cap
from slf.training.sft_lora import (
    _RECENT_POSTS_BLOCK_RE, _resolve_text_backbone_and_lm_head, build_speech_spans, chunk_speech_tokens,
    drop_recent_posts_from_header, tokenize_spans_with_exact_mask,
)

logger = logging.getLogger(__name__)

CONDITIONS = ("correct", "no_posts", "wrong_date")
MAX_SEQ_LEN, OVERLAP, HEADER_TOKENS = 8192, 2048, 1536  # as in the 9B and 27B training runs
IGNORE = -100


# ---------------------------------------------------------------- speeches and headers


def load_speeches(path: Path) -> List[Dict[str, Any]]:
    out = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if isinstance(r.get("turns"), str):
                    r["turns"] = json.loads(r["turns"])
                out.append(r)
    return out


def evenly_spaced(rows: Sequence[Dict[str, Any]], n: Optional[int]) -> List[Dict[str, Any]]:
    """`n` rows spread evenly over the date order (all of them if there are fewer)."""
    rows = sorted(rows, key=lambda r: (str(r["speech_date"]), str(r["doc_id"])))
    if not n or n >= len(rows):
        return rows
    return [rows[i] for i in np.linspace(0, len(rows) - 1, n).round().astype(int)]


def safe_name(doc_id: str) -> str:
    return re.sub(r"[^\w.-]", "_", str(doc_id))


def claim_out_dir(out_dir: Path, settings: Mapping[str, Any]) -> None:
    """Remember the settings of a resumable run, and refuse to mix two different ones in a folder."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path, new = out_dir / "run.json", json.loads(json.dumps(settings, default=str))
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        diff = {k for k in {*old, *new} if old.get(k) != new.get(k)}
        if diff:
            raise SystemExit(f"{out_dir} holds results with other settings for {sorted(diff)}; use another folder")
    else:
        path.write_text(json.dumps(new, indent=2), encoding="utf-8")


def posts_block(header: str) -> str:
    """The `[RECENT_POSTS]` block, or an empty string if it has no posts."""
    m = _RECENT_POSTS_BLOCK_RE.search(header or "")
    return m.group(0) if m and "<NO_RECENT_POSTS>" not in m.group(0) else ""


def pick_donor(rec: Mapping[str, Any], pool: Sequence[Mapping[str, Any]], seed: int, min_days: int = 60) -> Mapping[str, Any]:
    """A speech with posts at least `min_days` away; always the same one for a given seed."""
    day = date.fromisoformat(str(rec["speech_date"])[:10])
    far = [r for r in pool if posts_block(r["context_header"])
           and abs((date.fromisoformat(str(r["speech_date"])[:10]) - day).days) >= min_days]
    if not far:
        raise ValueError(f"no speech with posts at least {min_days} days from {rec['doc_id']}")
    return random.Random(f"{seed}|{rec['doc_id']}").choice(sorted(far, key=lambda r: str(r["doc_id"])))


def condition_headers(rec: Mapping[str, Any], donor: Optional[Mapping[str, Any]], *, no_title: bool = False) -> Dict[str, str]:
    """Header text per condition; without a donor there is no `wrong_date`."""
    own = str(rec.get("context_header") or "").strip()
    if no_title:
        own = drop_title(own)
    out = {"correct": own, "no_posts": drop_recent_posts_from_header(own)}
    if donor is not None:
        out["wrong_date"] = _RECENT_POSTS_BLOCK_RE.sub(lambda _: posts_block(donor["context_header"]), own)
    return out


def encode_header(tok: Any, header: str, max_seq_len: int = MAX_SEQ_LEN, max_header_tokens: int = HEADER_TOKENS) -> List[int]:
    """Header token ids exactly as `prepare_speech_chunks` builds them."""
    cap = resolve_header_cap(max_seq_len, max_header_tokens)
    text = f"{header.strip()}\n\n" if header.strip() else ""
    return [int(t) for t in tok.encode(fit_header_to_budget(tok, text, cap), add_special_tokens=False)][:cap]


# ---------------------------------------------------------------- tokens and windows


def trump_tokens(tok: Any, rec: Mapping[str, Any]) -> Dict[str, Any]:
    """Body token ids, and for every token with a training loss its place in Trump's own text."""
    spans = build_speech_spans(rec)[1]
    ids, labels, n_bytes = tokenize_spans_with_exact_mask(tok, spans)
    enc = tok("".join(t for t, _ in spans), add_special_tokens=False, return_offsets_mapping=True)
    assert list(enc["input_ids"]) == ids, "offsets need the same tokens as training"
    turns, cursor, text = [], 0, ""
    for t, is_trump in spans:
        if is_trump:
            text += "\n\n" if text else ""
            turns.append((cursor, cursor + len(t), len(text)))
            text += t
        cursor += len(t)
    at, start, end, turn = [], [], [], []
    k = 0
    for i, (label, (s, e)) in enumerate(zip(labels, enc["offset_mapping"])):
        if label == IGNORE:
            continue
        while turns[k][1] <= s:
            k += 1
        a, b, shift = turns[k]
        at.append(i); start.append(max(s, a) - a + shift); end.append(min(e, b) - a + shift); turn.append(k)
    return {"ids": ids, "at": np.asarray(at, dtype=np.int64), "start": np.asarray(start, dtype=np.int32),
            "end": np.asarray(end, dtype=np.int32), "turn": np.asarray(turn, dtype=np.int32), "text": text, "n_bytes": n_bytes}


def speech_windows(n_body: int, at: np.ndarray, header_len: int, max_seq_len: int = MAX_SEQ_LEN,
                   overlap: int = OVERLAP) -> List[Tuple[int, int, np.ndarray]]:
    """Training's own windows as (start, end, positions scored there); each position occurs once."""
    labels = np.full(n_body, IGNORE)
    labels[at] = at
    chunks = chunk_speech_tokens(  # positions stand in for token ids, so the result says where each window lies
        sample_id="", doc_id="", header_ids=[-1] * header_len, body_ids=range(n_body), body_labels=labels.tolist(),
        recency_weight=1.0, max_seq_len=max_seq_len, overlap_tokens=overlap, max_header_tokens=header_len)
    out = []
    for c in chunks:
        body = c.input_ids[header_len:]
        out.append((body[0], body[-1] + 1, np.asarray([x for x in c.labels if x != IGNORE])))
    return out


def window_nll(model: Any, header: Sequence[int], body: Sequence[int], scored: np.ndarray, slice_tokens: int = 512) -> np.ndarray:
    """Loss in nats of the body positions `scored`. Logits exist for `slice_tokens` positions at a time only."""
    import torch

    backbone, head = _resolve_text_backbone_and_lm_head(model)
    device = next(model.parameters()).device
    ids = torch.tensor([list(header) + list(body)], device=device)
    with torch.inference_mode():
        hidden = backbone(input_ids=ids, use_cache=False).last_hidden_state[0]
        target = torch.as_tensor(scored + len(header), device=device)
        out = [torch.nn.functional.cross_entropy(head(hidden[t - 1]).float(), ids[0, t], reduction="none").cpu()
               for t in target.split(slice_tokens)]
    return torch.cat(out).numpy()


def score_speech(model: Any, tok: Any, rec: Mapping[str, Any], donor: Optional[Mapping[str, Any]] = None, *,
                 conditions: Sequence[str] = CONDITIONS, no_title: bool = False, max_seq_len: int = MAX_SEQ_LEN, overlap: int = OVERLAP, max_header_tokens: int = HEADER_TOKENS) -> Dict[str, Any]:
    t = trump_tokens(tok, rec)
    text = condition_headers(rec, donor, no_title=no_title)
    headers = {c: encode_header(tok, text[c], max_seq_len, max_header_tokens) for c in conditions}
    # Room for the longest of these headers, so that all conditions share windows and none exceeds the limit
    longest = max(map(len, headers.values()))
    nll = {c: np.full(len(t["at"]), np.nan, dtype=np.float32) for c in conditions}
    row = {int(p): i for i, p in enumerate(t["at"])}
    for start, end, scored in speech_windows(len(t["ids"]), t["at"], longest, max_seq_len, overlap):
        rows = [row[int(p)] for p in scored]
        for c in conditions:
            nll[c][rows] = window_nll(model, headers[c], t["ids"][start:end], scored - start)
    if any(np.isnan(x).any() for x in nll.values()):
        raise RuntimeError(f"{rec['doc_id']}: a token was not scored, or its loss is not a number")
    return {"token_ids": np.asarray(t["ids"], dtype=np.int32)[t["at"]], "start": t["start"], "end": t["end"], "turn": t["turn"],
            **{f"nll_{c}": x for c, x in nll.items()}, "text": np.frombuffer(t["text"].encode("utf-8"), dtype=np.uint8),
            "n_bytes": t["n_bytes"], "doc_id": str(rec["doc_id"]), "genre": str(rec.get("genre", "")),
            "speech_date": str(rec["speech_date"]), "donor_id": str(donor["doc_id"]) if donor else "",
            "conditions": np.asarray(conditions), "header_tokens": np.asarray([len(headers[c]) for c in conditions])}


def run_score(args: argparse.Namespace, model: Any = None, tok: Any = None) -> None:
    every = load_speeches(args.speeches)
    keep = {g.upper() for g in args.genres or []}
    todo = evenly_spaced([r for r in every if not keep or str(r.get("genre", "")).upper() in keep], args.max_docs)
    claim_out_dir(args.out_dir, {k: getattr(args, k) for k in ("speeches", "model_id", "adapter", "precision", "conditions", "drop_title", "seed")})
    path = lambda r: args.out_dir / f"{safe_name(r['doc_id'])}.npz"
    left = [r for r in todo if not path(r).exists()]
    logger.info("%d speeches, %d already scored", len(todo), len(todo) - len(left))
    if left and model is None:
        from slf.rl.keyword_pilot import load_base

        model, tok = load_base(args.model_id, args.precision)
        if args.adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, args.adapter)
        model.eval()
    t0, n = time.time(), 0
    for i, r in enumerate(left, 1):
        donor = pick_donor(r, every, args.seed) if "wrong_date" in args.conditions else None
        res = score_speech(model, tok, r, donor, conditions=args.conditions, no_title=args.drop_title)
        if not len(res["token_ids"]):
            continue
        tmp = path(r).with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **res)
        os.replace(tmp, path(r))
        n += len(res["token_ids"])
        bits = ", ".join(f"{c} {float(np.mean(res[f'nll_{c}'])) / np.log(2):.4f}" for c in args.conditions)
        logger.info("%d/%d %s: %d tokens, bits/token %s, %.0f scored tokens/s", i, len(left), r["doc_id"], len(res["token_ids"]),
                    bits, n / (time.time() - t0))


# ---------------------------------------------------------------- word classes (fixed before looking at gains)

CLASSES = ("person_org_names", "places", "numbers", "other_nouns", "other_content", "function_words", "stage_notes", "punctuation")
_NOTE_RE = re.compile(r"\[[^\[\]\n]{0,300}\]")  # `[ Laughter ]`: written by the transcriber, but trained as Trump's text
_WORD_RE = re.compile(r"\d[\d,.]*\d|\d|[^\W\d_]+(?:['\u2019-][^\W\d_]+)*|\S")
_NUMBER_WORDS = frozenset("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
                          "eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million billion trillion".split())
_PLACES = frozenset("""america china russia ukraine iran iraq israel gaza mexico canada europe asia africa japan korea india germany france britain
england poland hungary turkey syria egypt qatar saudi arabia venezuela cuba greenland panama taiwan afghanistan pakistan washington york florida
texas california pennsylvania michigan ohio georgia arizona nevada wisconsin carolina iowa hampshire virginia jersey chicago angeles francisco
london paris moscow beijing jerusalem""".split())
_VERBAL_RE = re.compile(r"(?:ing|ed|ly|ful|ous|ive|able|ible|less|est|ize|ized)$")

Word = Tuple[int, int, str]  # start, end, class


def _spacy_words(nlp: Any, text: str) -> List[Word]:
    out = []
    for t in nlp(text):
        w = t.text
        if t.is_space or t.is_punct or t.pos_ == "SYM" or not any(c.isalnum() for c in w):
            c = "punctuation"
        elif t.pos_ == "NUM" or w[0].isdigit():
            c = "numbers"
        elif t.is_stop and not (t.ent_type_ and len(w) > 1 and w.isupper()):  # "US" is a place, "us" is not
            c = "function_words"
        elif t.ent_type_ in ("PERSON", "ORG", "NORP"):
            c = "person_org_names"
        elif t.ent_type_ in ("GPE", "LOC", "FAC"):
            c = "places"
        elif t.pos_ in ("NOUN", "PROPN"):
            c = "other_nouns"
        elif t.pos_ in ("VERB", "ADJ", "ADV"):
            c = "other_content"
        else:
            c = "function_words"
        out.append((t.idx, t.idx + len(w), c))
    return out


def _rule_words(text: str) -> List[Word]:
    """Rough stand-in for spaCy: capitals inside a sentence are names, common endings mark verbs and adjectives."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    out: List[Word] = []
    sentence_start = True
    for m in _WORD_RE.finditer(text):
        w, low = m.group(), m.group().lower().replace("\u2019", "'")
        if not w[0].isalnum():
            c = "punctuation"
        elif w[0].isdigit() or low in _NUMBER_WORDS:
            c = "numbers"
        elif low in ENGLISH_STOP_WORDS or "'" in low or low == "i":
            c = "function_words"
        elif w[0].isupper() and low in _PLACES:
            c = "places"
        elif w[0].isupper() and not sentence_start:
            c = "person_org_names"
        else:
            c = "other_content" if _VERBAL_RE.search(low) else "other_nouns"
        sentence_start = w in ".?!\"\u201c" if c == "punctuation" else False
        out.append((m.start(), m.end(), c))
    return out


def load_tagger(name: str = "auto") -> Tuple[str, Callable[[str], List[Word]]]:
    if name != "rules":
        try:
            import spacy

            nlp = spacy.load("en_core_web_sm", exclude=["parser", "lemmatizer"])
            nlp.max_length = 5_000_000
            return "spacy", lambda text: _spacy_words(nlp, text)
        except (ImportError, OSError) as e:
            if name == "spacy":
                raise
            logger.warning("spaCy with en_core_web_sm is missing (%s): using rough rules for the word classes", e)
    return "rules", _rule_words


def classify_tokens(text: str, start: np.ndarray, end: np.ndarray, words: Sequence[Word]) -> Tuple[np.ndarray, np.ndarray]:
    """Class index of each model token, and whether it belongs to the first use of its word in the speech.

    A model token belongs to the word that holds its first visible character. Pure white space is punctuation.
    """
    char_word = np.full(len(text) + 1, -1)
    cls, first, seen = [], [], set()
    for i, (s, e, c) in enumerate(words):
        char_word[s:e] = i
        key = text[s:e].lower()
        cls.append(CLASSES.index(c)); first.append(key not in seen)
        seen.add(key)
    note = np.zeros(len(text) + 1, dtype=bool)
    for m in _NOTE_RE.finditer(text):
        note[m.start() : m.end()] = True
    punct, notes = CLASSES.index("punctuation"), CLASSES.index("stage_notes")
    out, is_first = np.full(len(start), punct), np.zeros(len(start), dtype=bool)
    for k, (s, e) in enumerate(zip(start.tolist(), end.tolist())):
        while s < e and text[s].isspace():
            s += 1
        if s < e:
            w = char_word[s]
            out[k] = notes if note[s] else (cls[w] if w >= 0 else punct)
            is_first[k] = w >= 0 and first[w]
    return out, is_first


# ---------------------------------------------------------------- analysis


def group_table(sums: np.ndarray, names: Sequence[str], n_boot: int = 2000, seed: int = 0) -> Dict[str, Dict[str, Any]]:
    """`sums` is [speech, group, (tokens, gain over no posts, gain over wrong date)], gains in bits.

    Whole speeches are resampled. The groups must cover every token once: shares are taken over all of them.
    """
    weights = np.random.default_rng(seed).multinomial(len(sums), np.full(len(sums), 1 / len(sums)), size=n_boot)
    draws = np.concatenate([sums.sum(0)[None], np.einsum("bs,sgk->bgk", weights, sums)])
    with np.errstate(divide="ignore", invalid="ignore"):
        per_token = draws[..., 1:] / draws[..., :1]
        share = draws / draws.sum(1, keepdims=True)

    def ci(x: np.ndarray) -> Dict[str, Optional[float]]:
        if not np.isfinite(x[0]):
            return {"value": None, "ci_lo": None, "ci_hi": None}
        lo, hi = np.nanpercentile(np.where(np.isfinite(x[1:]), x[1:], np.nan), [2.5, 97.5])
        return {"value": round(float(x[0]), 6), "ci_lo": round(float(lo), 6), "ci_hi": round(float(hi), 6)}

    out = {}
    for g, name in enumerate(names):
        out[name] = {"n_tokens": int(draws[0, g, 0]), "token_share": round(float(share[0, g, 0]), 4)}
        for k, base in enumerate(CONDITIONS[1:]):
            out[name][f"gain_vs_{base}"] = ci(per_token[:, g, k])
            out[name][f"share_of_gain_vs_{base}"] = ci(share[:, g, k + 1])
    return out


def analyze(files: Sequence[Path], tagger: str = "auto", n_boot: int = 2000) -> Dict[str, Any]:
    name, tag = load_tagger(tagger)
    by_class, by_use, by_both, n_bytes, bits, docs = [], [], [], [], [], []
    punct = CLASSES.index("punctuation")
    both = [f"{c} / {u}" for c in CLASSES if c != "punctuation" for u in ("first", "repeat")] + ["punctuation"]
    for path in files:
        z = np.load(path)
        missing = [c for c in CONDITIONS if f"nll_{c}" not in z]
        if missing:
            raise SystemExit(f"{path} has no losses for {', '.join(missing)}: analyze needs all three conditions")
        text = z["text"].tobytes().decode("utf-8")
        cls, first = classify_tokens(text, z["start"], z["end"], tag(text))
        nll = [z[f"nll_{c}"].astype(np.float64) / np.log(2) for c in CONDITIONS]
        x = np.stack([np.ones(len(cls)), nll[1] - nll[0], nll[2] - nll[0]], 1)
        one = np.zeros((len(CLASSES), 2, 3))
        np.add.at(one, (cls, np.where(first, 0, 1)), x)
        words, rest = np.delete(one, punct, 0), one[punct].sum(0, keepdims=True)
        by_class.append(one.sum(1))
        by_use.append(np.concatenate([words.sum(0), rest]))
        by_both.append(np.concatenate([words.reshape(-1, 3), rest]))
        n_bytes.append(float(z["n_bytes"])); bits.append([v.sum() for v in nll]); docs.append(str(z["doc_id"]))
    if not docs:
        raise SystemExit("no .npz files to analyze")
    total, size = np.asarray(bits), np.asarray(n_bytes)
    w = np.random.default_rng(0).multinomial(len(docs), np.full(len(docs), 1 / len(docs)), size=n_boot)
    out: Dict[str, Any] = {"n_speeches": len(docs), "n_tokens": int(np.sum(by_class, axis=(0, 1))[0]), "tagger": name,
                           "bits_per_byte": {c: round(float(total[:, i].sum() / size.sum()), 5) for i, c in enumerate(CONDITIONS)}}
    for i, c in enumerate(CONDITIONS[1:], 1):
        d = total[:, i] - total[:, 0]
        lo, hi = np.percentile((w @ d) / (w @ size), [2.5, 97.5])
        out[f"bpb_gain_vs_{c}"] = {"value": round(float(d.sum() / size.sum()), 6), "ci_lo": round(float(lo), 6), "ci_hi": round(float(hi), 6)}
    out["classes"] = group_table(np.stack(by_class), CLASSES, n_boot)
    out["first_or_repeat"] = group_table(np.stack(by_use), ("first", "repeat", "punctuation"), n_boot)
    out["class_by_use"] = group_table(np.stack(by_both), both, n_boot)
    return out


def print_report(r: Mapping[str, Any]) -> None:
    ci = lambda d, f: "-" if d["value"] is None else f"{d['value']:{f}} [{d['ci_lo']:{f}}, {d['ci_hi']:{f}}]"
    print(f"{r['n_speeches']} speeches, {r['n_tokens']} Trump tokens, word classes from {r['tagger']}")
    print("bits per byte: " + ", ".join(f"{k} {v:.5f}" for k, v in r["bits_per_byte"].items()))
    for c in CONDITIONS[1:]:
        print(f"gain of the correct header over {c}: {ci(r[f'bpb_gain_vs_{c}'], '+.5f')} bits per byte")
    for part in ("classes", "first_or_repeat", "class_by_use"):
        print(f"\n{part:<28}{'tokens':>9}{'share':>7}  {'bits/token vs no_posts':<29}{'share of gain':<23}{'bits/token vs wrong_date':<29}share of gain")
        for g, d in r[part].items():
            print(f"{g:<28}{d['n_tokens']:>9}{d['token_share']:>7.1%}  " + "".join(
                f"{ci(d[f'gain_vs_{c}'], '+.4f'):<29}{ci(d[f'share_of_gain_vs_{c}'], '.0%'):<23}" for c in CONDITIONS[1:]))


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "huggingface_hub", "kernels", "transformers"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("score")
    s.add_argument("--speeches", type=Path, required=True)
    s.add_argument("--model-id", required=True)
    s.add_argument("--adapter")
    s.add_argument("--precision", choices=["bf16", "4bit"], default="bf16")
    s.add_argument("--out-dir", type=Path, required=True)
    s.add_argument("--max-docs", type=int, help="evenly spaced by date")
    s.add_argument("--genres", nargs="+")
    s.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS), help="`no_posts` alone also works for speeches without posts")
    s.add_argument("--drop-title", action="store_true", help="remove the TITLE line, which can be written after the event")
    s.add_argument("--seed", type=int, default=0, help="choice of the wrong-date speech")
    a = sub.add_parser("analyze")
    a.add_argument("--dir", type=Path, required=True, help="output folder of `score`")
    a.add_argument("--out", type=Path, help="default: <dir>/analysis.json")
    a.add_argument("--tagger", choices=["auto", "spacy", "rules"], default="auto")
    args = p.parse_args(argv)
    if args.command == "score":
        run_score(args)
    else:
        r = analyze(sorted(args.dir.glob("*.npz")), args.tagger)
        (args.out or args.dir / "analysis.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
        print_report(r)


if __name__ == "__main__":
    main()
