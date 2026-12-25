"""Paired next-word benchmark: our models against frontier APIs on the same questions.

  build   fix the questions (prospective speeches only) before any model sees them
  local   score a Qwen model, whole words rather than single tokens
  api     ask a frontier model, stopping BEFORE a hard token cap; the key is read from the environment
  ngram   trigram baseline
  report  accuracy per model and paired differences with speech-level 95% CIs

Every model gets the same `matched` context: event metadata, the newest posts, the last part of the
transcript. Questions are ordered so that the first N come from N different speeches, so a model
with a small budget answers a well-spread prefix of the same list. `local --context full` shows what
our model does with its normal, longer context; it is not a like-for-like arm.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from slf.baselines.frontier import (
    SYSTEM_PROMPT, FrontierEvaluator, FrontierRequest, build_next_word_prompt, parse_next_word_response,
)
from slf.eval.metrics import normalize_word
from slf.eval.replay import build_speech_segments
from slf.rl.reward import speech_cluster_bootstrap_ci

logger = logging.getLogger(__name__)

TRANSCRIPT_CHARS = {"matched": 1500, "full": 12000}
MATCHED_POSTS, MATCHED_POST_CHARS = 5, 280
MAX_OUTPUT_TOKENS = 64
_WORD_RE = re.compile(r"[a-z][a-z'\u2019-]*$")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------- questions


def short_header(header: str) -> str:
    """Metadata plus the newest posts, each cut to `MATCHED_POST_CHARS`."""
    meta, sep, posts = header.strip().partition("[RECENT_POSTS]")
    if not sep:
        return meta.strip()
    items = [p.strip() for p in re.split(r"\n(?=<[A-Z_]+> \[)", posts.replace("[/RECENT_POSTS]", "")) if p.strip()]
    kept = [p[:MATCHED_POST_CHARS] for p in items[-MATCHED_POSTS:]]
    return "\n".join([meta.strip(), "[RECENT_POSTS]", *kept, "[/RECENT_POSTS]"])


def _tail(text: str, chars: int) -> str:
    if len(text) <= chars:
        return text
    cut = text[-chars:]
    return cut[cut.find(" ") + 1 :]


def speech_positions(rec: Mapping[str, Any], min_before: int = 60, min_in_turn: int = 12) -> List[Tuple[str, str]]:
    """Every (transcript so far, next word) in Trump's own turns, once enough has been said."""
    out: List[Tuple[str, str]] = []
    done = ""
    for seg in build_speech_segments(rec, include_context=False):
        if seg.is_scored:
            words = list(re.finditer(r"\S+", seg.text))
            before = len(done.split())
            for i in range(min_in_turn, len(words)):
                target = normalize_word(words[i].group())
                if before + i >= min_before and _WORD_RE.match(target):
                    out.append((done + seg.text[: words[i - 1].end()], target))
        done += seg.text
    return out


def build_questions(speeches: Sequence[Mapping[str, Any]], n: int, seed: str = "frontier-v2") -> List[Dict[str, Any]]:
    """Round-robin over speeches in a fixed pseudo-random order; positions are pseudo-random too."""
    rank = lambda *k: hashlib.sha256("|".join(map(str, (seed, *k))).encode()).hexdigest()
    pools = []
    for rec in sorted(speeches, key=lambda r: rank(r["doc_id"])):
        pos = speech_positions(rec)
        order = sorted(range(len(pos)), key=lambda i: rank(rec["doc_id"], i))
        if pos:
            pools.append((rec, pos, order))
    out: List[Dict[str, Any]] = []
    turn = 0
    while len(out) < n and any(turn < len(o) for _, _, o in pools):
        for rec, pos, order in pools:
            if turn < len(order) and len(out) < n:
                text, target = pos[order[turn]]
                header = str(rec.get("context_header") or "")
                out.append({
                    "qid": f"{rec['doc_id']}#{order[turn]}", "doc_id": str(rec["doc_id"]), "genre": str(rec.get("genre", "")),
                    "speech_date": str(rec["speech_date"]), "target": target,
                    "matched": {"header": short_header(header), "transcript": _tail(text, TRANSCRIPT_CHARS["matched"])},
                    "full": {"header": header.strip(), "transcript": _tail(text, TRANSCRIPT_CHARS["full"])},
                })
        turn += 1
    return out


# ---------------------------------------------------------------- our models


def rank_words(cands: Sequence[Tuple[List[str], List[float]]], k: int = 5) -> List[str]:
    """Merge candidate continuations into words.

    Each candidate is its token texts and log-probs. Tokens are joined until the next one starts a new
    word, so a word split into pieces is judged as a word. Spellings that normalise alike add up.
    """
    probs: Dict[str, float] = defaultdict(float)
    for texts, lps in cands:
        word, lp = texts[0], lps[0]
        for t, x in zip(texts[1:], lps[1:]):
            if not t or not (t[0].isalnum() or t[0] in "'\u2019-"):
                break
            word, lp = word + t, lp + x
        w = normalize_word(word.strip().split()[0]) if word.strip() else ""
        if w and w[0].isalnum():
            probs[w] += math.exp(lp)
    return [w for w, _ in sorted(probs.items(), key=lambda kv: -kv[1])[:k]]


def predict_words(model: Any, tok: Any, prompt: str, *, first: int = 12, extra: int = 4) -> List[str]:
    import torch

    ids = torch.tensor([tok.encode(prompt, add_special_tokens=False)], device=next(model.parameters()).device)
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        lp = torch.log_softmax(out.logits[0, -1].float(), -1)
        starts = [i for i in torch.topk(lp, 40).indices.tolist() if tok.decode([i]).strip()[:1].isalnum()][:first]
        if not starts:
            return []
        # Read the prompt once, then copy its cache to one row per candidate word
        cache = out.past_key_values
        cache.reorder_cache(torch.zeros(len(starts), dtype=torch.long, device=ids.device))
        cur, steps, new = torch.tensor(starts, device=ids.device)[:, None], [], []
        for _ in range(extra):
            step = torch.log_softmax(model(input_ids=cur, past_key_values=cache, use_cache=True).logits[:, -1].float(), -1)
            cur = step.argmax(-1, keepdim=True)
            steps.append(step.gather(-1, cur)[:, 0].tolist())
            new.append(cur[:, 0].tolist())
    cands = []
    for b, s in enumerate(starts):
        cands.append(([tok.decode([s])] + [tok.decode([t[b]]) for t in new], [float(lp[s])] + [x[b] for x in steps]))
    return rank_words(cands)


def run_local(args: argparse.Namespace) -> None:
    from peft import PeftModel

    from slf.rl.keyword_pilot import load_base

    qs = read_jsonl(args.dir / "questions.jsonl")[: args.limit]
    path = args.dir / f"answers_{args.name}.jsonl"
    done = {r["qid"]: r for r in (read_jsonl(path) if path.exists() else [])}
    todo = [q for q in qs if q["qid"] not in done]
    if not todo:
        return
    base, tok = load_base(args.model_id, args.precision)
    model = (PeftModel.from_pretrained(base, args.adapter) if args.adapter else base).eval()
    for i, q in enumerate(todo, 1):
        c = q[args.context]
        # A trailing space would change tokenisation; the next word then starts with its usual space token
        done[q["qid"]] = {"qid": q["qid"], "top5": predict_words(model, tok, f"{c['header']}\n\n{c['transcript']}".rstrip())}
        if i % 50 == 0 or i == len(todo):
            write_jsonl(path, [done[x["qid"]] for x in qs if x["qid"] in done])
            hits = [x["target"] in done[x["qid"]]["top5"][:1] for x in qs if x["qid"] in done]
            logger.info("%s %d/%d top1=%.3f", args.name, len(hits), len(qs), sum(hits) / len(hits))


# ---------------------------------------------------------------- frontier APIs


class TokenBudget:
    """Reserve a pessimistic estimate before each call, so parallel calls cannot pass the cap."""

    def __init__(self, cap: int, used: int = 0) -> None:
        self.cap, self.used, self.reserved = cap, used, 0
        self._lock = threading.Lock()

    def reserve(self, n: int) -> bool:
        with self._lock:
            if self.used + self.reserved + n > self.cap:
                return False
            self.reserved += n
            return True

    def settle(self, reserved: int, actual: int) -> None:
        with self._lock:
            self.reserved -= reserved
            self.used += actual


def pessimistic_tokens(req: FrontierRequest) -> int:
    return len((req.system_prompt + req.user_prompt).encode("utf-8")) // 3 + 50 + req.max_tokens


def cost_function(max_usd: float, price_in: float, price_out: float) -> Callable[[int, int], int]:
    """Cost of a call: tokens, or millionths of a dollar when there is a dollar cap (prices are per 1M tokens)."""
    if not max_usd:
        return lambda i, o: i + o
    if price_in <= 0 or price_out <= 0:
        raise SystemExit("--max-usd needs --price-in and --price-out")
    # Prompts of 1,024 tokens and more can be billed as a cache write, which costs 25% extra
    return lambda i, o: math.ceil(i * price_in * (1.25 if i >= 1024 else 1.0) + o * price_out)


def run_api(args: argparse.Namespace, evaluator: Optional[FrontierEvaluator] = None) -> Dict[str, Any]:
    qs = read_jsonl(args.dir / "questions.jsonl")[: args.limit]
    ev = evaluator or FrontierEvaluator(args.provider, args.model_id, cache_path=args.dir / f"cache_{args.name}.jsonl", max_retries=3,
                                        reasoning_effort=args.reasoning_effort)
    cost = cost_function(args.max_usd, args.price_in, args.price_out)
    budget = TokenBudget(int(args.max_usd * 1e6) if args.max_usd else args.max_tokens_total)
    cache = ev.cache_path
    if cache.exists():  # tokens of earlier, interrupted runs count towards the cap
        budget.used = sum(cost(r["input_tokens"], r["output_tokens"]) for r in read_jsonl(cache))
    answers: Dict[str, List[str]] = {}
    errors: List[str] = []
    stop = threading.Event()

    def ask(q: Mapping[str, Any]) -> None:
        c = q["matched"]
        req = FrontierRequest("next_word", ev.provider, ev.model, SYSTEM_PROMPT,
                              build_next_word_prompt(c["header"], c["transcript"]), 0.0, args.max_output_tokens)
        if not ev.cache.has(req.cache_key()):
            need = cost(pessimistic_tokens(req) - req.max_tokens, req.max_tokens)
            if stop.is_set() or not budget.reserve(need):
                stop.set()
                return
            try:
                r = ev.complete(req)
            except Exception as e:  # noqa: BLE001 - one failure must not lose the rest
                budget.settle(need, need)  # unknown usage: count the worst case
                errors.append(re.sub(r"sk-[\w*.-]+", "[key]", f"{type(e).__name__}: {e}")[:300])
                if len(errors) >= 5:
                    stop.set()
                return
            budget.settle(need, cost(r.input_tokens, r.output_tokens))
        else:
            r = ev.cache.get(req.cache_key())
        answers[q["qid"]] = parse_next_word_response(r.raw_text)

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(ask, qs))
    write_jsonl(args.dir / f"answers_{args.name}.jsonl", [{"qid": q["qid"], "top5": answers[q["qid"]]} for q in qs if q["qid"] in answers])
    out = {"model": ev.model, "answered": len(answers), "asked": len(qs), "tokens_used": budget.used, "cap": budget.cap, "errors": errors}
    if args.max_usd:
        rows = read_jsonl(cache) if cache.exists() else []
        out |= {"tokens_used": sum(r["input_tokens"] + r["output_tokens"] for r in rows), "output_tokens": sum(r["output_tokens"] for r in rows),
                "usd_used": round(budget.used / 1e6, 4), "cap": args.max_usd, "reasoning_effort": args.reasoning_effort}
    out["empty_answers"] = sum(not a for a in answers.values())  # scored as wrong
    (args.dir / f"usage_{args.name}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    logger.info("%s", json.dumps(out))
    if not answers:
        raise SystemExit(f"No answers from {ev.model}: {errors[:1]}")
    return out


# ---------------------------------------------------------------- baseline and report


def run_ngram(args: argparse.Namespace) -> None:
    from slf.baselines.statistical import InterpolatedNgramLM

    lm = InterpolatedNgramLM(smoothing="interpolated", min_count=2)
    lm.fit_records(read_jsonl(args.train))
    rows = []
    for q in read_jsonl(args.dir / "questions.jsonl"):
        a, b = ([""] * 2 + [normalize_word(w) for w in q["matched"]["transcript"].split()])[-2:]
        rows.append({"qid": q["qid"], "top5": [normalize_word(w) for w in lm.predict_topk(a, b, k=5)]})
    write_jsonl(args.dir / "answers_ngram.jsonl", rows)


def make_report(directory: Path, ref: str, after: Optional[str] = None) -> Dict[str, Any]:
    """`after` keeps speeches from that date on, for models whose training data reaches into the test period."""
    qs = {q["qid"]: q for q in read_jsonl(directory / "questions.jsonl") if not after or q["speech_date"][:10] >= after}
    arms = {p.stem[len("answers_") :]: {r["qid"]: r["top5"] for r in read_jsonl(p)} for p in sorted(directory.glob("answers_*.jsonl"))}
    hit = lambda arm, q, k: float(qs[q]["target"] in [normalize_word(w) for w in arms[arm][q][:k]])
    out: Dict[str, Any] = {"ref": ref, "n_questions": len(qs), "arms": {}}
    for arm, ans in arms.items():
        ids = [q for q in qs if q in ans]
        if not ids:
            continue
        row: Dict[str, Any] = {"n": len(ids), "top1": sum(hit(arm, q, 1) for q in ids) / len(ids), "top5": sum(hit(arm, q, 5) for q in ids) / len(ids)}
        common = [q for q in ids if q in arms.get(ref, {})]
        if arm != ref and common:
            row["common"] = {"n": len(common)}
            for k in (1, 5):
                row["common"][f"ref_top{k}"] = sum(hit(ref, q, k) for q in common) / len(common)
                row["common"][f"arm_top{k}"] = sum(hit(arm, q, k) for q in common) / len(common)
                row["common"][f"ref_minus_arm_top{k}"] = speech_cluster_bootstrap_ci(
                    [qs[q]["doc_id"] for q in common], [hit(ref, q, k) - hit(arm, q, k) for q in common])
        out["arms"][arm] = row
    (directory / (f"report_after_{after}.json" if after else "report.json")).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"{'model':<18}{'n':>6}{'top1':>8}{'top5':>8}   {ref} minus model on the same questions, top1 [95% CI]")
    for arm, r in sorted(out["arms"].items(), key=lambda kv: -kv[1]["top1"]):
        g = r.get("common", {}).get("ref_minus_arm_top1")
        print(f"{arm:<18}{r['n']:>6}{r['top1']:>8.1%}{r['top5']:>8.1%}   " + (f"{g['mean']:+.1%} [{g['ci_lo']:+.1%}, {g['ci_hi']:+.1%}] n={r['common']['n']}" if g else "reference"))
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "openai", "huggingface_hub", "kernels", "transformers"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["build", "local", "api", "ngram", "report"])
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--speeches", type=Path, help="build: prospective speeches")
    p.add_argument("--train", type=Path, help="ngram: training speeches")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--name", help="arm name in the report")
    p.add_argument("--model-id")
    p.add_argument("--adapter")
    p.add_argument("--precision", choices=["bf16", "4bit"], default="bf16")
    p.add_argument("--context", choices=["matched", "full"], default="matched")
    p.add_argument("--provider", default="openai")
    p.add_argument("--max-tokens-total", type=int, default=0, help="api: hard cap on input + output tokens")
    p.add_argument("--max-usd", type=float, default=0.0, help="api: hard cap in dollars, used instead of --max-tokens-total")
    p.add_argument("--price-in", type=float, default=0.0, help="dollars per 1M input tokens")
    p.add_argument("--price-out", type=float, default=0.0, help="dollars per 1M output tokens, reasoning included")
    p.add_argument("--reasoning-effort", help="api: for models that always reason, e.g. low")
    p.add_argument("--max-output-tokens", type=int, default=MAX_OUTPUT_TOKENS)
    p.add_argument("--after", help="report: only speeches from this date on (YYYY-MM-DD)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--ref", default="27b_sft")
    args = p.parse_args()
    if args.command == "build":
        path = args.dir / "questions.jsonl"
        if not path.exists():
            write_jsonl(path, build_questions(read_jsonl(args.speeches), args.n))
        qs = read_jsonl(path)
        logger.info("%d questions, %d speeches, %s to %s, sha256 %s", len(qs), len({q["doc_id"] for q in qs}),
                    min(q["speech_date"] for q in qs), max(q["speech_date"] for q in qs), hashlib.sha256(path.read_bytes()).hexdigest()[:16])
    elif args.command == "report":
        make_report(args.dir, args.ref, args.after)
    else:
        {"local": run_local, "api": run_api, "ngram": run_ngram}[args.command](args)


if __name__ == "__main__":
    main()
