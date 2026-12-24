"""Arm C pilot: does RL on the LLM forecast keyword mentions better than cheap alternatives?

Everything is scored on the SAME held-out rows, grouped by speech:
  - `rates`:  logistic regression on causal mention rates (no LLM at all)
  - `before`: the frozen SFT model, before any update
  - `after`:  after `--method grpo` (reason, then `PROB: x`; reward = -(p - y)^2) or `--method bce`
              (supervised yes/no loss with the same LoRA, prompts and number of rows)
  - `+rates`: each LLM forecast combined with the rates by logistic regression
Checkpoints and combiners are chosen on `dev` (first half of val by date). `val_late` and `test` report.
"""

from __future__ import annotations

import argparse
import bisect
import json
import logging
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from slf.rl.arm_c_keywords import activate_lora_stack
from slf.rl.reward import speech_cluster_bootstrap_ci

logger = logging.getLogger(__name__)

RATE_NAMES = ("rate_all", "rate_genre", "rate_last30", "rate_last10")
_PROB_RE = re.compile(r"PROB\s*:\s*(0?\.\d+|0|1(?:\.0+)?)(?=[^\d.]|$)")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------- causal mention rates


def count_mentions(texts: Sequence[str], terms: Sequence[str]) -> np.ndarray:
    """Whole-word uses of any of the `terms` in each text. Terms and texts must be lower case."""
    rx = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in terms) + r")\b")
    # The substring check is only there for speed
    return np.asarray([len(rx.findall(t)) if any(w in t for w in terms) else 0 for t in texts], dtype=np.int64)


class MentionRates:
    """How often a term was really said in earlier speeches (whole corpus, not the 50/50 task sample)."""

    def __init__(self, speeches: Sequence[Mapping[str, Any]]) -> None:
        rows = sorted(
            (str(s["speech_date"])[:10], str(s.get("genre", "")).upper(), str(s.get("trump_text") or "").lower())
            for s in speeches
            if not str(s.get("genre", "")).upper().endswith("_DAILY")
        )
        self.days = [r[0] for r in rows]
        self.genres = np.asarray([r[1] for r in rows])
        self.texts = [r[2] for r in rows]
        self._counts: Dict[Tuple[str, ...], np.ndarray] = {}

    def _said(self, terms: Tuple[str, ...], min_count: int = 1) -> np.ndarray:
        if terms not in self._counts:
            self._counts[terms] = count_mentions(self.texts, terms)
        return (self._counts[terms] >= min_count).astype(np.float64)

    def __call__(self, row: Mapping[str, Any]) -> Dict[str, float]:
        terms = tuple(sorted({str(t).lower() for t in [row["keyword"], *(row.get("aliases") or [])] if str(t).strip()}))
        hi = bisect.bisect_left(self.days, str(row["speech_date"])[:10])  # strictly earlier days
        said = self._said(terms, int(row.get("min_count") or 1))[:hi]
        same = said[self.genres[:hi] == str(row.get("genre", "")).upper()]
        overall = (said.sum() + 1.0) / (len(said) + 2.0)

        def shrunk(x: np.ndarray, weight: float) -> float:
            return float((x.sum() + weight * overall) / (len(x) + weight))

        return {
            "rate_all": float(overall),
            "rate_genre": shrunk(same[-200:], 10.0),
            "rate_last30": shrunk(said[-30:], 3.0),
            "rate_last10": shrunk(said[-10:], 3.0),
        }


def _logit(p: Any) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 0.01, 0.99)
    return np.log(p / (1 - p))


def rate_features(rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    return np.asarray([
        [float(_logit(r["rates"][n])) for n in RATE_NAMES]
        + [float(bool(r.get("mentioned_in_prefix"))), float(bool(r.get("mentioned_in_recent_posts"))),
           float(r.get("progress_frac") or 0.0)]
        for r in rows
    ])


def fit_combiner(x: np.ndarray, y: np.ndarray, c: float = 0.3) -> Callable[[np.ndarray], np.ndarray]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000)).fit(x, y)
    return lambda z: model.predict_proba(z)[:, 1]


# ---------------------------------------------------------------- data and prompts


def pick_rows(rows: Sequence[Dict[str, Any]], n: int, seed: int) -> List[Dict[str, Any]]:
    """About `n` rows spread evenly over speeches, alternating labels so both classes stay balanced."""
    rng = np.random.default_rng(seed)
    by_doc: Dict[str, Dict[int, List[Dict[str, Any]]]] = defaultdict(lambda: {0: [], 1: []})
    for i in rng.permutation(len(rows)):
        by_doc[str(rows[i]["doc_id"])][int(rows[i]["label"])].append(rows[i])
    out: List[Dict[str, Any]] = []
    want = 0
    while len(out) < n:
        before = len(out)
        for doc in sorted(by_doc):
            want ^= 1
            pool = by_doc[doc][want] or by_doc[doc][want ^ 1]
            if pool and len(out) < n:
                out.append(pool.pop())
        want ^= 1  # flip parity between rounds
        if len(out) == before:
            break
    return out


def context_text(row: Mapping[str, Any], max_post_chars: int = 900, prefix_words: int = 160) -> str:
    """Event metadata + NEWEST posts + the latest words of the speech."""
    header = str(row.get("context_header") or "").strip()
    meta, sep, posts = header.partition("[RECENT_POSTS]")
    if sep:
        posts = posts.replace("[/RECENT_POSTS]", "").strip()
        if len(posts) > max_post_chars:
            posts = posts[-max_post_chars:]
            posts = posts[posts.find("\n") + 1 :] if "\n" in posts else posts
        header = f"{meta.strip()}\n[RECENT_POSTS]\n{posts}\n[/RECENT_POSTS]"
    prefix = " ".join(str(row.get("prefix_text") or "").split()[-prefix_words:])
    return f"{header}\n\n[TRUMP]: {prefix}".rstrip()


def _stats_line(row: Mapping[str, Any]) -> str:
    r = row["rates"]
    return (
        f'He said "{row["keyword"]}" in {r["rate_all"]:.0%} of all earlier speeches, '
        f'{r["rate_genre"]:.0%} of this type, {r["rate_last30"]:.0%} of the last 30 and {r["rate_last10"]:.0%} of the last 10.'
    )


def grpo_prompt(row: Mapping[str, Any]) -> str:
    return (
        f"{context_text(row)}\n\n---\nForecasting task. Estimate the probability that the speaker says a given term "
        "in the REST of this speech.\n\n"
        'Term: "golf". He said "golf" in 22% of all earlier speeches, 18% of this type, 10% of the last 30 and 0% of the last 10.\n'
        "Reason: It is rare lately and nothing here points to it. PROB: 0.10\n\n"
        'Term: "border". He said "border" in 81% of all earlier speeches, 85% of this type, 93% of the last 30 and 90% of the last 10.\n'
        "Reason: It is a staple and plenty of the speech is left. PROB: 0.90\n\n"
        f'Term: "{row["keyword"]}". {_stats_line(row)}\nReason:'
    )


def bce_prompt(row: Mapping[str, Any]) -> str:
    return (
        f"{context_text(row)}\n\n---\nForecasting task. {_stats_line(row)}\n"
        f'Will the speaker say "{row["keyword"]}" in the REST of this speech? Answer YES or NO:'
    )


def parse_prob(text: str) -> Tuple[Optional[float], int]:
    """First complete `PROB: x` -> (clipped probability, end offset); `(None, len(text))` if absent."""
    m = _PROB_RE.search(text)
    if not m:
        return None, len(text)
    return min(0.99, max(0.01, float(m.group(1)))), m.end()


def brier_rewards(probs: Sequence[Optional[float]], y: float, unparsed: float = -1.0) -> np.ndarray:
    return np.asarray([unparsed if p is None else -((p - y) ** 2) for p in probs], dtype=np.float64)


# ---------------------------------------------------------------- model


class KeywordForecaster:
    """Frozen SFT adapter plus a small trainable `kw` LoRA stacked on top of it."""

    eval_batch = 8
    TARGETS = ["q_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    def __init__(self, base: Any, tok: Any, sft_adapter: str, method: str, lora_r: int = 16, max_len: int = 1536) -> None:
        from peft import LoraConfig, PeftModel

        self.tok, self.method, self.max_len = tok, method, max_len
        for p in base.parameters():
            p.requires_grad_(False)
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        self.model = PeftModel.from_pretrained(base, sft_adapter, adapter_name="sft_ref", is_trainable=False)
        self.model.add_adapter("kw", LoraConfig(
            r=lora_r, lora_alpha=2 * lora_r, target_modules=self.TARGETS, task_type="CAUSAL_LM"))
        self.use_policy()
        self.device = next(self.model.parameters()).device
        self.trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.yes = tok.encode(" YES", add_special_tokens=False)[-1]
        self.no = tok.encode(" NO", add_special_tokens=False)[-1]

    def use_policy(self) -> None:
        activate_lora_stack(self.model, ["sft_ref", "kw"], trainable=["kw"])

    def use_reference(self) -> None:
        activate_lora_stack(self.model, ["sft_ref"])

    def encode(self, prompt: str) -> List[int]:
        return self.tok.encode(prompt, add_special_tokens=False)[-self.max_len :]

    def sample(self, prompts: Sequence[str], n: int, max_new_tokens: int, temperature: float) -> List[List[Dict[str, Any]]]:
        """`n` completions per prompt, each cut right after its answer (later tokens earn no credit)."""
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        tok = self.tok
        enc = [self.encode(p) for p in prompts]
        width = max(map(len, enc))
        inp = torch.full((len(enc), width), int(tok.pad_token_id), device=self.device)
        mask = torch.zeros_like(inp)
        for i, ids in enumerate(enc):  # left padding, so every completion starts in the same column
            inp[i, width - len(ids) :] = torch.tensor(ids, device=self.device)
            mask[i, width - len(ids) :] = 1

        class AllAnswered(StoppingCriteria):
            def __call__(self, input_ids: Any, scores: Any, **kw: Any) -> bool:
                return all(parse_prob(t[:-1])[0] is not None for t in tok.batch_decode(input_ids[:, width:]))

        self.model.eval()
        with torch.no_grad():
            gen = self.model.generate(
                input_ids=inp, attention_mask=mask, max_new_tokens=max_new_tokens, do_sample=True,
                temperature=temperature, top_p=1.0, top_k=0, num_return_sequences=n, pad_token_id=tok.pad_token_id,
                stopping_criteria=StoppingCriteriaList([AllAnswered()]),
            )[:, width:].tolist()
        out: List[List[Dict[str, Any]]] = [[] for _ in enc]
        for g, comp in enumerate(gen):
            ids = enc[g // n]
            prob, end = parse_prob(tok.decode(comp))
            keep = len(comp)
            if prob is not None:  # shortest token prefix that contains the whole answer
                keep = next(i for i in range(1, len(comp) + 1) if len(tok.decode(comp[:i])) >= end)
            out[g // n].append({"ids": ids + comp[:keep], "prompt_len": len(ids), "prob": prob, "text": tok.decode(comp[:keep])})
        return out

    def _pad(self, seqs: Sequence[Sequence[int]]) -> Tuple[Any, Any]:
        import torch

        width = max(map(len, seqs))
        ids = torch.full((len(seqs), width), int(self.tok.pad_token_id), device=self.device)
        mask = torch.zeros_like(ids)
        for i, s in enumerate(seqs):  # right padding: causal layers never see it
            ids[i, : len(s)] = torch.tensor(s, device=self.device)
            mask[i, : len(s)] = 1
        return ids, mask

    def completion_logprob(self, comps: Sequence[Mapping[str, Any]], temperature: float) -> Any:
        """Summed log-probability of each completion under the sampling temperature."""
        import torch

        ids, mask = self._pad([c["ids"] for c in comps])
        lo = min(c["prompt_len"] for c in comps)
        logits = self.model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=ids.shape[1] - lo + 1).logits
        lp = torch.log_softmax(logits[:, :-1].float() / temperature, dim=-1)
        lp = lp.gather(-1, ids[:, lo:].unsqueeze(-1)).squeeze(-1)
        pos = torch.arange(lo, ids.shape[1], device=self.device)[None]
        start = torch.tensor([c["prompt_len"] for c in comps], device=self.device)[:, None]
        return (lp * ((pos >= start) & mask[:, lo:].bool())).sum(-1)

    def yes_margin(self, rows: Sequence[Mapping[str, Any]]) -> Any:
        import torch

        out = []
        for r in rows:  # one at a time: `logits_to_keep=1` then needs no padding logic
            ids = torch.tensor([self.encode(bce_prompt(r))], device=self.device)
            last = self.model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            out.append(last[self.yes] - last[self.no])
        return torch.stack(out)

    def predict(self, rows: Sequence[Mapping[str, Any]], n_samples: int, max_new_tokens: int) -> Tuple[np.ndarray, float]:
        """Forecasts and parse rate. GRPO averages samples; unparsed samples fall back to 0.5."""
        import torch

        self.use_policy()
        self.model.eval()
        if self.method == "bce":
            with torch.no_grad():
                return np.concatenate([torch.sigmoid(self.yes_margin(rows[i : i + 8])).cpu().numpy()
                                       for i in range(0, len(rows), 8)]), 1.0
        prompts = [grpo_prompt(r) for r in rows]
        order = sorted(range(len(rows)), key=lambda i: len(prompts[i]))
        ps, ok = np.zeros(len(rows)), 0
        for s in range(0, len(rows), self.eval_batch):
            idx = order[s : s + self.eval_batch]
            for i, group in zip(idx, self.sample([prompts[i] for i in idx], n_samples, max_new_tokens, 1.0)):
                got = [c["prob"] for c in group]
                ok += sum(p is not None for p in got)
                ps[i] = float(np.mean([0.5 if p is None else p for p in got]))
        return ps, ok / max(1, len(rows) * n_samples)

    def train_step(self, rows: Sequence[Mapping[str, Any]], opt: Any, args: argparse.Namespace) -> Dict[str, float]:
        import torch

        opt.zero_grad(set_to_none=True)
        log: Dict[str, float] = {}
        t_start = time.time()
        if self.method == "bce":
            self.model.train()
            losses = []
            for r in rows:
                y = torch.tensor([float(r["label"])], device=self.device)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(self.yes_margin([r]), y)
                (loss / len(rows)).backward()
                losses.append(float(loss.detach()))
            log["loss"] = float(np.mean(losses))
        else:
            comps: List[Dict[str, Any]] = []
            rewards, stds, parsed = [], [], []
            t0 = time.time()
            groups = self.sample([grpo_prompt(r) for r in rows], args.group_size, args.max_new_tokens, 1.0)
            log["gen_s"] = time.time() - t0
            for r, group in zip(rows, groups):
                rew = brier_rewards([c["prob"] for c in group], float(r["label"]))
                for c, a in zip(group, rew - rew.mean()):
                    c["adv"] = float(a)
                rewards.append(rew.mean()); stds.append(rew.std()); parsed += [c["prob"] is not None for c in group]
                comps += group
            # One scale for the whole batch, so rows where all samples agree stay quiet
            scale = float(np.sqrt(np.mean([c["adv"] ** 2 for c in comps]))) + args.adv_floor
            comps.sort(key=lambda c: len(c["ids"]))
            chunks = [comps[i : i + args.micro_batch] for i in range(0, len(comps), args.micro_batch)]
            self.use_reference(); self.model.eval()
            with torch.no_grad():
                refs = [self.completion_logprob(ch, 1.0) for ch in chunks]
            self.use_policy(); self.model.train()
            kls = []
            for ch, ref in zip(chunks, refs):
                lp = self.completion_logprob(ch, 1.0)
                kl = (lp - ref).detach()  # E[log pi - log ref] is the KL; its gradient is E[kl * grad log pi]
                adv = torch.tensor([c["adv"] / scale for c in ch], device=self.device)
                ((-(adv - args.kl_beta * kl) * lp).sum() / len(comps)).backward()
                kls += kl.tolist()
            log.update(reward=float(np.mean(rewards)), group_std=float(np.mean(stds)), parse=float(np.mean(parsed)), kl=float(np.mean(kls)))
        log["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(self.trainable, 1.0))
        opt.step()
        log["step_s"] = time.time() - t_start
        return log


def load_base(model_id: str, precision: str) -> Tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    kw: Dict[str, Any] = {"dtype": torch.bfloat16, "device_map": {"": 0} if torch.cuda.is_available() else "cpu"}
    if precision == "4bit":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    return AutoModelForCausalLM.from_pretrained(model_id, **kw), tok


# ---------------------------------------------------------------- reporting


def compare(rows: Sequence[Mapping[str, Any]], preds: Mapping[str, np.ndarray], ref: str = "rates") -> Dict[str, Any]:
    from slf.eval.metrics import evaluate_keyword_predictions

    y = np.asarray([int(r["label"]) for r in rows])
    docs = [str(r["doc_id"]) for r in rows]
    out: Dict[str, Any] = {"n": len(rows), "n_speeches": len(set(docs)), "pos_rate": round(float(y.mean()), 3)}
    for name, p in preds.items():
        m = evaluate_keyword_predictions(list(map(float, p)), y.tolist(), include_bins=False)
        out[name] = {k: round(float(m[k]), 4) for k in ("brier_score", "ece", "pr_auc")}
        if name != ref:
            out[name][f"brier_gain_vs_{ref}"] = speech_cluster_bootstrap_ci(docs, list((preds[ref] - y) ** 2 - (p - y) ** 2))
    return out


def load_saved_predictions(path: Path, sets: Mapping[str, Sequence[Mapping[str, Any]]],
                           preds: Dict[str, Dict[str, np.ndarray]], run_key: str) -> None:
    """Reuse forecasts written by an interrupted run with identical settings and rows."""
    if not path.exists():
        return
    saved: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in read_jsonl(path):
        if r.get("run") == run_key:
            saved[r["set"]].append(r)
    for k, rows in sets.items():
        if [r["task_id"] for r in rows] != [r["task_id"] for r in saved[k]]:
            continue
        for tag in saved[k][0] if saved[k] else ():
            if tag not in ("run", "set", "task_id", "doc_id", "label", "rates") and "+" not in tag:
                preds[k][tag] = np.asarray([r[tag] for r in saved[k]])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--processed-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--method", choices=["rates", "grpo", "bce"], required=True)
    p.add_argument("--model-id", default="Qwen/Qwen3.5-9B-Base")
    p.add_argument("--adapter-path", default=None)
    p.add_argument("--precision", choices=["4bit", "bf16"], default="4bit")
    p.add_argument("--train-since", default="2023-01-01", help="Use training speeches from this date on")
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--rows-per-step", type=int, default=4)
    p.add_argument("--group-size", type=int, default=6)
    p.add_argument("--micro-batch", type=int, default=6)
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--kl-beta", type=float, default=0.1)
    p.add_argument("--adv-floor", type=float, default=0.1,
                   help="Added to the advantage scale, so near-identical samples are not blown up")
    p.add_argument("--eval-every", type=int, default=40)
    p.add_argument("--eval-samples", type=int, default=4)
    p.add_argument("--n-dev", type=int, default=200)
    p.add_argument("--n-val-late", type=int, default=250)
    p.add_argument("--n-test", type=int, default=400)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    d = args.processed_dir

    rates = MentionRates([r for f in ("sft_train_v2", "sft_val_v2", "eval_prospective_v2") for r in read_jsonl(d / f"{f}.jsonl")])
    train = [r for r in read_jsonl(d / "keyword_tasks_train.jsonl") if r["speech_date"] >= args.train_since]
    val, test = read_jsonl(d / "keyword_tasks_val.jsonl"), read_jsonl(d / "keyword_tasks_test.jsonl")
    val_days = sorted({(r["speech_date"], r["doc_id"]) for r in val})
    split_day = val_days[len(val_days) // 2][0]
    sets = {
        "dev": pick_rows([r for r in val if r["speech_date"] < split_day], args.n_dev, args.seed),
        "val_late": pick_rows([r for r in val if r["speech_date"] >= split_day], args.n_val_late, args.seed),
        "test": pick_rows(test, args.n_test, args.seed),
    }
    rate_train = pick_rows(train, 6000, args.seed)
    for r in [*rate_train, *(x for s in sets.values() for x in s)]:
        r["rates"] = rates(r)
    y = {k: np.asarray([int(r["label"]) for r in v]) for k, v in sets.items()}
    feats = {k: rate_features(v) for k, v in sets.items()}
    rate_model = fit_combiner(rate_features(rate_train), np.asarray([int(r["label"]) for r in rate_train]))
    preds: Dict[str, Dict[str, np.ndarray]] = {k: {"rates": rate_model(f)} for k, f in feats.items()}
    report: Dict[str, Any] = {"args": {k: str(v) for k, v in vars(args).items()}, "split_day": split_day, "log": []}

    def save() -> None:
        report["results"] = {k: compare(sets[k], preds[k]) for k in sets}
        (args.out_dir / f"{args.method}_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        with (args.out_dir / f"{args.method}_predictions.jsonl").open("w", encoding="utf-8") as f:
            for k, rs in sets.items():
                for i, r in enumerate(rs):
                    f.write(json.dumps({"run": run_key, "set": k, "task_id": r["task_id"], "doc_id": r["doc_id"], "label": r["label"],
                                        **{n: round(float(v[i]), 5) for n, v in preds[k].items()}}) + "\n")

    ckpt_path = args.out_dir / f"{args.method}_ckpt.pt"
    run_key = json.dumps({k: str(v) for k, v in vars(args).items() if k not in ("out_dir", "processed_dir")}, sort_keys=True)
    load_saved_predictions(args.out_dir / f"{args.method}_predictions.jsonl", sets, preds, run_key)

    save()
    logger.info("rates only: %s", json.dumps({k: v["rates"] for k, v in report["results"].items()}))
    if args.method == "rates":
        return

    import torch

    torch.manual_seed(args.seed)
    base, tok = load_base(args.model_id, args.precision)
    fc = KeywordForecaster(base, tok, args.adapter_path, args.method)
    opt = torch.optim.AdamW(fc.trainable, lr=args.lr, weight_decay=0.0)

    def add(tag: str, only: Sequence[str]) -> float:
        for k in only:
            if tag in preds[k]:  # scored before a disconnect
                continue
            preds[k][tag], parse = fc.predict(sets[k], args.eval_samples, args.max_new_tokens)
            logger.info("%s %s parse=%.3f brier=%.4f", tag, k, parse, float(np.mean((preds[k][tag] - y[k]) ** 2)))
            save()
        return float(np.mean((preds["dev"][tag] - y["dev"]) ** 2)) if "dev" in only else math.nan

    best = add("before", list(sets))
    best_step = 0
    rows = [r for r in rate_train]  # already spread over speeches; the first ones are used once each
    order = np.random.default_rng(args.seed + 1).permutation(len(rows))
    t0, start = time.time(), 0
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=fc.device, weights_only=True)
        if ck["run_key"] == run_key:
            start, best, best_step = ck["step"], ck["best"], ck["best_step"]
            report["log"] = json.loads(ck["log"])
            with torch.no_grad():
                for param, saved in zip(fc.trainable, ck["params"], strict=True):
                    param.copy_(saved)
            opt.load_state_dict(ck["opt"])
            logger.info("Resumed after step %d", start)
    for step in range(start + 1, args.steps + 1):
        for g in opt.param_groups:  # warm up over 10 steps, then decay linearly to 20%
            g["lr"] = args.lr * min(1.0, step / 10) * (1 - 0.8 * step / args.steps)
        batch = [rows[order[((step - 1) * args.rows_per_step + j) % len(rows)]] for j in range(args.rows_per_step)]
        log = {"step": step, **fc.train_step(batch, opt, args)}
        report["log"].append(log)
        if step % 5 == 0 or step == 1:
            logger.info("%.0fs %s", time.time() - t0, json.dumps({k: round(v, 4) for k, v in log.items()}))
        if step % args.eval_every == 0 or step == args.steps:
            score = add(f"step{step}", ["dev"])
            if score < best:
                best, best_step = score, step
                fc.model.save_pretrained(str(args.out_dir / f"{args.method}_adapter"), selected_adapters=["kw"])
        if step % 10 == 0 or step == args.steps:
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save({"run_key": run_key, "step": step, "best": best, "best_step": best_step, "opt": opt.state_dict(),
                        "log": json.dumps(report["log"]), "params": [p.detach() for p in fc.trainable]}, tmp)
            tmp.replace(ckpt_path)  # a disconnect mid-write must not corrupt the last good one
    report["best_step"] = best_step
    # Report the LAST step too: picking the best of a few noisy dev scores is optimistic
    add("last", ["val_late", "test"])
    preds["dev"]["last"] = preds["dev"].get(f"step{args.steps}", preds["dev"]["before"])
    for tag in ("before", "last"):
        comb = fit_combiner(np.c_[_logit(preds["dev"][tag]), _logit(preds["dev"]["rates"])], y["dev"], c=0.1)
        for k in ("val_late", "test"):
            preds[k][f"{tag}+rates"] = comb(np.c_[_logit(preds[k][tag]), _logit(preds[k]["rates"])])
    save()
    logger.info("DONE %s", json.dumps(report["results"]))


if __name__ == "__main__":
    main()
