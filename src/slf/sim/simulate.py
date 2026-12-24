"""Sample whole speeches from the speaker model, before the speech starts.

The prompt is what training showed at the start of a speech: the header, then `[TRUMP]:`. Nothing of the
target speech enters it. Each simulation runs to a length drawn from earlier speeches of the same genre.
Longer speeches continue in training's windows: the header again, the last 2048 tokens, then new text.

One speaker only. In training another speaker starts with a single line break and `[OTHER]: `, and spoken
transcripts contain no other single line break (paragraphs use two). So single line breaks and end-of-text
tokens are never sampled. If a speaker tag still appears, the text is cut before it and sampled again.

Output: <out-dir>/<doc_id>.jsonl.gz, one line per simulation. Finished speeches are skipped on a rerun.
"""

from __future__ import annotations

import argparse
import bisect
import gc
import gzip
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence

import numpy as np

from slf.eval.token_losses import (
    HEADER_TOKENS, MAX_SEQ_LEN, OVERLAP, claim_out_dir, encode_header, evenly_spaced, load_speeches, safe_name,
)
from slf.header_budget import drop_title

logger = logging.getLogger(__name__)

# No trailing space: training tokenises `[TRUMP]: Thank` as `]:` + ` Thank`, so the space belongs to the first word
SPEAKER_TAG = "[TRUMP]:"
_TAG_RE = re.compile(r"\s*\[(?:TRUMP|OTHER)\b")
MAX_CUTS = 20  # give up on a simulation after this many; its n_tokens then stays below target_len


# ---------------------------------------------------------------- what to simulate


def n_words(rec: Mapping[str, Any]) -> int:
    return len(str(rec.get("trump_text") or "").split())


def pick_speeches(rows: Sequence[Dict[str, Any]], *, doc_ids: Optional[Sequence[str]] = None, n: Optional[int] = None,
                  genres: Sequence[str] = ("RALLY", "REMARKS", "SPEECH"), min_words: int = 800) -> List[Dict[str, Any]]:
    if doc_ids is not None:
        by_id = {str(r["doc_id"]): r for r in rows}
        missing = [d for d in doc_ids if d not in by_id]
        if missing:
            raise SystemExit(f"{len(missing)} doc ids are not in the speeches file, e.g. {missing[0]}")
        return [by_id[d] for d in doc_ids]
    keep = {g.upper() for g in genres}
    return evenly_spaced([r for r in rows if str(r.get("genre", "")).upper() in keep and n_words(r) >= min_words], n)


class PastLengths:
    """Token lengths of Trump's text in the most recent earlier speeches of the same genre."""

    def __init__(self, tok: Any, speeches: Iterable[Mapping[str, Any]], min_words: int = 800, last: int = 100) -> None:
        self.tok, self.last = tok, last
        self.rows = sorted({str(r["doc_id"]): (str(r["speech_date"])[:10], str(r["doc_id"]), str(r.get("genre", "")).upper(), str(r["trump_text"]))
                            for r in speeches if n_words(r) >= max(1, min_words)}.values())
        self.size: Dict[str, int] = {}

    def before(self, rec: Mapping[str, Any]) -> List[int]:
        end = bisect.bisect_left(self.rows, (str(rec["speech_date"])[:10],))  # strictly earlier days
        same = [r for r in self.rows[:end] if r[2] == str(rec.get("genre", "")).upper()][-self.last :]
        for _, doc, _, text in same:
            if doc not in self.size:
                self.size[doc] = len(self.tok.encode(text, add_special_tokens=False))
        return [self.size[doc] for _, doc, _, _ in same]

    def draw(self, rec: Mapping[str, Any], m: int, seed: int) -> List[int]:
        past = self.before(rec)
        if not past:
            raise SystemExit(f"no earlier {rec.get('genre')} speech before {rec['speech_date']}: pass more --history files")
        return doc_rng(seed, rec["doc_id"]).choice(past, size=m).tolist()


def doc_rng(seed: int, doc_id: str) -> np.random.Generator:
    return np.random.default_rng([seed, *str(doc_id).encode("utf-8")])


# ---------------------------------------------------------------- keeping it a monologue


def banned_tokens(tok: Any, vocab_size: int) -> List[int]:
    """Tokens that are special (end of text among them), unused, or break the line other than by a plain paragraph break."""
    special = {*tok.all_special_ids, *tok.get_added_vocab().values(), *range(len(tok), vocab_size)}
    pieces = ((i, tok.decode([i])) for i in range(min(len(tok), vocab_size)) if i not in special)
    return sorted(special | {i for i, t in pieces if re.search(r"[\n\r]", t) and t != "\n\n"})


def cut_at_tag(tok: Any, ids: List[int], special: set) -> List[int]:
    """The tokens before the first speaker tag or special token; all of them if there is none."""
    ids = ids[: next((i for i, t in enumerate(ids) if t in special), len(ids))]
    m = _TAG_RE.search(tok.decode(ids))
    if m is None:
        return ids
    return ids[: bisect.bisect_right(range(1, len(ids) + 1), m.start(), key=lambda k: len(tok.decode(ids[:k])))]


@dataclass
class Simulation:
    index: int
    target: int
    body: List[int]  # speaker tag, then the speech so far
    tag_len: int
    start: int = 0  # where the current window begins in `body`
    cuts: int = 0

    @property
    def missing(self) -> int:
        return 0 if self.cuts >= MAX_CUTS else self.target - (len(self.body) - self.tag_len)


@dataclass
class Speech:
    doc_id: str
    header: List[int]
    sims: List[Simulation] = field(default_factory=list)


def next_window(speech: Speech, sim: Simulation, max_seq_len: int, overlap: int) -> tuple[List[int], int]:
    """Prompt and number of new tokens. A full window is followed by header + last `overlap` tokens."""
    budget = max_seq_len - len(speech.header)
    if len(sim.body) - sim.start >= budget:
        sim.start = len(sim.body) - min(overlap, budget // 2)
    return speech.header + sim.body[sim.start :], min(sim.missing, budget - (len(sim.body) - sim.start))


# ---------------------------------------------------------------- backends


class Backend(Protocol):
    def generate(self, prompts: Sequence[List[int]], max_new: Sequence[int]) -> List[List[int]]:
        """New token ids for each prompt, sampled at temperature 1 without any truncation of the distribution."""


class TorchBackend:
    """Plain `generate`. Only prompts of equal length share a batch, so there is never any padding."""

    def __init__(self, model: Any, banned: Sequence[int], pad_id: int, batch_size: int = 32, seed: int = 0) -> None:
        import torch

        self.model, self.banned, self.pad_id, self.batch_size = model.eval(), list(banned), pad_id, batch_size
        torch.manual_seed(seed)

    def generate(self, prompts: Sequence[List[int]], max_new: Sequence[int]) -> List[List[int]]:
        import torch

        order = sorted(range(len(prompts)), key=lambda i: (len(prompts[i]), max_new[i]))
        out: List[List[int]] = [[] for _ in prompts]
        while order:
            batch = [i for i in order[: self.batch_size] if len(prompts[i]) == len(prompts[order[0]])]
            order = order[len(batch) :]
            ids = torch.tensor([prompts[i] for i in batch], device=next(self.model.parameters()).device)
            with torch.inference_mode():
                gen = self.model.generate(
                    input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                    max_new_tokens=max(max_new[i] for i in batch), suppress_tokens=self.banned, pad_token_id=self.pad_id, use_cache=True)
            for i, row in zip(batch, gen[:, ids.shape[1] :].tolist()):
                out[i] = row[: max_new[i]]
        return out


class VLLMBackend:
    def __init__(self, model_dir: str, banned: Sequence[int], max_seq_len: int, max_num_seqs: int, gpu_memory: float, seed: int = 0) -> None:
        from vllm import LLM, SamplingParams

        self.params = lambda n: SamplingParams(temperature=1.0, top_p=1.0, top_k=0, max_tokens=n, ignore_eos=True, detokenize=False,
                                               logit_bias={i: -100.0 for i in banned})
        self.llm = LLM(model=model_dir, dtype="bfloat16", max_model_len=max_seq_len + 1, max_num_seqs=max_num_seqs,
                       gpu_memory_utilization=gpu_memory, seed=seed)

    def generate(self, prompts: Sequence[List[int]], max_new: Sequence[int]) -> List[List[int]]:
        res = self.llm.generate([{"prompt_token_ids": p} for p in prompts], [self.params(n) for n in max_new], use_tqdm=True)
        return [list(r.outputs[0].token_ids) for r in res]


def merge_adapter(model_id: str, adapter: Optional[str], out_dir: Path) -> str:
    """Write base + LoRA as one ordinary bf16 checkpoint for vLLM (once), and return its path."""
    if not adapter:
        return model_id
    note, source = out_dir / "merged_from.json", {"model_id": model_id, "adapter": str(adapter)}
    if out_dir.exists() and (not note.exists() or json.loads(note.read_text(encoding="utf-8")) != source):
        raise SystemExit(f"{out_dir} holds another model: pass a different --merged-dir")
    if not out_dir.exists():
        import torch
        from peft import PeftModel

        from slf.rl.keyword_pilot import load_base

        base, tok = load_base(model_id, "bf16")
        model = PeftModel.from_pretrained(base, adapter).merge_and_unload()
        tmp = out_dir.with_name(out_dir.name + ".tmp")
        model.save_pretrained(tmp)
        tok.save_pretrained(tmp)
        (tmp / note.name).write_text(json.dumps(source), encoding="utf-8")
        os.replace(tmp, out_dir)
        del base, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("merged %s into %s", adapter, out_dir)
    return str(out_dir)


def make_backend(args: argparse.Namespace, banned: Sequence[int], pad_id: int, seed: int) -> Backend:
    if args.backend != "torch":
        try:
            import vllm  # noqa: F401

            return VLLMBackend(merge_adapter(args.model_id, args.adapter, args.merged_dir), banned, MAX_SEQ_LEN, args.batch_size, args.gpu_memory, seed)
        except Exception as e:  # noqa: BLE001 - any vLLM problem may fall back, but never silently
            if args.backend == "vllm":
                raise
            logger.warning("vLLM is not usable (%s: %s): using transformers, which is several times slower", type(e).__name__, str(e)[:300])
    from slf.rl.keyword_pilot import load_base

    model, _ = load_base(args.model_id, args.precision)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
        model = model.merge_and_unload() if args.precision == "bf16" else model
    return TorchBackend(model, banned, pad_id, min(args.batch_size, 32), seed)


# ---------------------------------------------------------------- main loop


def write_speech(path: Path, speech: Speech, tok: Any) -> None:
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for s in speech.sims:
            ids = s.body[s.tag_len :]
            f.write(json.dumps({"doc_id": speech.doc_id, "sim": s.index, "target_len": s.target, "n_tokens": len(ids),
                                "cuts": s.cuts, "text": tok.decode(ids).strip()}, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def total_tokens(speeches: Sequence[Mapping[str, Any]], lengths: PastLengths, n_sims: int, seed: int) -> int:
    total = sum(sum(lengths.draw(r, n_sims, seed)) for r in speeches)
    logger.info("%d speeches to simulate, %.2f million tokens: %.1f hours at 1000 tokens/s", len(speeches), total / 1e6, total / 3.6e6)
    return total


def simulate(speeches: Sequence[Mapping[str, Any]], lengths: PastLengths, backend: Backend, tok: Any, out_dir: Path, *, n_sims: int = 64,
             seed: int = 0, no_title: bool = False, max_active: int = 512, max_minutes: Optional[float] = None,
             max_seq_len: int = MAX_SEQ_LEN, overlap: int = OVERLAP, max_header_tokens: int = HEADER_TOKENS) -> Dict[str, Any]:
    """Every round adds one window to each open simulation, and new speeches join as long as there is room."""
    path = lambda d: out_dir / f"{safe_name(d)}.jsonl.gz"
    queue = [r for r in speeches if not path(r["doc_id"]).exists()]
    np.random.default_rng(seed).shuffle(queue)  # a run that is stopped early still covers the whole period
    tag, special = tok.encode(SPEAKER_TAG, add_special_tokens=False), {*tok.all_special_ids, *tok.get_added_vocab().values()}
    active: List[Speech] = []
    t0, made, n_done, n_cuts = time.time(), 0, 0, 0
    total = total_tokens(queue, lengths, n_sims, seed)
    while queue or active:
        late = max_minutes is not None and time.time() - t0 > 60 * max_minutes
        while queue and not late and (not active or sum(len(s.sims) for s in active) + n_sims <= max_active):
            r = queue.pop(0)
            header = str(r.get("context_header") or "")
            s = Speech(str(r["doc_id"]), encode_header(tok, drop_title(header) if no_title else header, max_seq_len, max_header_tokens))
            s.sims = [Simulation(i, n, list(tag), len(tag)) for i, n in enumerate(lengths.draw(r, n_sims, seed))]
            active.append(s)
        if not active:
            logger.info("time limit reached: %d speeches left for the next run", len(queue))
            break
        open_sims = [(s, x) for s in active for x in s.sims if x.missing > 0]
        windows = [next_window(s, x, max_seq_len, overlap) for s, x in open_sims]
        for (_, x), new in zip(open_sims, backend.generate([w[0] for w in windows], [w[1] for w in windows])):
            made += len(new)
            kept = cut_at_tag(tok, x.body[x.tag_len :] + new, special)
            if len(kept) + x.tag_len < len(x.body) + len(new) or not new:
                x.cuts += 1
                n_cuts += 1
            x.body = x.body[: x.tag_len] + kept
            if x.start >= len(x.body):  # the cut went back past the window start
                x.start = max(0, len(x.body) - overlap)
        for s in [s for s in active if all(x.missing <= 0 for x in s.sims)]:
            write_speech(path(s.doc_id), s, tok)
            active.remove(s)
            n_done += 1
        rate = made / max(1e-9, time.time() - t0)
        logger.info("%d speeches done, %d open, %d waiting | %d of %d tokens, %.0f tokens/s | %.1f min, about %.0f min left | %d cuts", n_done,
                    len(active), len(queue), made, total, rate, (time.time() - t0) / 60, max(0, total - made) / max(rate, 1) / 60, n_cuts)
    return {"speeches": n_done, "waiting": len(queue), "tokens": made, "seconds": time.time() - t0, "cuts": n_cuts}


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "huggingface_hub", "kernels", "transformers"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--speeches", type=Path, required=True)
    p.add_argument("--history", type=Path, nargs="*", default=[], help="more speeches for the lengths; only earlier dates are used")
    p.add_argument("--model-id", required=True)
    p.add_argument("--adapter")
    p.add_argument("--precision", choices=["bf16", "4bit"], default="bf16", help="transformers backend only; vLLM always runs bf16")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--doc-ids", type=Path, help="text file with one doc id per line")
    p.add_argument("--n-speeches", type=int, default=30, help="evenly spaced by date")
    p.add_argument("--genres", nargs="+", default=["RALLY", "REMARKS", "SPEECH"])
    p.add_argument("--min-words", type=int, default=800,
                   help="for the chosen speeches and for the earlier speeches that give the lengths, so both are the same kind")
    p.add_argument("--length-history", type=int, default=100, help="how many earlier speeches of the genre give the lengths")
    p.add_argument("--n-sims", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--drop-title", action="store_true", help="remove the TITLE line, which can be written after the event")
    p.add_argument("--backend", choices=["auto", "vllm", "torch"], default="auto")
    p.add_argument("--merged-dir", type=Path, default=Path("/content/merged_model"), help="local disk, not Drive")
    p.add_argument("--merge-only", action="store_true", help="write --merged-dir and stop (vLLM can then run in its own environment)")
    p.add_argument("--batch-size", type=int, default=128, help="sequences on the GPU at once (transformers: at most 32)")
    p.add_argument("--gpu-memory", type=float, default=0.9)
    p.add_argument("--dry-run", action="store_true", help="only count the tokens; needs no GPU")
    p.add_argument("--max-minutes", type=float, help="start no new speech after this long; open speeches are finished")
    args = p.parse_args(argv)
    if args.merge_only:
        merge_adapter(args.model_id, args.adapter, args.merged_dir)
        return
    from transformers import AutoConfig, AutoTokenizer

    rows = load_speeches(args.speeches)
    doc_ids = args.doc_ids.read_text(encoding="utf-8").split() if args.doc_ids else None
    chosen = pick_speeches(rows, doc_ids=doc_ids, n=args.n_speeches, genres=args.genres, min_words=args.min_words)
    tok = AutoTokenizer.from_pretrained(args.model_id)
    lengths = PastLengths(tok, [*rows, *(r for f in args.history for r in load_speeches(f))], args.min_words, args.length_history)
    if args.dry_run:
        total_tokens(chosen, lengths, args.n_sims, args.seed)
        return
    claim_out_dir(args.out_dir, {k: getattr(args, k) for k in (
        "speeches", "history", "model_id", "adapter", "min_words", "length_history", "n_sims", "seed", "drop_title")})
    n_done = sum((args.out_dir / f"{safe_name(r['doc_id'])}.jsonl.gz").exists() for r in chosen)
    if n_done == len(chosen):
        logger.info("all %d speeches are already simulated", n_done)
        return
    vocab = AutoConfig.from_pretrained(args.model_id).get_text_config().vocab_size
    backend = make_backend(args, banned_tokens(tok, vocab), tok.pad_token_id or tok.eos_token_id, args.seed + n_done)
    simulate(chosen, lengths, backend, tok, args.out_dir, n_sims=args.n_sims, seed=args.seed, no_title=args.drop_title,
             max_active=max(args.n_sims, 2 * args.batch_size), max_minutes=args.max_minutes)


if __name__ == "__main__":
    main()
