"""Step 3: Fast batched frozen-forecaster reward service & singleton-gain diagnostic.

Matches `rl_pilot_plan.md` §3.5, §4.1, and §5 Step 3:
  - Uses the SFT header format (`[EVENT_META]` + `[RECENT_POSTS]` in strict ascending timestamp
    order, `<NO_RECENT_POSTS>` when empty) followed by a verbatim slice of the SFT transcript.
    Only TRUMP tokens in the target are scored.
  - Runs batched teacher-forced forward passes through the FROZEN forecaster (`4B` or `9B` SFT),
    projecting `lm_head` ONLY on the `~384` target tokens (~8x lower logit compute/VRAM!).
  - Returns exact target **bits per byte (`NLL(S)`)**, plus reward `R(s, S) = NLL(∅) - NLL(S) - λ * tokens(S) / 1000`.
  - Caches every `(model_tag, state_id, item_ids + prompt-text hash)` score in an on-disk SQLite cache
    so repeated subsets across diagnostics, baselines, and GRPO epochs are instant (0 ms).
  - Includes the mandatory **Singleton Diagnostic** (run BEFORE any RL!) checking the kill
    criterion (`best_singleton_gain - most_recent_gain < 0.002 bpb`).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import math
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from slf.data.build_corpus import format_post_line
from slf.rl.candidates import load_pools_map
from slf.training.sft_lora import IGNORE_INDEX, tokenize_spans_with_exact_mask

logger = logging.getLogger(__name__)


def format_sft_aligned_rl_prompt(
    state: Mapping[str, Any],
    selected_items: Sequence[Mapping[str, Any]],
) -> Tuple[str, List[Tuple[str, bool]]]:
    """Build `(header_text, body_spans)` in the layout SFT trains on.

    Items ALWAYS go in ascending timestamp order (never selection order!). `body_spans` is
    `[(prefix, False), (target span, is_scored), ...]`, a verbatim slice of the SFT transcript.
    As in an SFT continuation window, a prefix that starts mid-turn has no speaker tag.

    Known remaining gap: `<PRIOR_SPEECH_EXCERPT>`, `<DCPD_OFFICIAL>` and `<NEWS_HEADLINE>` items
    never appeared in SFT headers. Only SFT on such headers (`em_context_sft`) can close that.
    """
    if "target_spans_json" not in state:
        raise KeyError(
            f"State {state.get('state_id')!r} was built before the SFT-aligned prompt. "
            "Rebuild the RL states (`slf.rl.states` for v1, `slf.rl.candidates_v2` for v2)."
        )
    ordered = sorted(
        selected_items,
        key=lambda it: (str(it.get("timestamp") or ""), str(it.get("item_id") or "")),
    )
    spans: List[Tuple[str, bool]] = [(str(state.get("prompt_prefix") or ""), False)]
    spans.extend((str(t), bool(scored)) for t, scored in json.loads(state["target_spans_json"]))
    if state.get("header_override") is not None:
        if ordered:
            raise ValueError("`header_override` replaces the whole header; do not also select items")
        return str(state["header_override"]).strip() + "\n\n", spans

    lines = [str(state["event_meta"]), "[RECENT_POSTS]"]
    if not ordered:
        lines.append("<NO_RECENT_POSTS>")
    for it in ordered:
        src, ts, txt = str(it.get("source") or "SOCIAL"), str(it.get("timestamp") or ""), str(it.get("text") or "")
        if src in ("truth_social", "twitter"):
            lines.append(format_post_line(src, ts, txt))
        else:
            lines.append(f"<{src.upper()}> [{ts}] {txt.strip()}")
    lines.append("[/RECENT_POSTS]")
    return "\n".join(lines) + "\n\n", spans


def encode_rl_query(
    tokenizer: Any,
    header_text: str,
    body_spans: Sequence[Tuple[str, bool]],
    max_seq_len: int,
) -> Tuple[List[int], List[int], int]:
    """Tokenize like `prepare_speech_chunks` -> `(input_ids, scored_positions, scored_utf8_bytes)`.

    Header and body are encoded separately and the body in one pass, so no artificial space token
    sits before the target. Over-long queries lose the OLDEST prefix tokens, never header or target.
    """
    header_ids = [int(t) for t in tokenizer.encode(header_text, add_special_tokens=False)]
    body_ids, labels, scored_bytes = tokenize_spans_with_exact_mask(tokenizer, body_spans)
    scored = [i for i, lbl in enumerate(labels) if lbl != IGNORE_INDEX]
    if not scored:
        raise ValueError("RL query has no scored target tokens")
    drop = max(0, len(header_ids) + len(body_ids) - max_seq_len)
    if drop > scored[0]:
        raise ValueError(f"header + target exceed max_seq_len={max_seq_len}; raise it or select fewer items")
    offset = len(header_ids) - drop
    return header_ids + body_ids[drop:], [offset + i for i in scored], scored_bytes


def canonical_subset_key(item_ids: Sequence[str]) -> str:
    return "|".join(sorted(str(x) for x in item_ids))


def prompt_cache_key(
    item_ids: Sequence[str], header_text: str, body_spans: Sequence[Tuple[str, bool]]
) -> str:
    """Subset key plus a hash of the exact text, so rebuilt states or pools never hit stale scores."""
    digest = hashlib.sha256(json.dumps([header_text, list(body_spans)]).encode("utf-8")).hexdigest()[:16]
    return f"{canonical_subset_key(item_ids)}#{digest}"


class RewardCache:
    """Fast persistent SQLite cache keyed by `(model_tag, state_id, sorted_item_ids)`."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self.conn = sqlite3.connect(str(db_path))
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS bpb_cache ("
            "model_tag TEXT NOT NULL, "
            "state_id TEXT NOT NULL, "
            "subset_key TEXT NOT NULL, "
            "bpb REAL NOT NULL, "
            "PRIMARY KEY (model_tag, state_id, subset_key))"
        )
        self.conn.commit()
        self._mem: Dict[Tuple[str, str, str], float] = {}

    def get(self, model_tag: str, state_id: str, subset_key: str) -> Optional[float]:
        k = (model_tag, state_id, subset_key)
        if k in self._mem:
            return self._mem[k]
        row = self.conn.execute(
            "SELECT bpb FROM bpb_cache WHERE model_tag=? AND state_id=? AND subset_key=?",
            k,
        ).fetchone()
        if row is not None:
            val = float(row[0])
            self._mem[k] = val
            return val
        return None

    def put_many(self, rows: Sequence[Tuple[str, str, str, float]]) -> None:
        if not rows:
            return
        for k1, k2, k3, val in rows:
            self._mem[(k1, k2, k3)] = float(val)
        self.conn.executemany(
            "INSERT OR REPLACE INTO bpb_cache(model_tag, state_id, subset_key, bpb) VALUES (?, ?, ?, ?)",
            rows,
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()


class FrozenForecasterRewardService:
    """Batched frozen Qwen3.5 SFT scorer measuring exact target bits-per-byte (BPB)."""

    def __init__(
        self,
        *,
        model_id: str,
        adapter_path: Optional[str],
        model_tag: str,
        cache_path: Path,
        precision: str = "bf16",
        batch_size: int = 4,
        max_seq_len: int = 4096,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        for _noisy in ("kernels", "kernels.utils", "kernels.layer", "httpx", "huggingface_hub.utils._http"):
            logging.getLogger(_noisy).setLevel(logging.WARNING)

        self._torch = torch
        self.model_id = model_id
        self.adapter_path = adapter_path
        self.model_tag = model_tag
        self.batch_size = max(1, int(batch_size))
        self.max_seq_len = int(max_seq_len)
        self.cache = RewardCache(cache_path)

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.tokenizer.padding_side = "right"

        load_kwargs: Dict[str, Any] = {
            "trust_remote_code": False,
            "low_cpu_mem_usage": True,
            "device_map": {"": 0} if torch.cuda.is_available() else "auto",
        }
        if precision == "4bit":
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            load_kwargs["dtype"] = torch.bfloat16
        else:
            load_kwargs["dtype"] = torch.bfloat16

        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
        except TypeError:
            load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
            model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)

        if adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path)
            # Merge LoRA weights in BF16 for ~15-25% faster frozen inference!
            if precision == "bf16" and hasattr(model, "merge_and_unload"):
                try:
                    model = model.merge_and_unload()
                    logger.info("Merged LoRA adapter into BF16 base weights for fast frozen scoring.")
                except Exception as exc:
                    logger.debug("merge_and_unload skipped (%s); running PeftModel directly.", exc)

        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.model = model
        self.device = next(model.parameters()).device
        self.backbone, self.lm_head = self._resolve_backbone_and_head()
        self.total_forward_calls = 0
        self.total_cache_hits = 0

    def _resolve_backbone_and_head(self) -> Tuple[Optional[Any], Optional[Any]]:
        try:
            lm_head = self.model.get_output_embeddings()
            unwrapped = self.model
            if hasattr(unwrapped, "base_model") and hasattr(unwrapped.base_model, "model"):
                unwrapped = unwrapped.base_model.model
            backbone = getattr(unwrapped, "model", None)
            if backbone is not None and hasattr(backbone, "language_model"):
                backbone = backbone.language_model
            return backbone, lm_head
        except Exception:
            return None, None

    def score_batch(
        self,
        queries: Sequence[Tuple[Mapping[str, Any], Sequence[Mapping[str, Any]]]],
    ) -> List[float]:
        """Score a batch of `(state, selected_items)` pairs -> exact target BPB list."""
        torch = self._torch
        F = torch.nn.functional

        results: List[Optional[float]] = [None] * len(queries)
        uncached: List[Tuple[int, str, str, List[int], List[int], int]] = []

        for idx, (state, items) in enumerate(queries):
            sid = str(state["state_id"])
            header_text, body_spans = format_sft_aligned_rl_prompt(state, items)
            skey = prompt_cache_key([str(it["item_id"]) for it in items], header_text, body_spans)
            hit = self.cache.get(self.model_tag, sid, skey)
            if hit is not None:
                results[idx] = hit
                self.total_cache_hits += 1
                continue

            full_ids, scored_pos, targ_bytes = encode_rl_query(
                self.tokenizer, header_text, body_spans, self.max_seq_len
            )
            uncached.append((idx, sid, skey, full_ids, scored_pos, targ_bytes))

        # Sort uncached by sequence length to minimize padding inside micro-batches!
        uncached.sort(key=lambda x: len(x[3]))
        pad_id = int(self.tokenizer.pad_token_id or 0)
        new_cache_rows: List[Tuple[str, str, str, float]] = []

        with torch.inference_mode():
            for start in range(0, len(uncached), self.batch_size):
                chunk = uncached[start : start + self.batch_size]
                bs = len(chunk)
                max_len = max(len(x[3]) for x in chunk)
                inp = torch.full((bs, max_len), pad_id, dtype=torch.long, device=self.device)
                attn = torch.zeros((bs, max_len), dtype=torch.long, device=self.device)
                for b_i, (_, _, _, fids, _, _) in enumerate(chunk):
                    L = len(fids)
                    inp[b_i, :L] = torch.tensor(fids, dtype=torch.long, device=self.device)
                    attn[b_i, :L] = 1

                if self.backbone is not None and self.lm_head is not None:
                    out = self.backbone(input_ids=inp, attention_mask=attn, use_cache=False)
                    hidden = out[0] if isinstance(out, tuple) else out.last_hidden_state
                    del out
                    for b_i, (orig_idx, sid, skey, _fids, scored_pos, targ_bytes) in enumerate(chunk):
                        # Causal shift: position j-1 predicts token j
                        pos_t = torch.tensor(scored_pos, dtype=torch.long, device=self.device)
                        h_slice = hidden[b_i, pos_t - 1, :]
                        y_slice = inp[b_i, pos_t]
                        logits = self.lm_head(h_slice).float()
                        nll_sum = float(F.cross_entropy(logits, y_slice, reduction="sum").item())
                        bpb_val = nll_sum / (targ_bytes * math.log(2.0))
                        results[orig_idx] = bpb_val
                        new_cache_rows.append((self.model_tag, sid, skey, bpb_val))
                        del logits
                    del hidden
                else:
                    logits_all = self.model(input_ids=inp, attention_mask=attn, use_cache=False).logits
                    for b_i, (orig_idx, sid, skey, _fids, scored_pos, targ_bytes) in enumerate(chunk):
                        pos_t = torch.tensor(scored_pos, dtype=torch.long, device=self.device)
                        l_slice = logits_all[b_i, pos_t - 1, :].float()
                        y_slice = inp[b_i, pos_t]
                        nll_sum = float(F.cross_entropy(l_slice, y_slice, reduction="sum").item())
                        bpb_val = nll_sum / (targ_bytes * math.log(2.0))
                        results[orig_idx] = bpb_val
                        new_cache_rows.append((self.model_tag, sid, skey, bpb_val))
                    del logits_all

                del inp, attn
                self.total_forward_calls += bs

        if new_cache_rows:
            self.cache.put_many(new_cache_rows)

        return [float(r) if r is not None else 0.0 for r in results]

    def close(self) -> None:
        self.cache.close()
        del self.model
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


def speech_cluster_bootstrap_ci(
    speech_ids: Sequence[str],
    values: Sequence[float],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """95% CI via speech-level cluster bootstrap (resampling speeches, not correlated states)."""
    by_sp: Dict[str, List[float]] = {}
    for sid, val in zip(speech_ids, values):
        by_sp.setdefault(str(sid), []).append(float(val))
    sp_keys = sorted(by_sp.keys())
    if not sp_keys:
        return {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n_speeches": 0, "n_states": 0}
    sp_means = [np.asarray(by_sp[k], dtype=np.float64) for k in sp_keys]
    obs_mean = float(np.mean(np.asarray(values, dtype=np.float64)))
    rng = np.random.default_rng(seed)
    n_sp = len(sp_keys)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_sp, size=n_sp)
        sample_vals = np.concatenate([sp_means[i] for i in idx])
        boot_means[b] = float(np.mean(sample_vals))
    return {
        "mean": round(obs_mean, 6),
        "ci_lo": round(float(np.percentile(boot_means, 2.5)), 6),
        "ci_hi": round(float(np.percentile(boot_means, 97.5)), 6),
        "n_speeches": n_sp,
        "n_states": len(values),
    }


def run_singleton_diagnostic(
    *,
    rl_dir: Path,
    model_id: str,
    adapter_path: Optional[str],
    model_tag: str,
    precision: str = "bf16",
    batch_size: int = 4,
    max_states_per_split: int = 160,
    splits: Sequence[str] = ("rl_val_chrono", "rl_val_historical"),
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Step 3 Kill-Criterion Diagnostic: score `NLL(∅) - NLL({i})` for every candidate item."""
    t0 = time.perf_counter()
    pools_map = load_pools_map(rl_dir / "pools/all_pools.jsonl")
    out_root = out_dir or (rl_dir / "diagnostics" / model_tag)
    out_root.mkdir(parents=True, exist_ok=True)

    service = FrozenForecasterRewardService(
        model_id=model_id,
        adapter_path=adapter_path,
        model_tag=model_tag,
        cache_path=rl_dir / f"reward_cache_{model_tag}.sqlite",
        precision=precision,
        batch_size=batch_size,
    )

    state_rows: List[Dict[str, Any]] = []
    for sp in splits:
        pq = rl_dir / "states" / f"{sp}.parquet"
        if not pq.exists():
            continue
        df = pd.read_parquet(pq)
        # Keep evenly spaced states across speeches up to max_states_per_split
        if len(df) > max_states_per_split:
            step = max(1, len(df) // max_states_per_split)
            df = df.iloc[::step].head(max_states_per_split)
        state_rows.extend(df.to_dict(orient="records"))

    logger.info("Running Singleton Diagnostic (%s) on %d states across %s ...", model_tag, len(state_rows), splits)

    singleton_records: List[Dict[str, Any]] = []
    best_minus_recent: List[float] = []
    best_gains: List[float] = []
    recent_gains: List[float] = []
    speech_ids: List[str] = []
    year_buckets: List[str] = []

    for s_idx, st in enumerate(state_rows):
        doc_id = str(st["doc_id"])
        pool = pools_map[doc_id]["candidates"]
        if not pool:
            continue
        # Score empty context + every singleton item in ONE batched call!
        queries: List[Tuple[Mapping[str, Any], Sequence[Mapping[str, Any]]]] = [(st, [])]
        for it in pool:
            queries.append((st, [it]))
        bpbs = service.score_batch(queries)
        bpb_empty = bpbs[0]
        gains = [bpb_empty - b for b in bpbs[1:]]

        # Most recent social item (fallback: most recent item overall)
        social_indices = [i for i, it in enumerate(pool) if it["source"] in ("truth_social", "twitter")]
        recent_idx = social_indices[-1] if social_indices else (len(pool) - 1)
        best_idx = int(np.argmax(gains))

        g_best = float(gains[best_idx])
        g_recent = float(gains[recent_idx])
        best_gains.append(g_best)
        recent_gains.append(g_recent)
        best_minus_recent.append(g_best - g_recent)
        speech_ids.append(doc_id)
        year_buckets.append(str(st["year_bucket"]))

        singleton_records.append(
            {
                "state_id": str(st["state_id"]),
                "doc_id": doc_id,
                "split": str(st["split"]),
                "year_bucket": str(st["year_bucket"]),
                "bpb_empty": round(bpb_empty, 6),
                "recent_item_id": pool[recent_idx]["item_id"],
                "recent_gain": round(g_recent, 6),
                "best_item_id": pool[best_idx]["item_id"],
                "best_source": pool[best_idx]["source"],
                "best_age_days": pool[best_idx]["age_days"],
                "best_gain": round(g_best, 6),
                "best_minus_recent": round(g_best - g_recent, 6),
                "item_gains": {pool[i]["item_id"]: round(float(gains[i]), 6) for i in range(len(pool))},
            }
        )
        if (s_idx + 1) % 25 == 0 or (s_idx + 1) == len(state_rows):
            logger.info(
                "Singleton diag [%d/%d] | mean best_gain=%.5f | mean recent_gain=%.5f | best-recent=%.5f bpb (%.1fs)",
                s_idx + 1,
                len(state_rows),
                float(np.mean(best_gains)),
                float(np.mean(recent_gains)),
                float(np.mean(best_minus_recent)),
                time.perf_counter() - t0,
            )

    # Save per-state singleton gains (for oracle baseline + A3 warm start!)
    gains_file = out_root / "singleton_gains.jsonl"
    with gains_file.open("w", encoding="utf-8", newline="\n") as f:
        for rec in singleton_records:
            f.write(json.dumps(rec) + "\n")

    overall_ci = speech_cluster_bootstrap_ci(speech_ids, best_minus_recent)
    by_bucket: Dict[str, Any] = {}
    for bk in sorted(set(year_buckets)):
        idxs = [i for i, b in enumerate(year_buckets) if b == bk]
        by_bucket[bk] = speech_cluster_bootstrap_ci(
            [speech_ids[i] for i in idxs],
            [best_minus_recent[i] for i in idxs],
        )

    best_src_counts: Dict[str, int] = {}
    for rec in singleton_records:
        src = rec["best_source"]
        best_src_counts[src] = best_src_counts.get(src, 0) + 1

    passes_kill = overall_ci["mean"] >= 0.002
    summary = {
        "model_tag": model_tag,
        "model_id": model_id,
        "adapter_path": adapter_path,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "forward_calls": service.total_forward_calls,
        "cache_hits": service.total_cache_hits,
        "n_states": len(singleton_records),
        "mean_best_singleton_gain_bpb": round(float(np.mean(best_gains)), 6) if best_gains else 0.0,
        "mean_recent_singleton_gain_bpb": round(float(np.mean(recent_gains)), 6) if recent_gains else 0.0,
        "best_minus_recent_bpb": overall_ci,
        "by_year_bucket": by_bucket,
        "best_item_source_mix": best_src_counts,
        "kill_criterion_threshold_bpb": 0.002,
        "passes_kill_criterion": passes_kill,
    }
    (out_root / "singleton_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Singleton Diagnostic COMPLETE | passes_kill=%s | summary=%s", passes_kill, json.dumps(summary, indent=2))
    service.close()
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser(description="Run RL Step 3 Singleton-Gain Diagnostic.")
    p.add_argument("--rl-dir", type=Path, required=True)
    p.add_argument("--model-id", type=str, required=True)
    p.add_argument("--adapter-path", type=str, default=None)
    p.add_argument("--model-tag", type=str, required=True)
    p.add_argument("--precision", choices=["bf16", "4bit"], default="bf16")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--splits", nargs="+", default=["rl_val_chrono", "rl_val_historical"])
    p.add_argument("--max-states-per-split", type=int, default=160)
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args()
    run_singleton_diagnostic(
        rl_dir=args.rl_dir,
        model_id=args.model_id,
        adapter_path=args.adapter_path,
        model_tag=args.model_tag,
        precision=args.precision,
        batch_size=args.batch_size,
        splits=tuple(args.splits),
        max_states_per_split=args.max_states_per_split,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
