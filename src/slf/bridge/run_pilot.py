"""Pilot for the gated context encoder. Every stage saves to Drive and is skipped once it is done.

    python -m slf.bridge.run_pilot --root /content/drive/MyDrive/speaker-language-forecasting

  data      event store and single-post targets, with counts and a leakage check
  headroom  no training: does context as plain text help the frozen forecaster on posts?
  sources   the same 16 posts with and without each other source, so "more posts" is not mistaken for "news helps"
  overfit   the encoder must overfit 50 posts, otherwise the wiring is wrong
  train     the encoder, and a placebo with the same parameters trained on contexts from other times
  eval      all arms on val and on the later test period, with day-level confidence intervals
  adapted   does text context still help once the model knows the style of posts? The placebo encoder supplies the
            style: it was trained on posts but has seen no usable context
  credit    gate-path credits against exact Shapley values
  rl        search agents trained with each credit rule at equal forecaster compute
Stage `rl` runs only if the encoder passes its gate, unless --force-rl is given.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

import numpy as np
import pandas as pd
import torch

from slf.bridge.agent import METHODS, STOP, SearchEnv, describe, train_agent
from slf.bridge.credit import credit_agreement, gate_path_credit, removal_credit, shapley_credit
from slf.bridge.model import FrozenForecaster, TextEncoder, default_layers, load_bridge
from slf.bridge.store import SOURCES, EventStore, Target, assert_no_leak, build_store, build_targets, find_file
from slf.bridge.train import Memory, Prompter, cluster_ratio_ci, recent_posts, score_arm, train_bridge, wrong_pool

logger = logging.getLogger("slf.bridge")
STAGES = ("data", "headroom", "sources", "overfit", "train", "eval", "adapted", "credit", "rl")
SFT_ADAPTER = "outputs/checkpoints/sft_qwen35_4b/final_adapter"


def load_forecaster(model_id: str, adapter: Path) -> FrozenForecaster:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    lm = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map={"": 0})
    lm = PeftModel.from_pretrained(lm, str(adapter)).merge_and_unload()
    tok = AutoTokenizer.from_pretrained(model_id)
    out = FrozenForecaster(lm, pad_id=tok.pad_token_id or tok.eos_token_id or 0)
    out.tokenizer = tok
    return out


def even_sample(targets: Sequence[Target], n: int) -> List[Target]:
    if len(targets) <= n:
        return list(targets)
    return [targets[i] for i in np.linspace(0, len(targets) - 1, n).astype(int)]


class Pilot:
    def __init__(self, a: argparse.Namespace) -> None:
        self.a, self.root = a, Path(a.root)
        self.out = Path(a.out) if a.out else self.root / "outputs/bridge_pilot"
        self.out.mkdir(parents=True, exist_ok=True)

    # --- shared pieces ---------------------------------------------------------------------------
    def load_data(self) -> None:
        read = lambda name: pd.read_parquet(find_file(self.root, name))
        social = read("social_clean.parquet")
        try:
            news = read("daily_news_headlines.parquet")
        except FileNotFoundError:
            from slf.data.fetch_news_and_dcpd_context import fetch_daily_news_headlines

            path = self.root / "data/bridge/daily_news_headlines.parquet"
            fetch_daily_news_headlines(path)
            news = pd.read_parquet(path)
        speeches: List[Dict[str, Any]] = []
        for name in ("sft_train_v2.jsonl", "sft_val_v2.jsonl", "eval_prospective_v2.jsonl"):
            with find_file(self.root, name).open(encoding="utf-8") as f:
                speeches += [json.loads(line) for line in f if line.strip()]
        self.store: EventStore = build_store(social, news, read("dcpd_official_written.parquet"), speeches)
        targets, self.target_stats = build_targets(social)
        self.split = {s: [t for t in targets if t.split == s] for s in ("encoder", "agent", "val", "test")}

    def load_models(self) -> None:
        self.text = TextEncoder()
        self.store.emb = self.text.pooled(self.store.text).cpu().numpy()
        self.lm = load_forecaster(self.a.model_id, self.root / self.a.adapter)
        self.prompter = Prompter(self.lm.tokenizer, self.store)
        self.memory = Memory(self.store, self.text, self.prompter)
        cfg = self.lm.body.config
        self.layers, self.lm_dim = default_layers(cfg.layer_types), cfg.hidden_size
        self.val = even_sample(self.split["val"], self.a.n_eval)
        self.test = even_sample(self.split["test"], self.a.n_eval)

    def save(self, name: str, obj: Any) -> Any:
        (self.out / f"{name}.json").write_text(json.dumps(obj, indent=2, default=float))
        return obj

    def compare(self, targets: Sequence[Target], arms: Dict[str, Dict[str, Any]], pairs: Sequence[Sequence[str]], tag: str) -> Dict[str, Any]:
        path = self.out / f"{tag}_rows.csv"
        rows = pd.DataFrame({"target_id": [t.target_id for t in targets], "day": [t.cluster for t in targets]})
        if path.exists():  # arms already scored on these targets are reused, also after a disconnect
            old = pd.read_csv(path, dtype={"target_id": str})
            rows = old if old["target_id"].tolist() == rows["target_id"].tolist() else rows
        for name, kw in arms.items():
            if name not in rows:
                rows[name], rows["bytes"] = score_arm(self.lm, self.prompter, targets, **kw)
                rows.to_csv(path, index=False)
            logger.info("%s | %-14s %.5f bpb", tag, name, rows[name].sum() / rows["bytes"].sum())
        bits, nb = {name: rows[name].to_numpy() for name in arms}, rows["bytes"].to_numpy()
        days = [t.cluster for t in targets]
        gains = {f"{a} over {b}": cluster_ratio_ci(bits[b] - bits[a], nb, days) for a, b in pairs}
        for k, g in gains.items():
            logger.info("%s | %s: %+.5f [%+.5f, %+.5f]", tag, k, g["gain_bpb"], g["lo"], g["hi"])
        return {"bpb": {k: float(v.sum() / nb.sum()) for k, v in bits.items()}, "gains": gains}

    # --- stages ----------------------------------------------------------------------------------
    def data(self) -> Any:
        rng = np.random.default_rng(0)
        sizes = []
        for t in (x for s in self.split.values() for x in even_sample(s, 300)):
            for pool in (self.store.fixed_pool(t.ts), self.store.random_pool(t.ts, rng), recent_posts(self.store, t.ts)):
                assert_no_leak(self.store, pool, t.ts)
            sizes.append(np.bincount(self.store.source[self.store.fixed_pool(t.ts)], minlength=len(SOURCES)))
        return {"targets": self.target_stats, "items": {s: int((self.store.source == i).sum()) for i, s in enumerate(SOURCES)},
                "mean_fixed_pool": dict(zip(SOURCES, np.mean(sizes, 0).round(2).tolist())), "leakage": "none in sampled pools"}

    def headroom(self) -> Any:
        s, src = self.store, self.store.source
        only = lambda name: lambda t: [i for i in s.fixed_pool(t.ts) if SOURCES[src[i]] == name]
        arms = {"none": {}, "text_posts": {"text": lambda t: recent_posts(s, t.ts)}}
        arms.update({f"text_{n}": {"text": only(n), "max_header": 4096} for n in SOURCES[1:]})
        arms["text_all"] = {"text": lambda t: s.fixed_pool(t.ts), "max_header": 6144}
        arms["text_wrong"] = {"text": lambda t: wrong_pool(s, t)[0], "max_header": 6144}
        pairs = [(k, "none") for k in arms if k != "none"] + [("text_all", "text_posts"), ("text_all", "text_wrong")]
        return self.compare(self.val, arms, pairs, "headroom_val")

    def sources(self) -> Any:
        s = self.store
        keep = lambda *names: {"max_header": 6144, "text": lambda t: [i for i in s.fixed_pool(t.ts) if SOURCES[s.source[i]] in names]}
        arms = {"text_posts16": keep("post"), "text_all": keep(*SOURCES)}
        arms.update({f"posts16+{n}": keep("post", n) for n in SOURCES[1:]})
        return self.compare(self.val, arms, [(a, "text_posts16") for a in arms if a != "text_posts16"], "headroom_val")

    def overfit(self) -> Any:
        few = even_sample(self.split["encoder"], 50)
        bits, nb = score_arm(self.lm, self.prompter, few)
        r = train_bridge(self.lm, self.prompter, self.memory, few, few, self.out / "overfit", layers=self.layers,
                         lm_dim=self.lm_dim, epochs=100, step_examples=25, eval_every=50, dropout=0.0, path_prob=0.0, lr=1e-3, gate_lr=1e-2)
        base = float(bits.sum() / nb.sum())
        ok = r["best_val_bpb"] < 0.8 * base
        if not ok:
            raise RuntimeError(f"encoder did not overfit 50 posts: {base:.4f} -> {r['best_val_bpb']:.4f}; check the wiring")
        return {"no_context_bpb": base, "after_bpb": r["best_val_bpb"], "passed": ok}

    def train(self) -> Any:
        val = even_sample(self.split["val"], 200)
        return {name: train_bridge(self.lm, self.prompter, self.memory, self.split["encoder"], val, self.out / name,
                                   layers=self.layers, lm_dim=self.lm_dim, placebo=name == "placebo", epochs=self.a.epochs)
                for name in ("real", "placebo")}

    def eval(self) -> Any:
        real, _ = load_bridge(self.out / "real/best.pt", self.lm.device)
        fake, _ = load_bridge(self.out / "placebo/best.pt", self.lm.device)
        s = self.store
        right, wrong = lambda t: (s.fixed_pool(t.ts), t.ts), lambda t: wrong_pool(s, t)
        posts = {"text": lambda t: recent_posts(s, t.ts)}
        posts16 = {"text": lambda t: s.search("post", t.ts, 14.0, 16), "max_header": 6144}
        arms = {
            "none": {}, "text_posts": posts, "text_posts16": posts16, "text_all": {"text": lambda t: s.fixed_pool(t.ts), "max_header": 6144},
            "encoder": {"bridge": real, "memory": self.memory, "pool": right},
            "encoder_wrong": {"bridge": real, "memory": self.memory, "pool": wrong},
            "placebo": {"bridge": fake, "memory": self.memory, "pool": wrong},
            "posts+encoder": {**posts, "bridge": real, "memory": self.memory, "pool": right},
            "posts+placebo": {**posts, "bridge": fake, "memory": self.memory, "pool": wrong},
            "posts16+encoder": {**posts16, "bridge": real, "memory": self.memory, "pool": right},
        }
        pairs = [("encoder", "none"), ("encoder", "placebo"), ("encoder", "encoder_wrong"), ("encoder", "text_all"),
                 ("text_all", "text_posts16"), ("encoder", "text_posts16"), ("posts16+encoder", "text_posts16"),
                 ("posts+encoder", "text_posts"), ("posts+encoder", "posts+placebo")]
        out = {name: self.compare(ts, arms, pairs, f"eval_{name}") for name, ts in (("val", self.val), ("test", self.test))}
        # 16 posts as plain text cost nothing to train, so beating only "none" would prove little
        need = ("encoder over none", "encoder over placebo", "encoder over text_posts16")
        out["gate_passed"] = all(out["val"]["gains"][k]["lo"] > 0 for k in need)
        out["useful_on_top_of_posts"] = all(out[s]["gains"]["posts+encoder over posts+placebo"]["lo"] > 0 for s in ("val", "test"))
        return out

    def adapted(self) -> Any:
        fake, _ = load_bridge(self.out / "placebo/best.pt", self.lm.device)
        s = self.store
        style = {"bridge": fake, "memory": self.memory, "pool": lambda t: wrong_pool(s, t), "max_header": 6144}
        posts = lambda ts: s.search("post", ts, 14.0, 16)
        text = {
            "style": lambda t: [],
            "style+posts16": lambda t: posts(t.ts),
            "style+posts16_wrong": lambda t: posts(wrong_pool(s, t)[1]),
            "style+posts16+news": lambda t: posts(t.ts) + s.search("news", t.ts, 3.0, 10),
        }
        pairs = [("style+posts16", "style"), ("style+posts16_wrong", "style"), ("style+posts16", "style+posts16_wrong"),
                 ("style+posts16+news", "style+posts16")]
        return self.compare(self.val, {k: {**style, "text": f} for k, f in text.items()}, pairs, "adapted_val")

    def credit(self) -> Any:
        bridge, _ = load_bridge(self.out / "real/best.pt", self.lm.device)
        res: Dict[str, List[Dict[str, float]]] = {}
        cost: Dict[str, float] = {}
        for t in even_sample(self.split["val"], self.a.n_credit):
            ids, n, _ = self.prompter.build(t)
            pool = self.store.fixed_pool(t.ts)
            with torch.no_grad():
                mem, g = self.memory(bridge, [t], [(pool, t.ts)])
                gain = float(self.lm.nll([ids], [n]) - self.lm.nll([ids], [n], bridge, mem, g))
            g = g.float()
            ref = shapley_credit(self.lm, bridge, ids, n, mem, g).cpu().numpy()

            def slope() -> torch.Tensor:
                x = g.clone().requires_grad_(True)
                return (-torch.autograd.grad(self.lm.nll([ids], [n], bridge, mem, x).sum(), x)[0] * g)[0]

            ways: Dict[str, Callable[[], torch.Tensor]] = {
                f"path_{k}": lambda k=k: gate_path_credit(self.lm, bridge, [ids], [n], mem, g, k)[0] for k in (4, 6, 8, 16)}
            ways |= {"single_gradient": slope, "removal": lambda: removal_credit(self.lm, bridge, ids, n, mem, g)}
            for k, f in ways.items():
                t0 = time.time()
                c = f().cpu().numpy()
                cost[k] = cost.get(k, 0.0) + time.time() - t0
                res.setdefault(k, []).append(credit_agreement(c, ref, gain))
        out = {}
        for k, rows in res.items():
            size = np.mean([abs(r["gain"]) for r in rows])
            out[k] = {"pearson_with_shapley": float(np.nanmedian([r["pearson"] for r in rows])),
                      "top1_match": float(np.mean([r["top1_match"] for r in rows])),
                      "sum_error_share": float(np.mean([r["sum_error"] for r in rows]) / size), "seconds": round(cost[k], 1)}
            logger.info("credit | %-16s %s", k, {a: round(b, 3) for a, b in out[k].items()})
        return out

    def rl(self) -> Any:
        bridge, _ = load_bridge(self.out / "real/best.pt", self.lm.device)
        new_env = lambda: SearchEnv(self.lm, bridge, self.memory, self.prompter, step_cost=self.a.step_cost)
        env = new_env()

        def report(eps: Sequence[Any], targets: Sequence[Target]) -> Dict[str, Any]:
            gain, _ = env.evaluate([(e.target, e.items) for e in eps], credits=False)
            ret = gain - env.step_cost * np.array([sum(a != STOP for a in e.actions) for e in eps])
            ci = cluster_ratio_ci(ret, np.ones(len(ret)), [t.cluster for t in targets])
            return {"return": ci["gain_bpb"], "lo": ci["lo"], "hi": ci["hi"], "gain": float(gain.mean()), "rows": ret.tolist(), **describe(eps)}

        gen = lambda: torch.Generator().manual_seed(0)
        out: Dict[str, Any] = {"unit": "nats per target token over no context, minus search costs", "runs": {}}
        out["random_search"] = {n: report(env.rollout(None, ts, False, gen()), ts) for n, ts in (("val", self.val), ("test", self.test))}
        for n, ts in (("val", self.val), ("test", self.test)):
            gain, _ = env.evaluate([(t, self.store.fixed_pool(t.ts)) for t in ts], credits=False)
            out.setdefault("fixed_pool_gain", {})[n] = float(gain.mean())  # 40 items, no search cost charged
        for method in METHODS:
            for seed in range(self.a.seeds):
                path = self.out / f"rl_{method}_{seed}.json"
                if not path.exists():
                    policy, log = train_agent(new_env(), self.split["agent"], method, updates=10**6, seed=seed, max_passes=self.a.rl_passes)
                    res = {n: report(env.rollout(policy, ts, True, gen()), ts) for n, ts in (("val", self.val), ("test", self.test))}
                    torch.save(policy.state_dict(), self.out / f"rl_{method}_{seed}.pt")
                    path.write_text(json.dumps({**res, "log": log}, default=float))
                r = json.loads(path.read_text())
                out["runs"][f"{method}_{seed}"] = {n: {k: v for k, v in r[n].items() if k != "rows"} for n in ("val", "test")}
                logger.info("rl | %-10s seed %d | val return %+.5f | test return %+.5f", method, seed, r["val"]["return"], r["test"]["return"])
        for n in ("random_search",):
            for s in out[n].values():
                s.pop("rows")
        out["mean_return"] = {m: {n: float(np.mean([out["runs"][f"{m}_{s}"][n]["return"] for s in range(self.a.seeds)])) for n in ("val", "test")} for m in METHODS}
        return out

    def run(self) -> None:
        todo = [s for s in self.a.stages if not (self.out / f"{s}.json").exists() or s in self.a.redo]
        if not todo:
            logger.info("nothing to do; results are in %s", self.out)
            return
        for stage in self.a.redo:
            tags = {"headroom": ["headroom_val"], "eval": ["eval_val", "eval_test"]}.get(stage, [])
            for tag in tags:
                (self.out / f"{tag}_rows.csv").unlink(missing_ok=True)
        self.load_data()
        for stage in todo:
            if stage != "data" and not hasattr(self, "lm"):
                self.load_models()
            if stage == "rl" and not self.a.force_rl and not json.loads((self.out / "eval.json").read_text())["gate_passed"]:
                logger.info("STOP: the encoder does not beat no context, the placebo and 16 posts as plain text, so there is nothing for an agent to optimise")
                return
            logger.info("=== %s ===", stage)
            t0 = time.time()
            result = self.save(stage, getattr(self, stage)())
            logger.info("%s done in %.1f min", stage, (time.time() - t0) / 60)
            if stage == "data":
                logger.info("%s", json.dumps(result, indent=2, default=float))
        logger.info("PILOT DONE")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--model-id", default="Qwen/Qwen3.5-4B")
    p.add_argument("--adapter", default=SFT_ADAPTER, help="relative to --root")
    p.add_argument("--stages", nargs="+", default=list(STAGES), choices=STAGES)
    p.add_argument("--redo", nargs="*", default=[], choices=STAGES)
    p.add_argument("--n-eval", type=int, default=500)
    p.add_argument("--n-credit", type=int, default=40)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--rl-passes", type=int, default=30000, help="forecaster passes per RL run, the same for every method")
    p.add_argument("--step-cost", type=float, default=0.0005)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--force-rl", action="store_true")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "huggingface_hub", "kernels", "transformers"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():  # the Triton kernels allocate outside PyTorch, so leave them room
        torch.cuda.set_per_process_memory_fraction(0.9)
    Pilot(a).run()


if __name__ == "__main__":
    main()
