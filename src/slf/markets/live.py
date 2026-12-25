"""Forecasts written down before the event, so nobody has to trust that they were.

    python -m slf.markets.live fit   --rows benchmark_rows_3h.parquet benchmark_rows_24h.parquet --out configs/live_forecast.json
    python -m slf.markets.live seal  --config configs/live_forecast.json --dir live
    python -m slf.markets.live score --dir live

`seal` writes one file with the price and the forecast for every open contract on what Trump will say. Each file holds the
hash of the file before it, and is meant to be committed at once: the commit time is the proof. `score` compares sealed
forecasts with how the contracts settled. The forecast uses the price and the word's earlier settled contracts, because
official transcripts appear about two months late.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd

from slf.markets import pull
from slf.markets.benchmark import logit, settled_rate
from slf.markets.listing import cluster_mean
from slf.markets.match import PERIOD_SERIES, PERIOD_TITLE
from slf.markets.words import make_term

COLS = ("price", "settled")


def fit(frames: Mapping[str, pd.DataFrame]) -> Dict[str, Any]:
    from sklearn.linear_model import LogisticRegression

    out: Dict[str, Any] = {"fitted_on": {}, "models": {}}
    for name, d in frames.items():
        d = d.dropna(subset=[*COLS, "outcome"])
        for arm, cols in {"price_fixed": COLS[:1], "forecast": COLS}.items():
            m = LogisticRegression(C=1.0, max_iter=1000).fit(np.column_stack([logit(d[c]) for c in cols]), d["outcome"].astype(int))
            out["models"].setdefault(name, {})[arm] = {"intercept": round(float(m.intercept_[0]), 5), **{c: round(float(v), 5) for c, v in zip(cols, m.coef_[0])}}
        out["fitted_on"][name] = {"contracts": len(d), "events": int(d["event"].nunique()), "last_month": str(d["month"].max())}
    return out


def apply(model: Mapping[str, float], x: Mapping[str, np.ndarray]) -> np.ndarray:
    z = model["intercept"] + sum(model[c] * logit(x[c]) for c in COLS if c in model)
    return 1 / (1 + np.exp(-z))


def current_price(m: Mapping[str, Any]) -> Optional[float]:
    """Midpoint of a Polymarket or Kalshi market as listed now; None if it has no two-sided quote or a very wide one."""
    if "outcomePrices" in m:
        bid, ask = m.get("bestBid"), m.get("bestAsk")
    else:
        bid, ask = (m.get(f"yes_{s}_dollars") if m.get(f"yes_{s}_dollars") is not None else (m[f"yes_{s}"] / 100 if m.get(f"yes_{s}") is not None else None) for s in ("bid", "ask"))
    if bid is None or ask is None:
        return None
    bid, ask = float(bid), float(ask)
    return round((bid + ask) / 2, 4) if 0 <= ask - bid <= 0.25 and ask > 0 else None


def snapshot() -> pd.DataFrame:
    """All contracts on Trump's words, open and settled, with the current price of the open ones."""
    pm = [e for e in pull.polymarket_events() if pull.is_trump_event(str(e.get("title", "")))]
    ks = [e for s in pull.kalshi_series() for e in pull.kalshi_events(s["ticker"])]
    price = {f"pm_{m['id']}": current_price(m) for e in pm for m in e.get("markets") or [] if not m.get("closed")}
    price.update({f"ks_{m['ticker']}": current_price(m) for e in ks for m in e.get("markets") or [] if str(m.get("status")) in ("active", "open")})
    d = pd.DataFrame(pull.polymarket_rows(pm) + pull.kalshi_rows(ks), columns=pull.COLUMNS).drop_duplicates("market_uid")
    for c in ("opened_at", "closes_at", "event_start"):
        d[c] = pd.to_datetime(d[c], utc=True, errors="coerce", format="mixed")
    d["price"] = d["market_uid"].map(price)
    d["key"] = [make_term(w).key for w in d["word"].astype(str)]
    return d


def sealed_rows(d: pd.DataFrame, config: Mapping[str, Any], now: pd.Timestamp, max_days: float = 14.0) -> List[Dict[str, Any]]:
    o = d[d["outcome"].isna() & d["price"].notna() & (d["closes_at"] > now) & (d["closes_at"] < now + pd.Timedelta(days=max_days))]
    o = o[~o["event_id"].astype(str).str.contains(PERIOD_SERIES) & ~o["event_title"].astype(str).str.contains(PERIOD_TITLE)].sort_values(["event_id", "market_uid"])
    if o.empty:
        return []
    hours = ((pd.to_datetime(o["event_start"], utc=True).fillna(o["closes_at"]) - now) / pd.Timedelta(hours=1)).to_numpy()
    settled = settled_rate(d, o["key"].tolist(), np.full(len(o), now.timestamp()))
    x, names = {"price": o["price"].to_numpy(float), "settled": settled}, list(config["models"])
    out = []
    pred = {n: {arm: apply(m, x) for arm, m in config["models"][n].items()} for n in names}
    for i, r in enumerate(o.to_dict("records")):
        n = min(names, key=lambda k: abs(float(k.rstrip("h")) - hours[i]))  # the model fitted at the nearest distance to the event
        out.append({"market_uid": r["market_uid"], "event_id": r["event_id"], "event_title": r["event_title"], "word": r["word"], "closes_at": r["closes_at"].isoformat(),
                    "price": r["price"], "settled": round(float(settled[i]), 4), "model": n, **{arm: round(float(p[i]), 4) for arm, p in pred[n].items()}})
    return out


def seal(folder: Path, rows: List[Dict[str, Any]], config_path: Path, now: pd.Timestamp) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    last = sorted(folder.glob("*.jsonl"))[-1:]
    head = {"sealed_at": now.isoformat(), "contracts": len(rows), "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "previous": {"file": last[0].name, "sha256": hashlib.sha256(last[0].read_bytes()).hexdigest()} if last else None}
    path = folder / f"{now:%Y-%m-%dT%H%MZ}.jsonl"
    if path.exists():
        raise SystemExit(f"{path} exists: sealed files are never rewritten")
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in [head, *rows]), encoding="utf-8")
    return path


def read_sealed(folder: Path) -> pd.DataFrame:
    """All sealed forecasts; stops if a file was changed after the next one was sealed."""
    rows, before = [], None
    for path in sorted(folder.glob("*.jsonl")):
        raw = path.read_bytes()
        head, *body = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
        want = head["previous"] and head["previous"]["sha256"]
        if want != (before and hashlib.sha256(before).hexdigest()):
            raise SystemExit(f"broken chain at {path.name}: the file before it was changed, added or removed")
        rows += [{**r, "sealed_at": head["sealed_at"]} for r in body]
        before = raw
    return pd.DataFrame(rows)


def score(sealed: pd.DataFrame, outcome: Mapping[str, Optional[float]]) -> Dict[str, Any]:
    """Each contract counts once, with its first sealed forecast."""
    if sealed.empty:
        return {"settled": 0, "events": 0, "waiting": 0}
    d = sealed.sort_values("sealed_at").drop_duplicates("market_uid").copy()
    d["outcome"] = d["market_uid"].map(outcome)
    waiting = int(d["outcome"].isna().sum())
    d = d.dropna(subset=["outcome"])
    out: Dict[str, Any] = {"settled": len(d), "events": int(d["event_id"].nunique()), "waiting": waiting}
    if len(d):
        loss = {a: (d[a].to_numpy(float) - d["outcome"].to_numpy(float)) ** 2 for a in ("price", "price_fixed", "forecast")}
        out["brier"] = {a: round(float(v.mean()), 4) for a, v in loss.items()}
        for ref in ("price", "price_fixed"):
            out[f"gain_vs_{ref}"] = [round(v, 4) for v in cluster_mean(loss[ref] - loss["forecast"], d["event_id"].to_numpy())]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["fit", "seal", "score"])
    p.add_argument("--rows", type=Path, nargs="+", help="fit: benchmark_rows_<hours>h.parquet files")
    p.add_argument("--config", type=Path, default=Path("configs/live_forecast.json"))
    p.add_argument("--dir", type=Path, default=Path("live"))
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.command == "fit":
        c = fit({f.stem.rsplit("_", 1)[1]: pd.read_parquet(f) for f in a.rows})
        (a.out or a.config).write_text(json.dumps(c, indent=1) + "\n")
        print(json.dumps(c, indent=1))
    elif a.command == "seal":
        now = pd.Timestamp(dt.datetime.now(dt.timezone.utc)).floor("s")
        rows = sealed_rows(snapshot(), json.loads(a.config.read_text()), now)
        print(f"{len(rows)} open contracts" + (f" -> {seal(a.dir, rows, a.config, now)}" if rows else ", nothing to seal"))
    elif not list(a.dir.glob("*.jsonl")):  # no contract has been open since the log began
        print("nothing sealed yet, nothing to score")
    else:
        d = snapshot()
        r = score(read_sealed(a.dir), d.dropna(subset=["outcome"]).set_index("market_uid")["outcome"].to_dict())
        (a.out or a.dir / "score.json").write_text(json.dumps(r, indent=1) + "\n")
        print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
