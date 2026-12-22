"""Post-hoc probability calibration and log-odds stacking for keyword forecasting.

Pure NumPy / SciPy / scikit-learn implementation so it runs identically on local CPU
and Google Colab GPUs. Calibrators are ALWAYS fitted strictly on the chronological
validation split (2025-11-01..2026-02-09) and evaluated out-of-sample on the
prospective test split (>= 2026-03-03).

Supported calibrators:
  1. TemperatureScaler: single positive temperature T minimizing validation NLL.
  2. PlattScaler: affine logistic calibration sigma(a * z + b) on validation logits.
  3. LogOddsStacker: L2-regularized logistic stacking meta-model combining
     [model_logit, mentioned_in_prefix, mentioned_in_recent_posts, progress_frac,
     logit(historical_base_rate)] + optional market_logit.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

logger = logging.getLogger(__name__)

DEFAULT_STACKER_FEATURES: Tuple[str, ...] = (
    "model_logit",
    "mentioned_in_prefix",
    "mentioned_in_recent_posts",
    "progress_frac",
    "base_rate_logit",
)


# ---------------------------------------------------------------------------
# Numerical & proper-scoring utilities
# ---------------------------------------------------------------------------


def clip_probs(probs: Union[Sequence[float], np.ndarray], eps: float = 1e-6) -> np.ndarray:
    """Convert probability array to float64 and clip away from exact 0 / 1."""
    arr = np.asarray(probs, dtype=np.float64)
    return np.clip(arr, eps, 1.0 - eps)


def prob_to_logit(probs: Union[Sequence[float], np.ndarray], eps: float = 1e-6) -> np.ndarray:
    """Stable log-odds transform log(p / (1 - p))."""
    p = clip_probs(probs, eps=eps)
    return np.log(p / (1.0 - p))


def logit_to_prob(logits: Union[Sequence[float], np.ndarray]) -> np.ndarray:
    """Numerically stable sigmoid transform."""
    z = np.asarray(logits, dtype=np.float64)
    return np.asarray(expit(z), dtype=np.float64)


def binary_log_loss(
    y_true: Union[Sequence[int], np.ndarray],
    probs: Union[Sequence[float], np.ndarray],
    eps: float = 1e-6,
) -> float:
    """Mean binary cross-entropy (in nats)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = clip_probs(probs, eps=eps)
    if y.size == 0:
        return float("nan")
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def brier_score(
    y_true: Union[Sequence[int], np.ndarray],
    probs: Union[Sequence[float], np.ndarray],
) -> float:
    """Mean squared probability error (Brier score, lower is better)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    if y.size == 0:
        return float("nan")
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(
    y_true: Union[Sequence[int], np.ndarray],
    probs: Union[Sequence[float], np.ndarray],
    n_bins: int = 10,
) -> Tuple[float, List[Dict[str, Any]]]:
    """Compute Expected Calibration Error (ECE) and per-bin reliability curve stats."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    n = y.size
    if n == 0:
        return float("nan"), []

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out: List[Dict[str, Any]] = []

    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        count = int(np.sum(mask))
        if count == 0:
            bins_out.append(
                {
                    "bin_index": i,
                    "bin_lower": lo,
                    "bin_upper": hi,
                    "count": 0,
                    "mean_pred": None,
                    "mean_true": None,
                    "abs_gap": None,
                }
            )
            continue

        mean_pred = float(np.mean(p[mask]))
        mean_true = float(np.mean(y[mask]))
        gap = abs(mean_pred - mean_true)
        ece += (count / n) * gap
        bins_out.append(
            {
                "bin_index": i,
                "bin_lower": lo,
                "bin_upper": hi,
                "count": count,
                "mean_pred": mean_pred,
                "mean_true": mean_true,
                "abs_gap": gap,
            }
        )

    return float(ece), bins_out


def evaluate_calibration_metrics(
    y_true: Union[Sequence[int], np.ndarray],
    probs: Union[Sequence[float], np.ndarray],
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute comprehensive calibration and discrimination metrics."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    n = int(y.size)
    if n == 0:
        return {"n_samples": 0}

    bs = brier_score(y, p)
    ll = binary_log_loss(y, p)
    ece, reliability_bins = expected_calibration_error(y, p, n_bins=n_bins)
    base_rate = float(np.mean(y))
    clim_brier = base_rate * (1.0 - base_rate)
    bss = float(1.0 - bs / clim_brier) if clim_brier > 1e-12 else 0.0

    roc_auc: Optional[float] = None
    pr_auc: Optional[float] = None
    if len(np.unique(y)) >= 2:
        roc_auc = float(roc_auc_score(y, p))
        pr_auc = float(average_precision_score(y, p))

    return {
        "n_samples": n,
        "base_rate": base_rate,
        "mean_pred": float(np.mean(p)),
        "brier": bs,
        "brier_skill_score": bss,
        "log_loss": ll,
        "ece": ece,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "reliability_bins": reliability_bins,
    }


# ---------------------------------------------------------------------------
# Calibrator 1: Temperature Scaling
# ---------------------------------------------------------------------------


class TemperatureScaler:
    """Single-parameter temperature scaling minimizing binary validation NLL."""

    def __init__(
        self,
        temperature: float = 1.0,
        bounds: Tuple[float, float] = (0.05, 20.0),
        eps: float = 1e-6,
    ) -> None:
        self.temperature = float(temperature)
        self.bounds = (float(bounds[0]), float(bounds[1]))
        self.eps = float(eps)
        self.fitted = False

    def _to_logits(
        self,
        inputs: Union[Sequence[float], np.ndarray],
        from_probs: bool = False,
    ) -> np.ndarray:
        arr = np.asarray(inputs, dtype=np.float64)
        return prob_to_logit(arr, eps=self.eps) if from_probs else arr

    def fit(
        self,
        logits_or_probs: Union[Sequence[float], np.ndarray],
        y_true: Union[Sequence[int], np.ndarray],
        *,
        from_probs: bool = False,
    ) -> "TemperatureScaler":
        logits = self._to_logits(logits_or_probs, from_probs=from_probs)
        y = np.asarray(y_true, dtype=np.float64)
        if logits.shape[0] != y.shape[0]:
            raise ValueError(f"Mismatched lengths: {logits.shape[0]} vs {y.shape[0]}")
        if y.size == 0:
            raise ValueError("Cannot fit TemperatureScaler on empty data.")

        def _nll(temp: float) -> float:
            p = logit_to_prob(logits / temp)
            return binary_log_loss(y, p, eps=self.eps)

        res = minimize_scalar(_nll, bounds=self.bounds, method="bounded")
        best_t = float(res.x)
        # Never pick a temperature worse than identity T=1.0
        if _nll(1.0) <= _nll(best_t):
            best_t = 1.0
        self.temperature = best_t
        self.fitted = True
        return self

    def predict_proba(
        self,
        logits_or_probs: Union[Sequence[float], np.ndarray],
        *,
        from_probs: bool = False,
    ) -> np.ndarray:
        logits = self._to_logits(logits_or_probs, from_probs=from_probs)
        return logit_to_prob(logits / self.temperature)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "temperature_scaler",
            "temperature": self.temperature,
            "bounds": list(self.bounds),
            "eps": self.eps,
            "fitted": self.fitted,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TemperatureScaler":
        bounds = data.get("bounds", [0.05, 20.0])
        obj = cls(
            temperature=float(data["temperature"]),
            bounds=(float(bounds[0]), float(bounds[1])),
            eps=float(data.get("eps", 1e-6)),
        )
        obj.fitted = bool(data.get("fitted", True))
        return obj

    def save_json(self, path: Union[str, Path]) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> "TemperatureScaler":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# Calibrator 2: Platt Scaling
# ---------------------------------------------------------------------------


class PlattScaler:
    """Two-parameter Platt scaling: p_cal = sigmoid(slope * logit + intercept)."""

    def __init__(
        self,
        C: float = 1e3,
        slope: float = 1.0,
        intercept: float = 0.0,
        eps: float = 1e-6,
    ) -> None:
        self.C = float(C)
        self.slope = float(slope)
        self.intercept = float(intercept)
        self.eps = float(eps)
        self.fitted = False

    def _to_logits(
        self,
        inputs: Union[Sequence[float], np.ndarray],
        from_probs: bool = False,
    ) -> np.ndarray:
        arr = np.asarray(inputs, dtype=np.float64)
        return prob_to_logit(arr, eps=self.eps) if from_probs else arr

    def fit(
        self,
        logits_or_probs: Union[Sequence[float], np.ndarray],
        y_true: Union[Sequence[int], np.ndarray],
        *,
        from_probs: bool = False,
    ) -> "PlattScaler":
        logits = self._to_logits(logits_or_probs, from_probs=from_probs)
        y = np.asarray(y_true, dtype=np.int64)
        if logits.shape[0] != y.shape[0]:
            raise ValueError(f"Mismatched lengths: {logits.shape[0]} vs {y.shape[0]}")
        if y.size == 0:
            raise ValueError("Cannot fit PlattScaler on empty data.")

        unique_classes = np.unique(y)
        if unique_classes.size < 2:
            # Degenerate single-class validation split fallback
            mean_y = float(np.mean(y))
            self.slope = 0.0
            self.intercept = float(prob_to_logit([mean_y], eps=self.eps)[0])
            self.fitted = True
            return self

        clf = LogisticRegression(C=self.C, solver="lbfgs", max_iter=1000)
        clf.fit(logits.reshape(-1, 1), y)
        self.slope = float(clf.coef_[0, 0])
        self.intercept = float(clf.intercept_[0])
        self.fitted = True
        return self

    def predict_proba(
        self,
        logits_or_probs: Union[Sequence[float], np.ndarray],
        *,
        from_probs: bool = False,
    ) -> np.ndarray:
        logits = self._to_logits(logits_or_probs, from_probs=from_probs)
        return logit_to_prob(self.slope * logits + self.intercept)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "platt_scaler",
            "C": self.C,
            "slope": self.slope,
            "intercept": self.intercept,
            "eps": self.eps,
            "fitted": self.fitted,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PlattScaler":
        obj = cls(
            C=float(data.get("C", 1e3)),
            slope=float(data["slope"]),
            intercept=float(data["intercept"]),
            eps=float(data.get("eps", 1e-6)),
        )
        obj.fitted = bool(data.get("fitted", True))
        return obj

    def save_json(self, path: Union[str, Path]) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> "PlattScaler":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# Calibrator 3: Logistic Log-Odds Stacking Meta-Model
# ---------------------------------------------------------------------------


def _extract_model_logit(rec: Mapping[str, Any], eps: float = 1e-6) -> float:
    if "model_logit" in rec and rec["model_logit"] is not None:
        return float(rec["model_logit"])
    for key in ("raw_prob", "prob", "pred_prob", "p_raw"):
        if key in rec and rec[key] is not None:
            return float(prob_to_logit([float(rec[key])], eps=eps)[0])
    raise KeyError(
        "Record must contain 'model_logit' or one of ('raw_prob', 'prob', 'pred_prob', 'p_raw')."
    )


def _extract_market_logit(rec: Mapping[str, Any], eps: float = 1e-6) -> float:
    if "market_logit" in rec and rec["market_logit"] is not None:
        return float(rec["market_logit"])
    if "market_prob" in rec and rec["market_prob"] is not None:
        return float(prob_to_logit([float(rec["market_prob"])], eps=eps)[0])
    return 0.0


def extract_stacker_features(
    records: Sequence[Mapping[str, Any]],
    *,
    feature_names: Optional[Sequence[str]] = None,
    include_market_logit: bool = False,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, List[str]]:
    """Build feature matrix for LogOddsStacker from canonical keyword task/prediction records.

    Expected canonical fields per record:
      - model_logit (or raw_prob / prob / pred_prob)
      - mentioned_in_prefix (bool/int/float)
      - mentioned_in_recent_posts (bool/int/float)
      - progress_frac (float in [0, 1])
      - historical_base_rate (float in [0, 1]) -> converted to base_rate_logit
      - optional market_logit (or market_prob)
    """
    if feature_names is None:
        cols = list(DEFAULT_STACKER_FEATURES)
        if include_market_logit:
            cols.append("market_logit")
    else:
        cols = list(feature_names)

    rows: List[List[float]] = []
    for rec in records:
        row: List[float] = []
        for col in cols:
            if col == "model_logit":
                row.append(_extract_model_logit(rec, eps=eps))
            elif col == "mentioned_in_prefix":
                row.append(1.0 if bool(rec.get("mentioned_in_prefix", False)) else 0.0)
            elif col == "mentioned_in_recent_posts":
                row.append(1.0 if bool(rec.get("mentioned_in_recent_posts", False)) else 0.0)
            elif col == "progress_frac":
                row.append(float(rec.get("progress_frac", 0.0)))
            elif col == "base_rate_logit":
                if "base_rate_logit" in rec and rec["base_rate_logit"] is not None:
                    row.append(float(rec["base_rate_logit"]))
                else:
                    br = float(rec.get("historical_base_rate", 0.5))
                    row.append(float(prob_to_logit([br], eps=eps)[0]))
            elif col == "market_logit":
                row.append(_extract_market_logit(rec, eps=eps))
            else:
                val = rec.get(col, 0.0)
                row.append(0.0 if val is None else float(val))
        rows.append(row)

    X = np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, len(cols)), dtype=np.float64)
    return X, cols


class LogOddsStacker:
    """L2-regularized logistic regression stacking model in log-odds space.

    Default features:
      [model_logit, mentioned_in_prefix, mentioned_in_recent_posts,
       progress_frac, base_rate_logit] (+ optional market_logit).
    """

    def __init__(
        self,
        C: float = 1.0,
        include_market_logit: bool = False,
        feature_names: Optional[Sequence[str]] = None,
        tune_c: bool = False,
        c_grid: Sequence[float] = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0),
        eps: float = 1e-6,
    ) -> None:
        self.C = float(C)
        self.include_market_logit = bool(include_market_logit)
        self.feature_names: List[str] = (
            list(feature_names)
            if feature_names is not None
            else list(DEFAULT_STACKER_FEATURES)
            + (["market_logit"] if include_market_logit else [])
        )
        self.tune_c = bool(tune_c)
        self.c_grid = tuple(float(c) for c in c_grid)
        self.eps = float(eps)
        self.coef_: np.ndarray = np.zeros(len(self.feature_names), dtype=np.float64)
        self.intercept_: float = 0.0
        self.fitted = False

    def _select_best_c(self, X: np.ndarray, y: np.ndarray) -> float:
        unique, counts = np.unique(y, return_counts=True)
        if unique.size < 2 or int(np.min(counts)) < 3:
            return self.C
        n_splits = min(5, int(np.min(counts)))
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        best_c = self.C
        best_ll = float("inf")
        for cand_c in self.c_grid:
            oof = np.zeros(y.shape[0], dtype=np.float64)
            for tr_idx, va_idx in skf.split(X, y):
                clf = LogisticRegression(C=cand_c, solver="lbfgs", max_iter=1000)
                clf.fit(X[tr_idx], y[tr_idx])
                oof[va_idx] = clf.predict_proba(X[va_idx])[:, 1]
            ll = binary_log_loss(y, oof, eps=self.eps)
            if ll < best_ll:
                best_ll = ll
                best_c = cand_c
        return float(best_c)

    def fit_matrix(
        self,
        X: np.ndarray,
        y_true: Union[Sequence[int], np.ndarray],
        feature_names: Optional[Sequence[str]] = None,
    ) -> "LogOddsStacker":
        X_arr = np.asarray(X, dtype=np.float64)
        y = np.asarray(y_true, dtype=np.int64)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D feature matrix, got shape {X_arr.shape}")
        if X_arr.shape[0] != y.shape[0]:
            raise ValueError(f"Mismatched lengths: {X_arr.shape[0]} vs {y.shape[0]}")
        if y.size == 0:
            raise ValueError("Cannot fit LogOddsStacker on empty data.")

        if feature_names is not None:
            self.feature_names = list(feature_names)
        if len(self.feature_names) != X_arr.shape[1]:
            self.feature_names = [f"f{i}" for i in range(X_arr.shape[1])]

        if np.unique(y).size < 2:
            mean_y = float(np.mean(y))
            self.coef_ = np.zeros(X_arr.shape[1], dtype=np.float64)
            self.intercept_ = float(prob_to_logit([mean_y], eps=self.eps)[0])
            self.fitted = True
            return self

        if self.tune_c:
            self.C = self._select_best_c(X_arr, y)

        clf = LogisticRegression(C=self.C, solver="lbfgs", max_iter=1000)
        clf.fit(X_arr, y)
        self.coef_ = np.asarray(clf.coef_[0], dtype=np.float64)
        self.intercept_ = float(clf.intercept_[0])
        self.fitted = True
        return self

    def fit(
        self,
        records: Sequence[Mapping[str, Any]],
        y_true: Optional[Union[Sequence[int], np.ndarray]] = None,
    ) -> "LogOddsStacker":
        X, cols = extract_stacker_features(
            records,
            feature_names=self.feature_names,
            include_market_logit=self.include_market_logit,
            eps=self.eps,
        )
        if y_true is None:
            y = np.asarray([int(r["label"]) for r in records], dtype=np.int64)
        else:
            y = np.asarray(y_true, dtype=np.int64)
        return self.fit_matrix(X, y, feature_names=cols)

    def predict_proba_matrix(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        logits = X_arr @ self.coef_ + self.intercept_
        return logit_to_prob(logits)

    def predict_proba(self, records: Sequence[Mapping[str, Any]]) -> np.ndarray:
        X, _ = extract_stacker_features(
            records,
            feature_names=self.feature_names,
            include_market_logit=self.include_market_logit,
            eps=self.eps,
        )
        return self.predict_proba_matrix(X)

    def feature_weights(self) -> Dict[str, float]:
        return {name: float(w) for name, w in zip(self.feature_names, self.coef_)}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "log_odds_stacker",
            "C": self.C,
            "include_market_logit": self.include_market_logit,
            "feature_names": list(self.feature_names),
            "coef": [float(c) for c in self.coef_],
            "intercept": float(self.intercept_),
            "eps": self.eps,
            "fitted": self.fitted,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LogOddsStacker":
        obj = cls(
            C=float(data.get("C", 1.0)),
            include_market_logit=bool(data.get("include_market_logit", False)),
            feature_names=list(data["feature_names"]),
            eps=float(data.get("eps", 1e-6)),
        )
        obj.coef_ = np.asarray(data["coef"], dtype=np.float64)
        obj.intercept_ = float(data["intercept"])
        obj.fitted = bool(data.get("fitted", True))
        return obj

    def save_json(self, path: Union[str, Path]) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> "LogOddsStacker":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# JSONL loading, merging, and CLI workflow
# ---------------------------------------------------------------------------


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def merge_predictions_with_tasks(
    preds: Sequence[Mapping[str, Any]],
    tasks: Optional[Sequence[Mapping[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Optionally join prediction JSONL records with canonical keyword_tasks JSONL by task_id."""
    if not tasks:
        return [dict(p) for p in preds]
    task_map = {str(t["task_id"]): dict(t) for t in tasks if "task_id" in t}
    merged: List[Dict[str, Any]] = []
    for p in preds:
        tid = str(p.get("task_id", ""))
        base = dict(task_map.get(tid, {}))
        base.update(p)
        merged.append(base)
    return merged


def _eval_by_progress_frac(
    records: Sequence[Mapping[str, Any]],
    probs: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Dict[str, Any]]:
    by_frac: Dict[str, List[int]] = {}
    for idx, rec in enumerate(records):
        key = f"{float(rec.get('progress_frac', 0.0)):.2f}"
        by_frac.setdefault(key, []).append(idx)

    out: Dict[str, Dict[str, Any]] = {}
    for key in sorted(by_frac):
        idxs = by_frac[key]
        y_sub = np.asarray([int(records[i]["label"]) for i in idxs], dtype=np.int64)
        p_sub = probs[idxs]
        metrics = evaluate_calibration_metrics(y_sub, p_sub, n_bins=n_bins)
        # Keep summary compact per slice
        metrics.pop("reliability_bins", None)
        out[key] = metrics
    return out


def run_calibration_pipeline(
    val_records: Sequence[Mapping[str, Any]],
    test_records: Optional[Sequence[Mapping[str, Any]]] = None,
    *,
    methods: Sequence[str] = ("temperature", "platt", "stacker"),
    stacker_c: float = 1.0,
    tune_stacker_c: bool = False,
    use_market_logit: bool = False,
    n_bins: int = 10,
) -> Tuple[Dict[str, Any], Dict[str, Any], Optional[List[Dict[str, Any]]]]:
    """Fit calibrators strictly on validation records and evaluate on val & test."""
    y_val = np.asarray([int(r["label"]) for r in val_records], dtype=np.int64)
    val_logits = np.asarray([_extract_model_logit(r) for r in val_records], dtype=np.float64)
    val_raw_probs = logit_to_prob(val_logits)

    calibrators_serialized: Dict[str, Any] = {}
    metrics_report: Dict[str, Any] = {
        "val": {
            "raw": evaluate_calibration_metrics(y_val, val_raw_probs, n_bins=n_bins),
            "raw_by_progress_frac": _eval_by_progress_frac(val_records, val_raw_probs, n_bins=n_bins),
        }
    }

    has_test = bool(test_records)
    test_out_records: Optional[List[Dict[str, Any]]] = None
    if has_test and test_records is not None:
        y_test = np.asarray([int(r["label"]) for r in test_records], dtype=np.int64)
        test_logits = np.asarray([_extract_model_logit(r) for r in test_records], dtype=np.float64)
        test_raw_probs = logit_to_prob(test_logits)
        metrics_report["test"] = {
            "raw": evaluate_calibration_metrics(y_test, test_raw_probs, n_bins=n_bins),
            "raw_by_progress_frac": _eval_by_progress_frac(test_records, test_raw_probs, n_bins=n_bins),
        }
        test_out_records = []
        for idx, rec in enumerate(test_records):
            copy_rec = dict(rec)
            copy_rec["prob_raw"] = float(test_raw_probs[idx])
            test_out_records.append(copy_rec)

    for method in methods:
        m = method.lower().strip()
        if m == "temperature":
            cal = TemperatureScaler().fit(val_logits, y_val, from_probs=False)
            calibrators_serialized["temperature"] = cal.to_dict()
            val_p = cal.predict_proba(val_logits, from_probs=False)
            metrics_report["val"]["temperature"] = evaluate_calibration_metrics(y_val, val_p, n_bins=n_bins)
            metrics_report["val"]["temperature_by_progress_frac"] = _eval_by_progress_frac(
                val_records, val_p, n_bins=n_bins
            )
            if has_test and test_records is not None and test_out_records is not None:
                test_p = cal.predict_proba(test_logits, from_probs=False)
                metrics_report["test"]["temperature"] = evaluate_calibration_metrics(
                    y_test, test_p, n_bins=n_bins
                )
                metrics_report["test"]["temperature_by_progress_frac"] = _eval_by_progress_frac(
                    test_records, test_p, n_bins=n_bins
                )
                for idx, p_i in enumerate(test_p):
                    test_out_records[idx]["prob_temperature"] = float(p_i)

        elif m == "platt":
            cal = PlattScaler().fit(val_logits, y_val, from_probs=False)
            calibrators_serialized["platt"] = cal.to_dict()
            val_p = cal.predict_proba(val_logits, from_probs=False)
            metrics_report["val"]["platt"] = evaluate_calibration_metrics(y_val, val_p, n_bins=n_bins)
            metrics_report["val"]["platt_by_progress_frac"] = _eval_by_progress_frac(
                val_records, val_p, n_bins=n_bins
            )
            if has_test and test_records is not None and test_out_records is not None:
                test_p = cal.predict_proba(test_logits, from_probs=False)
                metrics_report["test"]["platt"] = evaluate_calibration_metrics(
                    y_test, test_p, n_bins=n_bins
                )
                metrics_report["test"]["platt_by_progress_frac"] = _eval_by_progress_frac(
                    test_records, test_p, n_bins=n_bins
                )
                for idx, p_i in enumerate(test_p):
                    test_out_records[idx]["prob_platt"] = float(p_i)

        elif m == "stacker":
            cal = LogOddsStacker(
                C=stacker_c,
                include_market_logit=use_market_logit,
                tune_c=tune_stacker_c,
            ).fit(val_records, y_val)
            calibrators_serialized["stacker"] = cal.to_dict()
            val_p = cal.predict_proba(val_records)
            metrics_report["val"]["stacker"] = evaluate_calibration_metrics(y_val, val_p, n_bins=n_bins)
            metrics_report["val"]["stacker_by_progress_frac"] = _eval_by_progress_frac(
                val_records, val_p, n_bins=n_bins
            )
            if has_test and test_records is not None and test_out_records is not None:
                test_p = cal.predict_proba(test_records)
                metrics_report["test"]["stacker"] = evaluate_calibration_metrics(
                    y_test, test_p, n_bins=n_bins
                )
                metrics_report["test"]["stacker_by_progress_frac"] = _eval_by_progress_frac(
                    test_records, test_p, n_bins=n_bins
                )
                for idx, p_i in enumerate(test_p):
                    test_out_records[idx]["prob_stacker"] = float(p_i)
        else:
            raise ValueError(f"Unknown calibration method: {method!r}")

    return calibrators_serialized, metrics_report, test_out_records


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fit post-hoc calibration (Temperature, Platt, Log-Odds Stacker) strictly on val."
    )
    parser.add_argument("--val-preds", type=Path, required=True, help="Validation predictions JSONL.")
    parser.add_argument(
        "--val-tasks",
        type=Path,
        default=None,
        help="Optional keyword_tasks_val.jsonl to merge metadata by task_id.",
    )
    parser.add_argument("--test-preds", type=Path, default=None, help="Optional test predictions JSONL.")
    parser.add_argument(
        "--test-tasks",
        type=Path,
        default=None,
        help="Optional keyword_tasks_test.jsonl to merge metadata by task_id.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write calibrators.json, calibration_metrics.json, and calibrated_test_preds.jsonl.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["temperature", "platt", "stacker"],
        choices=["temperature", "platt", "stacker"],
        help="Calibration methods to fit.",
    )
    parser.add_argument("--stacker-c", type=float, default=1.0, help="L2 inverse regularization C.")
    parser.add_argument(
        "--tune-stacker-c",
        action="store_true",
        help="Tune stacker C via stratified CV strictly inside val split.",
    )
    parser.add_argument(
        "--use-market-logit",
        action="store_true",
        help="Include market_logit feature in LogOddsStacker.",
    )
    parser.add_argument("--n-bins", type=int, default=10, help="Number of bins for ECE/reliability curve.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = build_arg_parser().parse_args(argv)

    val_preds = _read_jsonl(args.val_preds)
    val_tasks = _read_jsonl(args.val_tasks) if args.val_tasks else None
    val_records = merge_predictions_with_tasks(val_preds, val_tasks)

    test_records = None
    if args.test_preds is not None:
        test_preds = _read_jsonl(args.test_preds)
        test_tasks = _read_jsonl(args.test_tasks) if args.test_tasks else None
        test_records = merge_predictions_with_tasks(test_preds, test_tasks)

    calibrators, metrics, calibrated_test = run_calibration_pipeline(
        val_records=val_records,
        test_records=test_records,
        methods=args.methods,
        stacker_c=args.stacker_c,
        tune_stacker_c=args.tune_stacker_c,
        use_market_logit=args.use_market_logit,
        n_bins=args.n_bins,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "calibrators.json").write_text(
        json.dumps(calibrators, indent=2), encoding="utf-8"
    )
    (args.output_dir / "calibration_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    if calibrated_test is not None:
        _write_jsonl(args.output_dir / "calibrated_test_preds.jsonl", calibrated_test)

    logger.info("Saved calibration artifacts to %s", args.output_dir)
    for split_name in ("val", "test"):
        if split_name not in metrics:
            continue
        logger.info("=== %s metrics ===", split_name.upper())
        for name in ("raw", *args.methods):
            m = metrics[split_name].get(name)
            if not m:
                continue
            logger.info(
                "  %-12s | Brier=%.4f | LogLoss=%.4f | ECE=%.4f | PR-AUC=%s",
                name,
                m["brier"],
                m["log_loss"],
                m["ece"],
                f"{m['pr_auc']:.4f}" if m.get("pr_auc") is not None else "n/a",
            )


if __name__ == "__main__":
    main()
