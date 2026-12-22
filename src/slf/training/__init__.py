"""Training, calibration, and Stage 2 RL modules for Speaker-Specific Language Forecasting.

Uses PEP 562 lazy exports so `python -m slf.training.{sft_lora,calibration,rl_selector}`
executes cleanly without runpy RuntimeWarnings while keeping top-level imports convenient.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any, Dict, Tuple

_EXPORTS: Dict[str, Tuple[str, str]] = {
    "TemperatureScaler": ("slf.training.calibration", "TemperatureScaler"),
    "PlattScaler": ("slf.training.calibration", "PlattScaler"),
    "LogOddsStacker": ("slf.training.calibration", "LogOddsStacker"),
    "brier_score": ("slf.training.calibration", "brier_score"),
    "binary_log_loss": ("slf.training.calibration", "binary_log_loss"),
    "expected_calibration_error": ("slf.training.calibration", "expected_calibration_error"),
    "evaluate_calibration_metrics": ("slf.training.calibration", "evaluate_calibration_metrics"),
    "prob_to_logit": ("slf.training.calibration", "prob_to_logit"),
    "logit_to_prob": ("slf.training.calibration", "logit_to_prob"),
    "compute_brier_reward": ("slf.training.rl_selector", "compute_brier_reward"),
    "compute_dr_grpo_advantages": ("slf.training.rl_selector", "compute_dr_grpo_advantages"),
    "parse_probability_output": ("slf.training.rl_selector", "parse_probability_output"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr_name = _EXPORTS[name]
        mod = import_module(mod_name)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
