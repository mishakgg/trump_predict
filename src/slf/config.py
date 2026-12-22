"""Unified configuration, model specs, chronological cutoffs, and canonical schemas."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


def get_project_root() -> Path:
    """Resolve project root from SLF_ROOT env var or package location."""
    env_root = os.environ.get("SLF_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    params_b: float
    release_date: str
    default_lr: float
    default_lora_r: int
    default_lora_alpha: int
    default_batch_size: int
    default_grad_accum: int
    recommended_gpu: str


QWEN35_MODELS: Dict[str, ModelSpec] = {
    "4b-base": ModelSpec(
        key="4b-base",
        hf_id="Qwen/Qwen3.5-4B-Base",
        params_b=4.0,
        release_date="2026-02-27",
        default_lr=2e-4,
        default_lora_r=32,
        default_lora_alpha=64,
        default_batch_size=2,
        default_grad_accum=4,
        recommended_gpu="L4 or G4",
    ),
    "9b-base": ModelSpec(
        key="9b-base",
        hf_id="Qwen/Qwen3.5-9B-Base",
        params_b=9.0,
        release_date="2026-02-26",
        default_lr=1.2e-4,
        default_lora_r=32,
        default_lora_alpha=64,
        default_batch_size=1,
        default_grad_accum=8,
        recommended_gpu="G4, A100, or L4 (4-bit QLoRA)",
    ),
    "4b": ModelSpec(
        key="4b",
        hf_id="Qwen/Qwen3.5-4B",
        params_b=4.0,
        release_date="2026-03-02",
        default_lr=2e-4,
        default_lora_r=32,
        default_lora_alpha=64,
        default_batch_size=2,
        default_grad_accum=8,
        recommended_gpu="L4 or G4",
    ),
    "9b": ModelSpec(
        key="9b",
        hf_id="Qwen/Qwen3.5-9B",
        params_b=9.0,
        release_date="2026-03-02",
        default_lr=1.5e-4,
        default_lora_r=32,
        default_lora_alpha=64,
        default_batch_size=2,
        default_grad_accum=8,
        recommended_gpu="G4 or A100",
    ),
    "27b": ModelSpec(
        key="27b",
        hf_id="Qwen/Qwen3.5-27B",
        params_b=27.8,
        release_date="2026-02-24",
        default_lr=1e-4,
        default_lora_r=32,
        default_lora_alpha=64,
        default_batch_size=1,
        default_grad_accum=16,
        recommended_gpu="G4 (96GB BF16 LoRA)",
    ),
}


@dataclass(frozen=True)
class DatasetSources:
    factbase_hf: str = "arianpasquali/rollcall-factbase-trump-discourses"
    trump_chronos_hf: str = "parisaslanidis/populism-trump-chronos"
    twitter_hf: str = "fschlatt/trump-tweets"
    truth_social_hf: str = "chrissoria/trump-truth-social"
    truth_social_github_csv: str = (
        "https://raw.githubusercontent.com/stiles/trump-truth-social-archive/"
        "main/data/truth_archive.csv"
    )


@dataclass(frozen=True)
class TemporalCutoffs:
    """Strict UTC chronological split boundaries aligned to Qwen3.5 release dates."""

    data_start_utc: str = "2015-06-01T00:00:00Z"
    train_end_utc: str = "2025-10-31T23:59:59Z"
    val_start_utc: str = "2025-11-01T00:00:00Z"
    val_end_utc: str = "2026-02-09T23:59:59Z"
    # 2026-02-10..2026-03-02 is an excluded buffer spanning Qwen3.5 releases
    prospective_test_start_utc: str = "2026-03-03T00:00:00Z"
    social_dark_gap_start_utc: str = "2021-01-09T00:00:00Z"
    social_dark_gap_end_utc: str = "2022-02-20T23:59:59Z"


@dataclass
class ProjectPaths:
    root: Path = field(default_factory=get_project_root)

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def outputs_dir(self) -> Path:
        return self.root / "outputs"

    @property
    def checkpoints_dir(self) -> Path:
        return self.outputs_dir / "checkpoints"

    @property
    def eval_dir(self) -> Path:
        return self.outputs_dir / "eval"

    @property
    def speeches_clean_path(self) -> Path:
        return self.processed_dir / "speeches_clean.parquet"

    @property
    def social_clean_path(self) -> Path:
        return self.processed_dir / "social_clean.parquet"

    @property
    def sft_train_path(self) -> Path:
        return self.processed_dir / "sft_train.jsonl"

    @property
    def sft_val_path(self) -> Path:
        return self.processed_dir / "sft_val.jsonl"

    @property
    def eval_prospective_path(self) -> Path:
        return self.processed_dir / "eval_prospective.jsonl"

    @property
    def keyword_tasks_train_path(self) -> Path:
        return self.processed_dir / "keyword_tasks_train.jsonl"

    @property
    def keyword_tasks_val_path(self) -> Path:
        return self.processed_dir / "keyword_tasks_val.jsonl"

    @property
    def keyword_tasks_test_path(self) -> Path:
        return self.processed_dir / "keyword_tasks_test.jsonl"

    @property
    def data_report_path(self) -> Path:
        return self.processed_dir / "data_report.json"

    def ensure_dirs(self) -> None:
        for d in (
            self.raw_dir,
            self.processed_dir,
            self.outputs_dir,
            self.checkpoints_dir,
            self.eval_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


REPLAY_FRACTIONS: List[float] = [0.0, 0.25, 0.50, 0.75]
CONTEXT_LOOKBACK_HOURS: int = 72
MAX_CONTEXT_POSTS: int = 12
RECENCY_HALF_LIFE_DAYS: float = 365.0 * 2.0  # 2-year exponential decay half-life

SOURCES = DatasetSources()
CUTOFFS = TemporalCutoffs()
