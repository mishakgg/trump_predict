"""RL Context-Selection Pilot (Arm A) for Speaker-Specific Language Forecasting."""

from slf.rl.policy import (
    sample_subset_plackett_luce,
    subset_logprob_plackett_luce,
    policy_entropy,
    compute_grpo_group_advantages,
)

__all__ = [
    "sample_subset_plackett_luce",
    "subset_logprob_plackett_luce",
    "policy_entropy",
    "compute_grpo_group_advantages",
]
