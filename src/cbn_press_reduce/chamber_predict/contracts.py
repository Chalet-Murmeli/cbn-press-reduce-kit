"""Contracts for version-pinned chamber pressure prediction, handover continuity, and emit gating."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

# Handover classification labels.
HANDOVER_BASELINE_ONLY = "BASELINE_ONLY"
HANDOVER_FULL_REVISION = "FULL_REVISION"

# Eligibility decision labels (can_emit is True only for the *_OK family).
ELIGIBLE_OK = "ELIGIBLE_OK"
ELIGIBLE_DOWNWEIGHTED = "ELIGIBLE_DOWNWEIGHTED"
REJECT_BLANK_SLOT = "REJECT_BLANK_SLOT"
REJECT_SENSOR_FAULT = "REJECT_SENSOR_FAULT"
REJECT_FUTURE_WINDOW = "REJECT_FUTURE_WINDOW"
REJECT_INVALID_AXIS = "REJECT_INVALID_AXIS"
REJECT_DUPLICATE_KEY = "REJECT_DUPLICATE_KEY"
REJECT_QUARANTINED = "REJECT_QUARANTINED"
REJECT_BATCH_HELD = "REJECT_BATCH_HELD"
REJECT_BATCH_INVALIDATED = "REJECT_BATCH_INVALIDATED"

# Reasons that still allow the shift to keep emitting numbers.
EMITTABLE_REASONS: frozenset[str] = frozenset({ELIGIBLE_OK, ELIGIBLE_DOWNWEIGHTED})


@dataclass(frozen=True)
class PredictionRecord:
    """Single-sample chamber pressure prediction pinned to one recipe version and checkpoint."""

    sample_key: str
    press_id: str
    anvil_axis: str
    cycle_ts: int
    predicted_cell_gpa: float
    effective_weight: float
    contributes: bool
    recipe_id: str
    recipe_version: int
    ckpt_id: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize one prediction record."""
        return asdict(self)


@dataclass(frozen=True)
class PredictionBatchResult:
    """Order-invariant batch prediction summary backed by exact fixed-point tick sums."""

    recipe_id: str
    recipe_version: int
    ckpt_id: int
    records: tuple[PredictionRecord, ...]
    contributing_count: int
    weighted_mean_gpa: float
    arithmetic_mean_gpa: float
    sum_gpa: float
    weight_sum: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize batch prediction payload without leaking the full record tuple twice."""
        return {
            "recipe_id": self.recipe_id,
            "recipe_version": self.recipe_version,
            "ckpt_id": self.ckpt_id,
            "contributing_count": self.contributing_count,
            "weighted_mean_gpa": self.weighted_mean_gpa,
            "arithmetic_mean_gpa": self.arithmetic_mean_gpa,
            "sum_gpa": self.sum_gpa,
            "weight_sum": self.weight_sum,
            "records": [r.to_dict() for r in self.records],
        }


@dataclass(frozen=True)
class HandoverAssessment:
    """Describes how two recipe versions relate and the continuity-corrected carry-over state."""

    previous_version: int
    next_version: int
    kind: str
    baseline_only: bool
    adjusted_bias: float
    weights: tuple[float, ...]
    max_prediction_drift: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize the handover continuity assessment."""
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class EligibilityDecision:
    """Per-sample verdict on whether the shift may keep emitting chamber pressure numbers."""

    sample_key: str
    press_id: str
    anvil_axis: str
    cycle_ts: int
    can_emit: bool
    contributing: bool
    reason: str
    detail: str
    recipe_id: str
    recipe_version: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize one eligibility decision."""
        return asdict(self)


@dataclass(frozen=True)
class EligibilityBatchResult:
    """Aggregate gate outcome telling the floor which samples still produce usable numbers."""

    recipe_id: str
    recipe_version: int
    ckpt_id: int
    decisions: tuple[EligibilityDecision, ...]
    emittable_count: int
    contributing_count: int
    rejected_count: int
    reason_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the eligibility gate summary."""
        return {
            "recipe_id": self.recipe_id,
            "recipe_version": self.ckpt_id and self.recipe_id,
            "recipe_version": self.recipe_version,
            "ckpt_id": self.ckpt_id,
            "emittable_count": self.emittable_count,
            "contributing_count": self.contributing_count,
            "rejected_count": self.rejected_count,
            "reason_counts": dict(self.reason_counts),
            "decisions": [d.to_dict() for d in self.decisions],
        }
