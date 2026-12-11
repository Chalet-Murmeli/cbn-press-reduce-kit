"""Data contracts for five-way numeric parity fuzzing, fault replay, and memory benching."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class SyntheticChamberConfig:
    """Parameters governing synthetic six-anvil cBN synthesis stream generation."""

    sample_count: int = 120
    seed: int = 1103
    press_count: int = 3
    base_ts: int = 1_735_689_600
    blank_ratio: float = 0.0
    future_ratio: float = 0.0
    fault_ratio: float = 0.0
    overpressure_ratio: float = 0.0
    temp_offset_k: float = 0.0


@dataclass(frozen=True)
class FiveWayParityReport:
    """Comparison across single, micro, full, shuffled, and blank-masked reductions."""

    sample_count: int
    active_count: int
    micro_batch_size: int
    max_weight_diff: float
    max_bias_diff: float
    max_loss_diff: float
    overall_max_diff: float
    equivalent: bool
    mode_losses: dict[str, float]
    reference_weights: tuple[float, ...]
    reference_bias: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize five-way parity report."""
        data = asdict(self)
        data["reference_weights"] = list(self.reference_weights)
        return data


@dataclass(frozen=True)
class DirtySwitchReplayReport:
    """Verification report from replaying concurrency, retraction, and sensor-fault scenarios."""

    optimistic_lock_rejected: bool
    stale_recipe_commit_rejected: bool
    late_shard_retraction_exact: bool
    rollback_isolation_exact: bool
    extreme_offset_finite: bool
    broken_thermocouple_isolated: bool
    baseline_handover_predictions_stable: bool
    full_revision_predictions_change: bool
    invalidated_batch_replay_rejected: bool
    post_rollback_predictions_use_restored_recipe: bool
    all_passed: bool
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize fault-replay verification report."""
        return asdict(self)


@dataclass(frozen=True)
class MemoryBenchReport:
    """Streaming throughput and bounded-memory tracemalloc benchmark telemetry."""

    items: int
    batches: int
    batch_size: int
    elapsed_ms: float
    samples_per_sec: float
    current_mem_kib: float
    peak_mem_kib: float
    peak_per_item_bytes: float
    final_step_index: int
    final_loss: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize streaming memory and throughput metrics."""
        return {
            "items": self.items,
            "batches": self.batches,
            "batch_size": self.batch_size,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "samples_per_sec": round(self.samples_per_sec, 1),
            "current_mem_kib": round(self.current_mem_kib, 2),
            "peak_mem_kib": round(self.peak_mem_kib, 2),
            "peak_per_item_bytes": round(self.peak_per_item_bytes, 2),
            "final_step_index": self.final_step_index,
            "final_loss": self.final_loss,
        }


@dataclass(frozen=True)
class FrequentSwitchStressReport:
    """Latency and bounded-memory regression telemetry for repeated recipe version switches."""

    switch_count: int
    predictions_per_switch: int
    total_predictions: int
    elapsed_ms: float
    predictions_per_sec: float
    peak_mem_kib: float
    cache_entries: int
    cache_capacity: int
    max_handover_drift: float
    bounded_memory: bool
    latency_regressed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize frequent-switch stress telemetry."""
        return {
            "switch_count": self.switch_count,
            "predictions_per_switch": self.predictions_per_switch,
            "total_predictions": self.total_predictions,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "predictions_per_sec": round(self.predictions_per_sec, 1),
            "peak_mem_kib": round(self.peak_mem_kib, 2),
            "cache_entries": self.cache_entries,
            "cache_capacity": self.cache_capacity,
            "max_handover_drift": self.max_handover_drift,
            "bounded_memory": self.bounded_memory,
            "latency_regressed": self.latency_regressed,
        }
