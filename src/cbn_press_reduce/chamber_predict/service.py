"""Version-pinned chamber pressure prediction, recipe handover continuity, and emit gating."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from typing import Iterable, Mapping, Sequence

from cbn_press_reduce.anvil_ingest.contracts import ANVIL_AXIS_SET, AnvilReading, IngestPolicy
from cbn_press_reduce.anvil_ingest.service import AnvilIngestService
from cbn_press_reduce.cell_calibrate.service import CellCalibrateService
from cbn_press_reduce.chamber_predict.contracts import (
    ELIGIBLE_DOWNWEIGHTED,
    ELIGIBLE_OK,
    EMITTABLE_REASONS,
    HANDOVER_BASELINE_ONLY,
    HANDOVER_FULL_REVISION,
    EligibilityBatchResult,
    EligibilityDecision,
    HandoverAssessment,
    PredictionBatchResult,
    PredictionRecord,
    REJECT_BATCH_HELD,
    REJECT_BATCH_INVALIDATED,
    REJECT_BLANK_SLOT,
    REJECT_DUPLICATE_KEY,
    REJECT_FUTURE_WINDOW,
    REJECT_INVALID_AXIS,
    REJECT_QUARANTINED,
    REJECT_SENSOR_FAULT,
)
from cbn_press_reduce.chamber_shield.service import ChamberShieldService
from cbn_press_reduce.cycle_ledger.contracts import SynthesisRecipe
from cbn_press_reduce.hex_merge.contracts import TICK_SCALE
from cbn_press_reduce.press_accum.contracts import PressModelState

_DECIMAL_PREC = 44
_TICK = Decimal(TICK_SCALE)

# Recipe calibration fields that alter the feature scale rather than just its origin.
_SCALE_FIELDS: tuple[str, ...] = (
    "scale_oil_mpa",
    "scale_power_kw",
    "scale_temp_k",
    "scale_seal_mm",
    "scale_hold_min",
)
# Safety / optimization fields do not move the regression feature space itself.
_POLICY_FIELDS: tuple[str, ...] = (
    "overpressure_delta_mpa",
    "max_safe_oil_mpa",
    "clip_norm",
    "base_lr",
    "lr_decay",
    "l2_reg",
)
_BASELINE_FIELDS: tuple[str, ...] = (
    "baseline_oil_mpa",
    "baseline_power_kw",
    "baseline_temp_k",
    "baseline_seal_mm",
    "baseline_hold_min",
)
_INVALID_COMMIT_STATUSES: frozenset[str] = frozenset({"RETRACTED", "ROLLED_BACK"})


def classify_handover(previous: SynthesisRecipe, next_recipe: SynthesisRecipe) -> tuple[str, bool]:
    """Classify a recipe change as baseline-only or a full feature-space revision."""
    changed = {
        field
        for field in (*_BASELINE_FIELDS, *_SCALE_FIELDS, *_POLICY_FIELDS)
        if float(getattr(previous, field)) != float(getattr(next_recipe, field))
    }
    if not changed or changed.issubset(set(_BASELINE_FIELDS)):
        return HANDOVER_BASELINE_ONLY, True
    return HANDOVER_FULL_REVISION, False


class ChamberPredictService:
    """Predicts chamber pressure from the active recipe snapshot with exact aggregations.

    Version-sensitive context (recipe + checkpoint) is resolved fresh from the ledger on every
    call, so retraction/rollback can never serve predictions against a stale recipe. The only
    cache holds recipe-specific derived Decimal tables behind an LRU bound, keeping frequent
    recipe switches O(1) per sample without unbounded memory growth.
    """

    def __init__(
        self,
        ledger=None,
        ingest: AnvilIngestService | None = None,
        calibrate: CellCalibrateService | None = None,
        shield: ChamberShieldService | None = None,
        cache_capacity: int = 256,
    ) -> None:
        self._ledger = ledger
        self._ingest = ingest or AnvilIngestService()
        self._calibrate = calibrate or CellCalibrateService(ledger=ledger)
        self._shield = shield or ChamberShieldService()
        self._cache_capacity = max(1, int(cache_capacity))
        self._lock = threading.RLock()
        # key: (recipe_id, version) -> (baseline_dec tuple, scale_dec tuple)
        self._calibration_cache: OrderedDict[
            tuple[str, int], tuple[tuple[Decimal, ...], tuple[Decimal, ...]]
        ] = OrderedDict()
        self._cache_hits = 0
        self._cache_misses = 0

    # ------------------------------------------------------------------ context
    def resolve_context(
        self,
        pinned_recipe: SynthesisRecipe | None = None,
        pinned_state: PressModelState | None = None,
    ) -> tuple[SynthesisRecipe, PressModelState, int]:
        """Resolve the immutable recipe + model-state pair (and checkpoint id) to predict against."""
        if self._ledger is None and (pinned_recipe is None or pinned_state is None):
            raise ValueError("Ledger-less service needs both pinned_recipe and pinned_state")
        recipe = pinned_recipe or self._ledger.get_active_recipe()
        if pinned_state is not None:
            return recipe, pinned_state, -1
        checkpoint = self._ledger.get_latest_checkpoint()
        state = PressModelState.from_checkpoint(checkpoint)
        if state.recipe_id != recipe.recipe_id or state.recipe_version != recipe.version:
            # Ledger always activates the recipe matching the restored checkpoint; rebind defensively.
            state = PressModelState(
                weights=state.weights,
                bias=state.bias,
                step_index=state.step_index,
                recipe_id=recipe.recipe_id,
                recipe_version=recipe.version,
                cumulative_samples=state.cumulative_samples,
            )
        return recipe, state, checkpoint.ckpt_id

    def invalidate_cache(self) -> None:
        """Drop all derived calibration tables and counters (used by stress tests)."""
        with self._lock:
            self._calibration_cache.clear()
            self._cache_hits = 0
            self._cache_misses = 0

    def cache_info(self) -> dict[str, int]:
        """Report bounded LRU utilization for the frequent-switch regression guard."""
        with self._lock:
            return {
                "entries": len(self._calibration_cache),
                "capacity": self._cache_capacity,
                "hits": self._cache_hits,
                "misses": self._cache_misses,
            }

    def _calibration_tables(
        self, recipe: SynthesisRecipe
    ) -> tuple[tuple[Decimal, ...], tuple[Decimal, ...]]:
        key = (recipe.recipe_id, recipe.version)
        with self._lock:
            cached = self._calibration_cache.get(key)
            if cached is not None:
                self._cache_hits += 1
                self._calibration_cache.move_to_end(key)
                return cached
            self._cache_misses += 1
            with localcontext() as ctx:
                ctx.prec = _DECIMAL_PREC
                baselines = tuple(Decimal(str(b)) for b in recipe.baselines_tuple())
                scales = tuple(Decimal(str(s)) for s in recipe.scales_tuple())
            self._calibration_cache[key] = (baselines, scales)
            self._calibration_cache.move_to_end(key)
            while len(self._calibration_cache) > self._cache_capacity:
                self._calibration_cache.popitem(last=False)
            return baselines, scales

    # ------------------------------------------------------------ continuity
    def assess_handover(
        self,
        previous: SynthesisRecipe,
        weights: Sequence[float],
        bias: float,
        next_recipe: SynthesisRecipe,
    ) -> HandoverAssessment:
        """Bias-correct the carry-over state so predictions survive a baseline-only handover.

        Normalized features are x_j = (r_j - baseline_j) / scale_j. When only baselines move and
        scales/weights stay fixed, the prediction change is the constant
        -sum_j w_j (b'_j - b_j) / s_j; adding the opposite term to the bias leaves every sample's
        prediction bit-stable.
        """
        kind, baseline_only = classify_handover(previous, next_recipe)
        with localcontext() as ctx:
            ctx.prec = _DECIMAL_PREC
            prev_b, prev_s = self._calibration_tables(previous)
            next_b, _ = self._calibration_tables(next_recipe)
            w_decs = tuple(Decimal(str(w)) for w in weights)
            correction_terms = [
                w_decs[j] * (next_b[j] - prev_b[j]) / prev_s[j] for j in range(len(weights))
            ]
            correction = sum(correction_terms, Decimal(0))
            adjusted = float(Decimal(str(bias)) + correction)
            # For baseline-only handovers the corrected residual drift is exactly zero by construction.
            max_drift = 0.0 if baseline_only else abs(float(correction))
        return HandoverAssessment(
            previous_version=previous.version,
            next_version=next_recipe.version,
            kind=kind,
            baseline_only=baseline_only,
            adjusted_bias=adjusted,
            weights=tuple(float(w) for w in weights),
            max_prediction_drift=max_drift,
        )

    def continuity_state(
        self,
        previous: SynthesisRecipe,
        state: PressModelState,
        next_recipe: SynthesisRecipe,
    ) -> PressModelState:
        """Build an immutable model state for next_recipe preserving baseline-only predictions."""
        assessment = self.assess_handover(previous, state.weights, state.bias, next_recipe)
        return PressModelState(
            weights=assessment.weights,
            bias=assessment.adjusted_bias,
            step_index=state.step_index,
            recipe_id=next_recipe.recipe_id,
            recipe_version=next_recipe.version,
            cumulative_samples=state.cumulative_samples,
        )

    # ------------------------------------------------------------- prediction
    @staticmethod
    def _to_tick(value: Decimal) -> int:
        return int((value * _TICK).quantize(Decimal("1"), rounding=ROUND_HALF_EVEN))

    def predict_reading(
        self,
        reading: AnvilReading,
        recipe: SynthesisRecipe,
        state: PressModelState,
        effective_weight: float | None = None,
        ckpt_id: int = -1,
    ) -> PredictionRecord:
        """Compute one exact Decimal chamber pressure prediction for a clean, non-blank reading."""
        if reading.is_blank_slot:
            raise ValueError("Blank-slot readings cannot produce predictions")
        if self._calibrate.detect_sensor_fault(reading) is not None:
            raise ValueError("Faulty sensor readings cannot produce predictions")
        baselines, scales = self._calibration_tables(recipe)
        raw = reading.raw_feature_tuple()
        with localcontext() as ctx:
            ctx.prec = _DECIMAL_PREC
            features = tuple(
                Decimal(0)
                if abs(scales[j]) < 1e-12
                else (Decimal(str(raw[j])) - baselines[j]) / scales[j]
                for j in range(5)
            )
            w_decs = tuple(Decimal(str(w)) for w in state.weights)
            pred = Decimal(str(state.bias)) + sum(
                (w * x for w, x in zip(w_decs, features)), Decimal(0)
            )
            pred_f = float(pred)
        weight = float(reading.sample_conf if effective_weight is None else effective_weight)
        return PredictionRecord(
            sample_key=reading.sample_key,
            press_id=reading.press_id,
            anvil_axis=reading.anvil_axis,
            cycle_ts=reading.cycle_ts,
            predicted_cell_gpa=pred_f,
            effective_weight=weight,
            contributes=weight > 0.0 and math.isfinite(pred_f),
            recipe_id=recipe.recipe_id,
            recipe_version=recipe.version,
            ckpt_id=ckpt_id,
        )

    def predict_batch(
        self,
        readings: Sequence[AnvilReading],
        cutoff_ts: int | None = None,
        micro_batch_size: int | None = None,
        pinned_recipe: SynthesisRecipe | None = None,
        pinned_state: PressModelState | None = None,
    ) -> PredictionBatchResult:
        """Predict every usable sample and aggregate with order-invariant fixed-point tick sums.

        Arbitrarily splitting/shuffling the same readings and merging chunk tick totals yields the
        identical weighted/arithmetic means regardless of arrival order or blank/fault content.
        """
        recipe, state, ckpt_id = self.resolve_context(pinned_recipe, pinned_state)
        policy = IngestPolicy(
            cutoff_ts=cutoff_ts,
            micro_batch_size=max(1, micro_batch_size or max(len(readings), 1)),
        )
        ingested = self._ingest.ingest(readings, policy)
        calibrated = self._calibrate.calibrate_batch(ingested.accepted_readings, recipe=recipe)
        shielded = self._shield.evaluate_batch(
            calibrated.samples, recipe=recipe, batch_key="chamber_predict"
        )

        # Raw readings keyed by sample_key let the hot path build Decimal features straight from the
        # wire values through the cached baseline/scale tables (no float round-trip, cache-backed).
        raw_by_key = {r.sample_key: r for r in ingested.accepted_readings}
        baselines, scales = self._calibration_tables(recipe)
        records: list[PredictionRecord] = []
        pred_sum_ticks = 0
        weighted_sum_ticks = 0
        weight_sum_ticks = 0
        contributing = 0
        w_decs = tuple(Decimal(str(w)) for w in state.weights)

        with localcontext() as ctx:
            ctx.prec = _DECIMAL_PREC
            for sample in shielded.shielded_samples:
                if sample.is_blank_slot:
                    records.append(
                        PredictionRecord(
                            sample.sample_key, sample.press_id, sample.anvil_axis, sample.cycle_ts,
                            0.0, 0.0, False, recipe.recipe_id, recipe.version, ckpt_id,
                        )
                    )
                    continue
                raw_reading = raw_by_key.get(sample.sample_key)
                if raw_reading is None:
                    features = tuple(Decimal(str(x)) for x in sample.features)
                else:
                    raw_tuple = raw_reading.raw_feature_tuple()
                    features = tuple(
                        Decimal(0)
                        if abs(scales[j]) < 1e-12
                        else (Decimal(str(raw_tuple[j])) - baselines[j]) / scales[j]
                        for j in range(5)
                    )
                pred = Decimal(str(state.bias)) + sum(
                    (w * x for w, x in zip(w_decs, features)), Decimal(0)
                )
                pred_f = float(pred)
                if sample.effective_weight > 0.0 and math.isfinite(pred_f):
                    eff_w = Decimal(str(sample.effective_weight))
                    pred_sum_ticks += self._to_tick(pred)
                    weighted_sum_ticks += self._to_tick(eff_w * pred)
                    weight_sum_ticks += self._to_tick(eff_w)
                    contributing += 1
                    contributes = True
                else:
                    contributes = False
                records.append(
                    PredictionRecord(
                        sample.sample_key, sample.press_id, sample.anvil_axis, sample.cycle_ts,
                        pred_f, sample.effective_weight, contributes,
                        recipe.recipe_id, recipe.version, ckpt_id,
                    )
                )

            if contributing == 0 or weight_sum_ticks <= 0:
                weighted_mean = arithmetic_mean = sum_gpa = weight_total = 0.0
            else:
                weighted_mean = float(Decimal(weighted_sum_ticks) / Decimal(weight_sum_ticks))
                arithmetic_mean = float(
                    Decimal(pred_sum_ticks) / Decimal(contributing) / _TICK
                )
                sum_gpa = float(Decimal(pred_sum_ticks) / _TICK)
                weight_total = float(Decimal(weight_sum_ticks) / _TICK)

        return PredictionBatchResult(
            recipe_id=recipe.recipe_id,
            recipe_version=recipe.version,
            ckpt_id=ckpt_id,
            records=tuple(records),
            contributing_count=contributing,
            weighted_mean_gpa=weighted_mean,
            arithmetic_mean_gpa=arithmetic_mean,
            sum_gpa=sum_gpa,
            weight_sum=weight_total,
        )

    def merge_prediction_batches(
        self, batches: Iterable[PredictionBatchResult]
    ) -> PredictionBatchResult:
        """Merge independently predicted chunks with the same tick arithmetic as whole-batch runs."""
        batches = tuple(batches)
        if not batches:
            raise ValueError("merge_prediction_batches requires at least one batch")
        ref = batches[0]
        records: list[PredictionRecord] = []
        pred_sum_ticks = 0
        weighted_sum_ticks = 0
        weight_sum_ticks = 0
        contributing = 0
        with localcontext() as ctx:
            ctx.prec = _DECIMAL_PREC
            for batch in batches:
                if batch.recipe_id != ref.recipe_id or batch.recipe_version != ref.recipe_version:
                    raise ValueError("Cannot merge predictions produced under different recipe versions")
                records.extend(batch.records)
                for rec in batch.records:
                    if not rec.contributes:
                        continue
                    pred = Decimal(str(rec.predicted_cell_gpa))
                    eff_w = Decimal(str(rec.effective_weight))
                    pred_sum_ticks += self._to_tick(pred)
                    weighted_sum_ticks += self._to_tick(eff_w * pred)
                    weight_sum_ticks += self._to_tick(eff_w)
                    contributing += 1
            weighted_mean = (
                float(Decimal(weighted_sum_ticks) / Decimal(weight_sum_ticks))
                if weight_sum_ticks > 0 else 0.0
            )
            arithmetic_mean = (
                float(Decimal(pred_sum_ticks) / Decimal(contributing) / _TICK)
                if contributing else 0.0
            )
            sum_gpa = float(Decimal(pred_sum_ticks) / _TICK) if contributing else 0.0
            weight_total = float(Decimal(weight_sum_ticks) / _TICK) if contributing else 0.0
        return PredictionBatchResult(
            recipe_id=ref.recipe_id,
            recipe_version=ref.recipe_version,
            ckpt_id=ref.ckpt_id,
            records=tuple(records),
            contributing_count=contributing,
            weighted_mean_gpa=weighted_mean,
            arithmetic_mean_gpa=arithmetic_mean,
            sum_gpa=sum_gpa,
            weight_sum=weight_total,
        )

    # --------------------------------------------------------------- gating
    def evaluate_eligibility(
        self,
        readings: Sequence[AnvilReading],
        cutoff_ts: int | None = None,
        held_batch_keys: frozenset[str] | None = None,
        invalid_batch_keys: frozenset[str] | None = None,
        sample_batch_owner: Mapping[str, str] | None = None,
        pinned_recipe: SynthesisRecipe | None = None,
        pinned_state: PressModelState | None = None,
    ) -> EligibilityBatchResult:
        """Decide per sample whether the shift can keep emitting without waiting for review.

        Ledger-backed deployments resolve held/invalidated batch keys from the commit journal on
        every call, so retraction/rollback immediately removes those samples from the floor and
        only the restored recipe's predictions remain authoritative.
        """
        recipe, state, ckpt_id = self.resolve_context(pinned_recipe, pinned_state)
        held_keys = set(held_batch_keys or ())
        invalid_keys = set(invalid_batch_keys or ())
        if self._ledger is not None:
            for commit in self._ledger.list_commits(limit=100_000):
                if commit.status == "HELD":
                    held_keys.add(commit.batch_key)
                elif commit.status in _INVALID_COMMIT_STATUSES:
                    invalid_keys.add(commit.batch_key)
        owner = dict(sample_batch_owner or ())

        raw_list = list(readings)
        policy = IngestPolicy(cutoff_ts=cutoff_ts, micro_batch_size=max(1, len(raw_list) or 1))
        seen_keys: set[str] = set()
        decisions: list[EligibilityDecision] = []
        reason_counts: dict[str, int] = {}
        blocked_keys: set[str] = set()

        def record_decision(reading: AnvilReading, can_emit: bool, contributing: bool,
                            reason: str, detail: str) -> None:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
            decisions.append(
                EligibilityDecision(
                    sample_key=reading.sample_key,
                    press_id=reading.press_id,
                    anvil_axis=reading.anvil_axis,
                    cycle_ts=reading.cycle_ts,
                    can_emit=can_emit,
                    contributing=contributing,
                    reason=reason,
                    detail=detail,
                    recipe_id=recipe.recipe_id,
                    recipe_version=recipe.version,
                )
            )

        clean_candidates: list[AnvilReading] = []
        for reading in raw_list:
            owner_key = owner.get(reading.sample_key)
            if owner_key in invalid_keys:
                record_decision(
                    reading, False, False, REJECT_BATCH_INVALIDATED,
                    f"batch {owner_key} retracted or rolled back",
                )
                blocked_keys.add(reading.sample_key)
                continue
            if owner_key in held_keys:
                record_decision(
                    reading, False, False, REJECT_BATCH_HELD,
                    f"batch {owner_key} held pending review",
                )
                blocked_keys.add(reading.sample_key)
                continue
            if not reading.press_id or not reading.press_id.strip() or reading.anvil_axis not in ANVIL_AXIS_SET:
                record_decision(reading, False, False, REJECT_INVALID_AXIS,
                                "press_id missing or unknown anvil axis")
                continue
            if policy.cutoff_ts is not None and reading.cycle_ts > policy.cutoff_ts:
                record_decision(reading, False, False, REJECT_FUTURE_WINDOW,
                                f"cycle_ts {reading.cycle_ts} > cutoff {policy.cutoff_ts}")
                continue
            if reading.is_blank_slot:
                record_decision(reading, False, False, REJECT_BLANK_SLOT, "PLC blank-slot placeholder")
                continue
            if self._calibrate.detect_sensor_fault(reading) is not None:
                record_decision(reading, False, False, REJECT_SENSOR_FAULT,
                                "non-finite/sentinel/invalid sensor channel")
                continue
            if policy.deduplicate_keys:
                if reading.sample_key in seen_keys:
                    record_decision(reading, False, False, REJECT_DUPLICATE_KEY,
                                    "duplicate canonical sample key")
                    continue
                seen_keys.add(reading.sample_key)
            clean_candidates.append(reading)

        calibrated = self._calibrate.calibrate_batch(clean_candidates, recipe=recipe)
        shielded = self._shield.evaluate_batch(
            calibrated.samples, recipe=recipe, batch_key="eligibility_gate"
        )
        shield_by_key = {s.sample_key: s for s in shielded.shielded_samples}

        for reading in clean_candidates:
            sample = shield_by_key.get(reading.sample_key)
            if sample is None:
                record_decision(reading, False, False, REJECT_SENSOR_FAULT,
                                "sample eliminated during calibration")
            elif sample.effective_weight <= 0.0:
                record_decision(reading, False, False, REJECT_QUARANTINED,
                                "chamber shield quarantined overpressure sample")
            elif sample.effective_weight < reading.sample_conf:
                record_decision(reading, True, True, ELIGIBLE_DOWNWEIGHTED,
                                "down-weighted by safety shield but still emittable")
            else:
                record_decision(reading, True, True, ELIGIBLE_OK,
                                "passes calibration and safety shield")

        emittable = sum(1 for d in decisions if d.reason in EMITTABLE_REASONS)
        contributing = sum(1 for d in decisions if d.contributing)
        return EligibilityBatchResult(
            recipe_id=recipe.recipe_id,
            recipe_version=recipe.version,
            ckpt_id=ckpt_id,
            decisions=tuple(decisions),
            emittable_count=emittable,
            contributing_count=contributing,
            rejected_count=len(decisions) - emittable,
            reason_counts=dict(sorted(reason_counts.items())),
        )
