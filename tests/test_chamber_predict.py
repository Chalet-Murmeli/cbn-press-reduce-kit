"""Unit tests for version-pinned prediction, handover continuity, parity, and emit gating."""

from __future__ import annotations

import math
import unittest
from dataclasses import replace

from cbn_press_reduce.anvil_fuzz import AnvilFuzzService, SyntheticChamberConfig
from cbn_press_reduce.anvil_ingest.service import AnvilIngestService
from cbn_press_reduce.chamber_predict import (
    ChamberPredictService,
    ELIGIBLE_DOWNWEIGHTED,
    ELIGIBLE_OK,
    HANDOVER_BASELINE_ONLY,
    HANDOVER_FULL_REVISION,
    REJECT_BATCH_HELD,
    REJECT_BATCH_INVALIDATED,
    REJECT_BLANK_SLOT,
    REJECT_FUTURE_WINDOW,
    REJECT_QUARANTINED,
    REJECT_SENSOR_FAULT,
    classify_handover,
)
from cbn_press_reduce.cycle_ledger import CycleLedgerService, SynthesisRecipe
from cbn_press_reduce.press_accum.contracts import PressModelState


class TestHandoverContinuity(unittest.TestCase):
    """Same raw sample must keep an identical prediction across a baseline-only handover."""

    def setUp(self) -> None:
        self.ledger = CycleLedgerService(":memory:")
        self.predictor = ChamberPredictService(ledger=self.ledger)
        self.fuzz = AnvilFuzzService()
        self.readings = self.fuzz.generate_synthetic_readings(
            SyntheticChamberConfig(sample_count=36, seed=7701, overpressure_ratio=0.05)
        )

    def tearDown(self) -> None:
        self.ledger.close()

    def test_classifier_distinguishes_baseline_only_from_full_revision(self) -> None:
        v1 = self.ledger.get_active_recipe()
        v2 = replace(v1, version=2, baseline_oil_mpa=81.0, baseline_temp_k=1670.0)
        self.assertEqual(classify_handover(v1, v2), (HANDOVER_BASELINE_ONLY, True))
        v3 = replace(v1, version=3, scale_oil_mpa=9.0)
        self.assertEqual(classify_handover(v1, v3), (HANDOVER_FULL_REVISION, False))
        v4 = replace(v1, version=4, base_lr=0.05, overpressure_delta_mpa=12.0)
        self.assertEqual(classify_handover(v1, v4), (HANDOVER_FULL_REVISION, False))

    def test_baseline_only_publish_keeps_predictions_bit_stable(self) -> None:
        v1 = self.ledger.get_active_recipe()
        state1 = PressModelState.from_checkpoint(self.ledger.get_latest_checkpoint())
        before = self.predictor.predict_batch(
            self.readings, pinned_recipe=v1, pinned_state=state1
        )
        v2 = self.ledger.publish_recipe(
            v1.version, {"baseline_oil_mpa": 81.25, "baseline_temp_k": 1672.5}
        )
        state2 = PressModelState.from_checkpoint(self.ledger.get_latest_checkpoint())
        # Weights are carried verbatim; only the bias absorbs the origin shift.
        self.assertEqual(state2.weights, state1.weights)
        self.assertNotEqual(state2.bias, state1.bias)
        after = self.predictor.predict_batch(
            self.readings, pinned_recipe=v2, pinned_state=state2
        )
        before_map = {r.sample_key: r.predicted_cell_gpa for r in before.records if r.contributes}
        after_map = {r.sample_key: r.predicted_cell_gpa for r in after.records if r.contributes}
        self.assertEqual(set(before_map), set(after_map))
        drift = max(abs(before_map[k] - after_map[k]) for k in before_map)
        self.assertLessEqual(drift, 1e-12)
        # The safety arbitration anchor stays fixed so verdicts do not move either.
        self.assertEqual(v2.shield_reference_oil_mpa, v1.baseline_oil_mpa)

    def test_full_revision_is_allowed_to_move_predictions(self) -> None:
        v1 = self.ledger.get_active_recipe()
        state1 = PressModelState.from_checkpoint(self.ledger.get_latest_checkpoint())
        before = self.predictor.predict_batch(
            self.readings, pinned_recipe=v1, pinned_state=state1
        )
        v3 = self.ledger.publish_recipe(v1.version, {"scale_oil_mpa": 9.5})
        state3 = PressModelState.from_checkpoint(self.ledger.get_latest_checkpoint())
        after = self.predictor.predict_batch(
            self.readings, pinned_recipe=v3, pinned_state=state3
        )
        before_map = {r.sample_key: r.predicted_cell_gpa for r in before.records if r.contributes}
        after_map = {r.sample_key: r.predicted_cell_gpa for r in after.records if r.contributes}
        self.assertTrue(any(abs(before_map[k] - after_map[k]) > 1e-9 for k in before_map))

    def test_assess_handover_reports_zero_drift_for_baseline_only_change(self) -> None:
        v1 = self.ledger.get_active_recipe()
        state1 = PressModelState.from_checkpoint(self.ledger.get_latest_checkpoint())
        v2 = replace(v1, version=2, baseline_oil_mpa=75.0)
        assessment = self.predictor.assess_handover(
            v1, state1.weights, state1.bias, v2
        )
        self.assertTrue(assessment.baseline_only)
        self.assertEqual(assessment.max_prediction_drift, 0.0)
        carried = self.predictor.continuity_state(v1, state1, v2)
        direct = self.predictor.predict_batch(
            self.readings, pinned_recipe=v1, pinned_state=state1
        )
        carried_pred = self.predictor.predict_batch(
            self.readings, pinned_recipe=v2, pinned_state=carried
        )
        d_map = {r.sample_key: r.predicted_cell_gpa for r in direct.records if r.contributes}
        c_map = {r.sample_key: r.predicted_cell_gpa for r in carried_pred.records if r.contributes}
        self.assertTrue(all(abs(d_map[k] - c_map[k]) <= 1e-12 for k in d_map))


class TestPredictionParity(unittest.TestCase):
    """Shuffled and split-batch predictions must equal the whole-batch reference at large offsets."""

    def setUp(self) -> None:
        self.predictor = ChamberPredictService()
        self.fuzz = AnvilFuzzService()
        self.recipe = SynthesisRecipe(recipe_id="cbn-std-6x", version=1, active=True)
        self.state = PressModelState(
            (0.42, 0.18, 0.25, -0.14, 0.09), 5.20, 0, "cbn-std-6x", 1, 0
        )

    def test_shuffled_split_and_merged_batches_match_full_batch_at_1e9_offset(self) -> None:
        import random

        readings = self.fuzz.generate_synthetic_readings(
            SyntheticChamberConfig(
                sample_count=96, seed=7802, blank_ratio=0.12, fault_ratio=0.1,
                overpressure_ratio=0.08, temp_offset_k=1.0e9,
            )
        )
        full = self.predictor.predict_batch(
            readings, pinned_recipe=self.recipe, pinned_state=self.state
        )
        shuffled = list(readings)
        random.Random(7802 + 17).shuffle(shuffled)
        shuffled_result = self.predictor.predict_batch(
            shuffled, pinned_recipe=self.recipe, pinned_state=self.state
        )
        chunks = [
            self.predictor.predict_batch(
                readings[start:start + 7], pinned_recipe=self.recipe, pinned_state=self.state
            )
            for start in range(0, len(readings), 7)
        ]
        merged = self.predictor.merge_prediction_batches(chunks)
        self.assertEqual(full.contributing_count, shuffled_result.contributing_count)
        self.assertEqual(full.contributing_count, merged.contributing_count)
        self.assertAlmostEqual(full.weighted_mean_gpa, shuffled_result.weighted_mean_gpa, places=12)
        self.assertAlmostEqual(full.weighted_mean_gpa, merged.weighted_mean_gpa, places=12)
        self.assertAlmostEqual(full.arithmetic_mean_gpa, merged.arithmetic_mean_gpa, places=12)
        self.assertAlmostEqual(full.sum_gpa, merged.sum_gpa, places=9)
        self.assertTrue(all(math.isfinite(r.predicted_cell_gpa) for r in full.records))

    def test_merge_rejects_mixed_recipe_versions(self) -> None:
        readings = self.fuzz.generate_synthetic_readings(
            SyntheticChamberConfig(sample_count=12, seed=7803)
        )
        b1 = self.predictor.predict_batch(
            readings[:6], pinned_recipe=self.recipe, pinned_state=self.state
        )
        other_recipe = replace(self.recipe, version=9)
        b2 = self.predictor.predict_batch(
            readings[6:], pinned_recipe=other_recipe, pinned_state=self.state
        )
        with self.assertRaises(ValueError):
            self.predictor.merge_prediction_batches([b1, b2])


class TestEligibilityGate(unittest.TestCase):
    """The floor gate must identify which samples keep emitting without waiting on review."""

    def setUp(self) -> None:
        self.ledger = CycleLedgerService(":memory:")
        self.predictor = ChamberPredictService(ledger=self.ledger)
        self.fuzz = AnvilFuzzService()

    def tearDown(self) -> None:
        self.ledger.close()

    def test_gate_classifies_blank_fault_overpressure_and_clean_samples(self) -> None:
        readings = self.fuzz.generate_synthetic_readings(
            SyntheticChamberConfig(
                sample_count=48, seed=7901, blank_ratio=0.12, fault_ratio=0.2,
                overpressure_ratio=0.25,
            )
        )
        result = self.predictor.evaluate_eligibility(readings)
        counts = result.reason_counts
        self.assertGreater(counts.get(REJECT_BLANK_SLOT, 0), 0)
        self.assertGreater(counts.get(REJECT_SENSOR_FAULT, 0), 0)
        self.assertGreater(counts.get(REJECT_QUARANTINED, 0), 0)
        self.assertIn(ELIGIBLE_OK, counts)
        self.assertEqual(
            result.emittable_count,
            counts.get(ELIGIBLE_OK, 0) + counts.get(ELIGIBLE_DOWNWEIGHTED, 0),
        )
        self.assertEqual(result.rejected_count + result.emittable_count, len(result.decisions))
        self.assertTrue(all(d.can_emit for d in result.decisions if d.reason in (ELIGIBLE_OK, ELIGIBLE_DOWNWEIGHTED)))

    def test_future_window_and_cutoff_rejection(self) -> None:
        readings = self.fuzz.generate_synthetic_readings(
            SyntheticChamberConfig(sample_count=24, seed=7902, future_ratio=0.3)
        )
        cutoff = SyntheticChamberConfig().base_ts + 3600
        result = self.predictor.evaluate_eligibility(readings, cutoff_ts=cutoff)
        self.assertGreater(result.reason_counts.get(REJECT_FUTURE_WINDOW, 0), 0)

    def test_held_and_invalidated_batch_owners_are_blocked(self) -> None:
        readings = self.fuzz.generate_synthetic_readings(
            SyntheticChamberConfig(sample_count=20, seed=7903)
        )
        owner = {r.sample_key: "floor-batch" for r in readings}
        held = self.predictor.evaluate_eligibility(
            readings, held_batch_keys=frozenset({"floor-batch"}), sample_batch_owner=owner
        )
        self.assertEqual(held.reason_counts.get(REJECT_BATCH_HELD), len(readings))
        self.assertEqual(held.emittable_count, 0)
        invalidated = self.predictor.evaluate_eligibility(
            readings, invalid_batch_keys=frozenset({"floor-batch"}), sample_batch_owner=owner
        )
        self.assertEqual(invalidated.reason_counts.get(REJECT_BATCH_INVALIDATED), len(readings))
        self.assertEqual(invalidated.emittable_count, 0)

    def test_ledger_state_drives_gate_after_retraction_and_rollback(self) -> None:
        readings = self.fuzz.generate_synthetic_readings(
            SyntheticChamberConfig(sample_count=24, seed=7904)
        )
        owner = {r.sample_key: "rollback-batch" for r in readings}
        self.ledger.commit_batch(
            batch_key="rollback-batch",
            recipe_id="cbn-std-6x", recipe_version=1, step_index=1,
            weights=(0.43, 0.19, 0.24, -0.13, 0.08), bias=5.19, sample_count=24,
            active_count=24, blank_count=0, future_excluded=0, max_deviation=0.0,
        )
        # While COMMITTED, the same samples remain emittable.
        ok = self.predictor.evaluate_eligibility(readings, sample_batch_owner=owner)
        self.assertGreater(ok.emittable_count, 0)
        self.ledger.retract_late_shard("rollback-batch", reason="test_retraction")
        blocked = self.predictor.evaluate_eligibility(readings, sample_batch_owner=owner)
        self.assertEqual(blocked.reason_counts.get(REJECT_BATCH_INVALIDATED), len(readings))
        self.assertEqual(blocked.recipe_version, self.ledger.get_active_recipe().version)


class TestPredictionCache(unittest.TestCase):
    """LRU bounds keep frequent recipe switching latency and peak memory under control."""

    def test_cache_is_bounded_and_serves_hits(self) -> None:
        predictor = ChamberPredictService(cache_capacity=3)
        recipe = SynthesisRecipe(recipe_id="cbn-std-6x", version=1, active=True)
        state = PressModelState((0.42, 0.18, 0.25, -0.14, 0.09), 5.20, 0, "cbn-std-6x", 1, 0)
        fuzz = AnvilFuzzService()
        readings = fuzz.generate_synthetic_readings(SyntheticChamberConfig(sample_count=6, seed=8001))
        for version in range(1, 8):
            pinned = replace(recipe, version=version, baseline_oil_mpa=78.0 + version)
            predictor.predict_batch(readings, pinned_recipe=pinned, pinned_state=state)
        info = predictor.cache_info()
        self.assertLessEqual(info["entries"], 3)
        self.assertGreater(info["misses"], 0)
        # Re-requesting the newest version hits the cache.
        newest = replace(recipe, version=7, baseline_oil_mpa=85.0)
        hits_before = info["hits"]
        predictor.predict_batch(readings, pinned_recipe=newest, pinned_state=state)
        self.assertGreater(predictor.cache_info()["hits"], hits_before)

    def test_ingest_dedup_and_axis_validation_paths_remain_available(self) -> None:
        ingest = AnvilIngestService()
        self.assertTrue(ingest.validate_axis("X+"))
        self.assertFalse(ingest.validate_axis("Q?"))


if __name__ == "__main__":
    unittest.main()
