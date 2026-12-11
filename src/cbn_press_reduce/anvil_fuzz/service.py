"""Five-way parity fuzzer, fault replay harness, and bounded-memory tracemalloc bench."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from cbn_press_reduce.anvil_fuzz.contracts import (
    DirtySwitchReplayReport,
    FiveWayParityReport,
    FrequentSwitchStressReport,
    MemoryBenchReport,
    SyntheticChamberConfig,
)
from cbn_press_reduce.anvil_ingest.contracts import ANVIL_AXES, AnvilReading, IngestPolicy
from cbn_press_reduce.anvil_ingest.service import AnvilIngestService
from cbn_press_reduce.cell_calibrate.service import CellCalibrateService
from cbn_press_reduce.chamber_predict.service import ChamberPredictService
from cbn_press_reduce.chamber_shield.service import ChamberShieldService
from cbn_press_reduce.cycle_ledger.contracts import (
    InvalidatedBatchError,
    OptimisticLockError,
    RecipeMismatchError,
    SynthesisRecipe,
)
from cbn_press_reduce.cycle_ledger.service import CycleLedgerService
from cbn_press_reduce.hex_merge.service import HexMergeService
from cbn_press_reduce.press_accum.contracts import PressModelState
from cbn_press_reduce.press_accum.service import PressAccumService
from cbn_press_reduce.press_verify.service import PressVerifyService


class AnvilFuzzService:
    """Provides deterministic synthetic data, 5-way parity checks, fault replay, and benching."""

    def __init__(self) -> None:
        self._ingest = AnvilIngestService()
        self._shield = ChamberShieldService()
        self._merger = HexMergeService()
        self._accum = PressAccumService(merger=self._merger)

    def generate_synthetic_readings(self, config: SyntheticChamberConfig | None = None) -> list[AnvilReading]:
        """Generate realistic deterministic six-anvil cubic press synthesis chamber readings."""
        cfg = config or SyntheticChamberConfig()
        rng = random.Random(cfg.seed)
        readings: list[AnvilReading] = []

        for idx in range(cfg.sample_count):
            press_id = f"CBN-P{(idx % max(cfg.press_count, 1)) + 1:02d}"
            axis = ANVIL_AXES[idx % len(ANVIL_AXES)]
            cycle_ts = cfg.base_ts + (idx // 6) * 60

            if rng.random() < cfg.blank_ratio:
                readings.append(
                    AnvilReading(press_id, axis, 9.9e6, -4.2e5, -999.0, 8.8e4, 7.7e4, 999.0, 1.0, True, cycle_ts, idx)
                )
                continue

            if rng.random() < cfg.future_ratio:
                cycle_ts = cfg.base_ts + 86_400 + idx

            oil = 118.0 + rng.uniform(2.0, 14.0) if rng.random() < cfg.overpressure_ratio else 78.0 + rng.uniform(-9.5, 9.5)
            power = 8.2 + rng.uniform(-2.1, 2.4)
            temp = 1650.0 + cfg.temp_offset_k + rng.uniform(-85.0, 95.0)
            seal = 2.8 + rng.uniform(-0.6, 0.7)
            hold = 18.0 + rng.uniform(-6.0, 8.0)
            if rng.random() < cfg.fault_ratio:
                temp = -999.0 if (idx % 2 == 0) else float("nan")

            clean_t = temp if math.isfinite(temp) else (1650.0 + cfg.temp_offset_k)
            true_gpa = (
                5.15 + 0.048 * (oil - 78.0) + 0.095 * (power - 8.2)
                + 0.0014 * (clean_t - (1650.0 + cfg.temp_offset_k))
                - 0.12 * (seal - 2.8) + 0.008 * (hold - 18.0) + rng.uniform(-0.03, 0.03)
            )
            readings.append(
                AnvilReading(
                    press_id, axis, round(oil, 4), round(power, 4),
                    temp if not math.isfinite(temp) else round(temp, 4),
                    round(seal, 4), round(hold, 4), round(max(true_gpa, 3.6), 5),
                    round(rng.uniform(0.55, 1.0), 4), False, cycle_ts, idx,
                )
            )
        return readings

    def _run_mode_step(
        self, readings: Sequence[AnvilReading], recipe: SynthesisRecipe,
        initial_state: PressModelState, micro_batch_size: int | None,
    ) -> tuple[PressModelState, float, int]:
        cal_svc = CellCalibrateService()
        ing = self._ingest.ingest(readings, IngestPolicy(micro_batch_size=micro_batch_size or max(len(readings), 1)))
        cal = cal_svc.calibrate_batch(ing.accepted_readings, recipe=recipe)
        shd = self._shield.evaluate_batch(cal.samples, recipe=recipe, batch_key="parity")
        merged = self._merger.reduce_samples(
            shd.shielded_samples, initial_state.weights, initial_state.bias, micro_batch_size=micro_batch_size
        )
        step = self._accum.apply_merged_gradient(initial_state, merged, recipe)
        return step.next_state, merged.mean_loss, merged.active_count

    def run_five_way_parity(
        self, sample_count: int = 96, seed: int = 1103, micro_batch_size: int = 7, tolerance: float = 1e-12
    ) -> FiveWayParityReport:
        """Verify exact equivalence across single, micro, full, shuffled, and blank-masked modes."""
        base = self.generate_synthetic_readings(
            SyntheticChamberConfig(sample_count=sample_count, seed=seed, overpressure_ratio=0.08)
        )
        recipe = SynthesisRecipe(recipe_id="cbn-std-6x", version=1, active=True)
        init_state = PressModelState((0.42, 0.18, 0.25, -0.14, 0.09), 5.20, 0, recipe.recipe_id, recipe.version, 0)

        shuffled = list(base)
        random.Random(seed + 77).shuffle(shuffled)
        blank_padded: list[AnvilReading] = []
        for idx, item in enumerate(base):
            blank_padded.append(item)
            if idx % 3 == 0:
                blank_padded.append(
                    AnvilReading(item.press_id, item.anvil_axis, 1.23e7, -9.87e6, float("nan"), 5.55e5, 9.99e5, -888.0, 1.0, True, item.cycle_ts, 100_000 + idx)
                )

        modes = {
            "single": self._run_mode_step(base, recipe, init_state, 1),
            "micro": self._run_mode_step(base, recipe, init_state, micro_batch_size),
            "full": self._run_mode_step(base, recipe, init_state, None),
            "shuffled": self._run_mode_step(shuffled, recipe, init_state, micro_batch_size),
            "blank_masked": self._run_mode_step(blank_padded, recipe, init_state, micro_batch_size),
        }
        ref_state, ref_loss, ref_active = modes["full"]
        max_w = max_b = max_l = 0.0
        mode_losses: dict[str, float] = {}
        for name, (state, loss, active) in modes.items():
            mode_losses[name] = loss
            if active != ref_active:
                max_w = float("inf")
            max_w = max(max_w, max(abs(a - b) for a, b in zip(state.weights, ref_state.weights)))
            max_b = max(max_b, abs(state.bias - ref_state.bias))
            max_l = max(max_l, abs(loss - ref_loss))

        overall = max(max_w, max_b, max_l)
        return FiveWayParityReport(
            sample_count, ref_active, micro_batch_size, max_w, max_b, max_l, overall,
            overall <= tolerance, mode_losses, ref_state.weights, ref_state.bias,
        )

    def run_fault_replay(self) -> DirtySwitchReplayReport:
        """Replay recipe race, stale commit, retraction, rollback, handover continuity, and faults."""
        ledger = CycleLedgerService(":memory:")
        try:
            verify = PressVerifyService(ledger=ledger)
            predictor = verify.predictor
            recipe_v1 = ledger.get_active_recipe()
            ckpt_init = ledger.get_latest_checkpoint()
            b1_data = self.generate_synthetic_readings(SyntheticChamberConfig(sample_count=36, seed=2101))
            res_b1 = verify.run_synthesis_batch(b1_data, batch_key="replay-b1", micro_batch_size=6)
            ckpt_b1 = ledger.get_latest_checkpoint()

            # Baseline-only handover: same raw readings must keep bit-stable chamber predictions.
            handover_readings = self.generate_synthetic_readings(
                SyntheticChamberConfig(sample_count=24, seed=2211)
            )
            pred_before = predictor.predict_batch(handover_readings, pinned_recipe=recipe_v1,
                                                   pinned_state=PressModelState.from_checkpoint(ckpt_b1))
            recipe_v2 = ledger.publish_recipe(1, {"baseline_oil_mpa": 80.5, "baseline_temp_k": 1668.0,
                                                  "notes": "v2_baseline_shift"})
            ckpt_v2 = ledger.get_latest_checkpoint()
            pred_after = predictor.predict_batch(
                handover_readings,
                pinned_recipe=recipe_v2,
                pinned_state=PressModelState.from_checkpoint(ckpt_v2),
            )
            before_map = {r.sample_key: r.predicted_cell_gpa for r in pred_before.records if r.contributes}
            after_map = {r.sample_key: r.predicted_cell_gpa for r in pred_after.records if r.contributes}
            baseline_drift = max(
                (abs(before_map[k] - after_map.get(k, float("nan"))) for k in before_map),
                default=float("inf"),
            )
            baseline_handover_stable = set(before_map) == set(after_map) and baseline_drift <= 1e-12

            # A full feature-space revision (scales move) is allowed to change predictions.
            recipe_v3 = ledger.publish_recipe(2, {"scale_oil_mpa": 9.5, "base_lr": 0.06})
            ckpt_v3 = ledger.get_latest_checkpoint()
            pred_v3 = predictor.predict_batch(
                handover_readings,
                pinned_recipe=recipe_v3,
                pinned_state=PressModelState.from_checkpoint(ckpt_v3),
            )
            v3_map = {r.sample_key: r.predicted_cell_gpa for r in pred_v3.records if r.contributes}
            full_revision_changes = any(
                abs(after_map[k] - v3_map.get(k, after_map[k])) > 1e-9 for k in after_map
            )

            opt_lock_rejected = False
            try:
                ledger.publish_recipe(2, {"base_lr": 0.05})
            except OptimisticLockError:
                opt_lock_rejected = True

            stale_rejected = False
            try:
                verify.run_synthesis_batch(b1_data, batch_key="replay-stale-v1", micro_batch_size=6, pinned_recipe=recipe_v1)
            except RecipeMismatchError:
                stale_rejected = True

            b2_data = self.generate_synthetic_readings(SyntheticChamberConfig(sample_count=30, seed=2102))
            verify.run_synthesis_batch(b2_data, batch_key="replay-b2", micro_batch_size=5)
            restored_retract = ledger.retract_late_shard("replay-b2", reason="late_anomalous_press_shard")
            retraction_exact = (
                restored_retract.weights == ckpt_v3.weights
                and restored_retract.bias == ckpt_v3.bias
                and restored_retract.recipe_version == recipe_v3.version
            )

            # Replaying an invalidated batch_key must be rejected, never silently honored.
            invalidated_replay_rejected = False
            try:
                verify.run_synthesis_batch(b2_data, batch_key="replay-b2", micro_batch_size=5)
            except InvalidatedBatchError:
                invalidated_replay_rejected = True

            restored_init = ledger.rollback_to_checkpoint(ckpt_init.ckpt_id, reason="full_rollback_verification")
            rollback_exact = (
                restored_init.weights == ckpt_init.weights
                and restored_init.bias == ckpt_init.bias
                and restored_init.recipe_version == ckpt_init.recipe_version
            )

            # After rollback, predictions and the checklist must resolve to the restored recipe only.
            active_recipe = ledger.get_active_recipe()
            latest_ckpt = ledger.get_latest_checkpoint()
            post_rollback = predictor.predict_batch(handover_readings)
            valid_commits = ledger.list_valid_commits(limit=100)
            post_rollback_ok = (
                post_rollback.recipe_version == active_recipe.version == ckpt_init.recipe_version
                and post_rollback.ckpt_id == latest_ckpt.ckpt_id == ckpt_init.ckpt_id
                and all(c.status in ("COMMITTED", "HELD") for c in valid_commits)
                and {c.batch_key for c in valid_commits}.isdisjoint({"replay-b2"})
            )

            cal_svc = CellCalibrateService(ledger=ledger)
            extreme = self.generate_synthetic_readings(
                SyntheticChamberConfig(sample_count=24, seed=2103, temp_offset_k=1.0e9, fault_ratio=0.25)
            )
            temp_stat = next(s for s in cal_svc.compute_shift_invariant_stats(extreme) if s.channel_name == "cavity_temp_k")
            extreme_ok = math.isfinite(temp_stat.variance) and temp_stat.variance > 0.0
            cal_res = cal_svc.calibrate_batch(extreme, recipe=recipe_v1)
            fault_isolated = len(cal_res.faults) > 0 and all(all(math.isfinite(x) for x in s.features) for s in cal_res.samples)
            all_ok = all([
                opt_lock_rejected, stale_rejected, retraction_exact, rollback_exact,
                extreme_ok, fault_isolated, baseline_handover_stable, full_revision_changes,
                invalidated_replay_rejected, post_rollback_ok,
            ])
            return DirtySwitchReplayReport(
                opt_lock_rejected, stale_rejected, retraction_exact, rollback_exact, extreme_ok, fault_isolated,
                baseline_handover_stable, full_revision_changes, invalidated_replay_rejected, post_rollback_ok,
                all_ok,
                {
                    "b1_status": res_b1.status,
                    "v2_version": recipe_v2.version,
                    "baseline_handover_max_drift": baseline_drift,
                    "isolated_faults": len(cal_res.faults),
                    "extreme_temp_variance": round(temp_stat.variance, 4),
                    "valid_commit_keys": sorted(c.batch_key for c in valid_commits),
                },
            )
        finally:
            ledger.close()

    def run_memory_bench(self, items: int = 600, batches: int = 30) -> MemoryBenchReport:
        """Benchmark streaming micro-batch throughput and peak memory via tracemalloc."""
        if items <= 0 or batches <= 0:
            raise ValueError("items and batches must be positive integers")
        batch_size = max(1, (items + batches - 1) // batches)
        recipe = SynthesisRecipe(recipe_id="cbn-std-6x", version=1, active=True)
        cal_svc = CellCalibrateService()
        state = PressModelState((0.42, 0.18, 0.25, -0.14, 0.09), 5.20, 0, recipe.recipe_id, recipe.version, 0)

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        else:
            tracemalloc.reset_peak()

        start_t = time.perf_counter()
        processed = 0
        last_loss = 0.0
        for b_idx in range(batches):
            cur_n = min(batch_size, items - processed)
            if cur_n <= 0:
                break
            chunk = self.generate_synthetic_readings(
                SyntheticChamberConfig(sample_count=cur_n, seed=5000 + b_idx, blank_ratio=0.1, overpressure_ratio=0.05)
            )
            ing = self._ingest.ingest(chunk, IngestPolicy(micro_batch_size=cur_n))
            cal = cal_svc.calibrate_batch(ing.accepted_readings, recipe=recipe)
            shd = self._shield.evaluate_batch(cal.samples, recipe=recipe, batch_key=f"bench-{b_idx}")
            merged = self._merger.reduce_samples(shd.shielded_samples, state.weights, state.bias, max(1, cur_n // 2))
            state = self._accum.apply_merged_gradient(state, merged, recipe).next_state
            last_loss = merged.mean_loss
            processed += cur_n

        elapsed_s = max(time.perf_counter() - start_t, 1e-9)
        cur_bytes, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        return MemoryBenchReport(
            processed, batches, batch_size, elapsed_s * 1000.0, processed / elapsed_s,
            cur_bytes / 1024.0, peak_bytes / 1024.0, peak_bytes / float(max(processed, 1)),
            state.step_index, last_loss,
        )

    def run_prediction_parity(
        self,
        sample_count: int = 96,
        seed: int = 3301,
        micro_batch_size: int = 7,
        temp_offset_k: float = 1.0e9,
    ) -> dict[str, object]:
        """Verify shuffled/split-batch chamber predictions equal the whole-batch reference.

        Covers the large-offset reading regime (cavity temperatures around 1e9 K) where naive
        float accumulation would diverge across batching strategies.
        """
        predictor = ChamberPredictService()
        recipe = SynthesisRecipe(recipe_id="cbn-std-6x", version=1, active=True)
        state = PressModelState((0.42, 0.18, 0.25, -0.14, 0.09), 5.20, 0, recipe.recipe_id, recipe.version, 0)
        readings = self.generate_synthetic_readings(
            SyntheticChamberConfig(
                sample_count=sample_count,
                seed=seed,
                blank_ratio=0.1,
                fault_ratio=0.08,
                overpressure_ratio=0.06,
                temp_offset_k=temp_offset_k,
            )
        )
        full = predictor.predict_batch(
            readings, pinned_recipe=recipe, pinned_state=state
        )
        shuffled = list(readings)
        random.Random(seed + 31).shuffle(shuffled)
        shuffled_result = predictor.predict_batch(
            shuffled, pinned_recipe=recipe, pinned_state=state
        )
        chunks = [
            readings[start:start + micro_batch_size]
            for start in range(0, len(readings), micro_batch_size)
        ]
        chunk_batches = [
            predictor.predict_batch(chunk, pinned_recipe=recipe, pinned_state=state)
            for chunk in chunks if chunk
        ]
        merged = predictor.merge_prediction_batches(chunk_batches)

        def close(a: float, b: float) -> bool:
            return abs(a - b) <= 1e-12

        parity_ok = all([
            close(full.weighted_mean_gpa, shuffled_result.weighted_mean_gpa),
            close(full.weighted_mean_gpa, merged.weighted_mean_gpa),
            close(full.arithmetic_mean_gpa, shuffled_result.arithmetic_mean_gpa),
            close(full.arithmetic_mean_gpa, merged.arithmetic_mean_gpa),
            close(full.sum_gpa, merged.sum_gpa),
            full.contributing_count == shuffled_result.contributing_count == merged.contributing_count,
        ])
        return {
            "parity_ok": parity_ok,
            "sample_count": sample_count,
            "contributing_count": full.contributing_count,
            "full_weighted_mean_gpa": full.weighted_mean_gpa,
            "shuffled_weighted_mean_gpa": shuffled_result.weighted_mean_gpa,
            "merged_weighted_mean_gpa": merged.weighted_mean_gpa,
            "max_mean_diff": max(
                abs(full.weighted_mean_gpa - shuffled_result.weighted_mean_gpa),
                abs(full.weighted_mean_gpa - merged.weighted_mean_gpa),
            ),
        }

    def run_frequent_switch_stress(
        self,
        switch_count: int = 40,
        predictions_per_switch: int = 48,
        cache_capacity: int = 8,
    ) -> FrequentSwitchStressReport:
        """Stress repeated baseline-only recipe switches for latency and bounded peak memory."""
        if switch_count <= 0 or predictions_per_switch <= 0:
            raise ValueError("switch_count and predictions_per_switch must be positive integers")
        ledger = CycleLedgerService(":memory:")
        try:
            predictor = ChamberPredictService(ledger=ledger, cache_capacity=cache_capacity)
            was_tracing = tracemalloc.is_tracing()
            if not was_tracing:
                tracemalloc.start()
            else:
                tracemalloc.reset_peak()

            start_t = time.perf_counter()
            max_drift = 0.0
            total_predictions = 0
            expected_version = 1
            for switch_idx in range(switch_count):
                active = ledger.get_active_recipe()
                readings = self.generate_synthetic_readings(
                    SyntheticChamberConfig(
                        sample_count=predictions_per_switch,
                        seed=6100 + switch_idx,
                        blank_ratio=0.08,
                        overpressure_ratio=0.05,
                    )
                )
                before = predictor.predict_batch(readings)
                # Alternate baseline adjustments; only baseline fields move -> predictions stay stable.
                baseline_oil = 78.0 + (1.5 if switch_idx % 2 == 0 else -0.75)
                baseline_temp = 1650.0 + (12.0 if switch_idx % 2 == 0 else -6.0)
                ledger.publish_recipe(
                    expected_version,
                    {"baseline_oil_mpa": baseline_oil, "baseline_temp_k": baseline_temp},
                )
                expected_version += 1
                after = predictor.predict_batch(readings)
                before_map = {r.sample_key: r.predicted_cell_gpa for r in before.records if r.contributes}
                after_map = {r.sample_key: r.predicted_cell_gpa for r in after.records if r.contributes}
                drift = max(
                    (abs(before_map[k] - after_map[k]) for k in before_map if k in after_map),
                    default=0.0,
                )
                max_drift = max(max_drift, drift)
                total_predictions += after.contributing_count

            elapsed_s = max(time.perf_counter() - start_t, 1e-9)
            _, peak_bytes = tracemalloc.get_traced_memory()
            if not was_tracing:
                tracemalloc.stop()
            info = predictor.cache_info()
            bounded = info["entries"] <= cache_capacity
            # Regression guard: baseline-only handovers must remain effectively drift-free.
            latency_regressed = max_drift > 1e-12
            return FrequentSwitchStressReport(
                switch_count=switch_count,
                predictions_per_switch=predictions_per_switch,
                total_predictions=total_predictions,
                elapsed_ms=elapsed_s * 1000.0,
                predictions_per_sec=total_predictions / elapsed_s,
                peak_mem_kib=peak_bytes / 1024.0,
                cache_entries=info["entries"],
                cache_capacity=cache_capacity,
                max_handover_drift=max_drift,
                bounded_memory=bounded,
                latency_regressed=latency_regressed,
            )
        finally:
            ledger.close()
