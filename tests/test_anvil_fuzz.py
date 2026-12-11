"""Unit tests for five-way parity fuzzer, fault replay harness, and tracemalloc bench."""

from __future__ import annotations

import unittest

from cbn_press_reduce.anvil_fuzz import AnvilFuzzService, SyntheticChamberConfig


class TestAnvilFuzz(unittest.TestCase):
    """Verify 5-way equivalence, fault-replay coverage, and bounded-memory streaming bench."""

    def setUp(self) -> None:
        self.svc = AnvilFuzzService()

    def test_five_way_parity_exact_across_single_micro_full_shuffled_blank(self) -> None:
        report = self.svc.run_five_way_parity(sample_count=72, seed=1103, micro_batch_size=7)
        self.assertTrue(report.equivalent)
        self.assertLessEqual(report.overall_max_diff, 1e-12)
        self.assertEqual(set(report.mode_losses.keys()), {"single", "micro", "full", "shuffled", "blank_masked"})
        self.assertEqual(report.max_weight_diff, 0.0)
        self.assertEqual(report.max_bias_diff, 0.0)

    def test_five_way_parity_holds_for_prime_batch_size_and_alt_seed(self) -> None:
        report = self.svc.run_five_way_parity(sample_count=53, seed=2026, micro_batch_size=11)
        self.assertTrue(report.equivalent)
        self.assertEqual(report.overall_max_diff, 0.0)

    def test_fault_replay_passes_all_concurrency_retraction_and_sensor_checks(self) -> None:
        report = self.svc.run_fault_replay()
        self.assertTrue(report.optimistic_lock_rejected)
        self.assertTrue(report.stale_recipe_commit_rejected)
        self.assertTrue(report.late_shard_retraction_exact)
        self.assertTrue(report.rollback_isolation_exact)
        self.assertTrue(report.extreme_offset_finite)
        self.assertTrue(report.broken_thermocouple_isolated)
        self.assertTrue(report.baseline_handover_predictions_stable)
        self.assertTrue(report.full_revision_predictions_change)
        self.assertTrue(report.invalidated_batch_replay_rejected)
        self.assertTrue(report.post_rollback_predictions_use_restored_recipe)
        self.assertTrue(report.all_passed)
        self.assertLessEqual(report.details["baseline_handover_max_drift"], 1e-12)

    def test_prediction_parity_holds_for_large_offset_shuffled_and_split_batches(self) -> None:
        parity = self.svc.run_prediction_parity(sample_count=84, seed=3317, micro_batch_size=5)
        self.assertTrue(parity["parity_ok"])
        self.assertEqual(parity["max_mean_diff"], 0.0)
        self.assertGreater(parity["contributing_count"], 0)

    def test_frequent_switch_stress_keeps_latency_drift_zero_and_memory_bounded(self) -> None:
        report = self.svc.run_frequent_switch_stress(
            switch_count=24, predictions_per_switch=24, cache_capacity=6
        )
        self.assertEqual(report.switch_count, 24)
        self.assertTrue(report.bounded_memory)
        self.assertLessEqual(report.cache_entries, 6)
        self.assertLessEqual(report.max_handover_drift, 1e-12)
        self.assertFalse(report.latency_regressed)
        self.assertGreater(report.predictions_per_sec, 0.0)
        self.assertGreater(report.peak_mem_kib, 0.0)

    def test_frequent_switch_stress_rejects_non_positive_arguments(self) -> None:
        with self.assertRaises(ValueError):
            self.svc.run_frequent_switch_stress(switch_count=0)
        with self.assertRaises(ValueError):
            self.svc.run_frequent_switch_stress(predictions_per_switch=0)

    def test_memory_bench_reports_bounded_peak_and_positive_throughput(self) -> None:
        bench = self.svc.run_memory_bench(items=72, batches=6)
        self.assertEqual(bench.items, 72)
        self.assertEqual(bench.final_step_index, 6)
        self.assertGreater(bench.samples_per_sec, 0.0)
        self.assertGreater(bench.peak_mem_kib, 0.0)
        self.assertLess(bench.peak_mem_kib, 16_384.0)

    def test_synthetic_generator_is_deterministic_by_seed(self) -> None:
        cfg = SyntheticChamberConfig(
            sample_count=30,
            seed=888,
            blank_ratio=0.15,
            future_ratio=0.10,
            fault_ratio=0.10,
            overpressure_ratio=0.10,
        )
        run1 = self.svc.generate_synthetic_readings(cfg)
        run2 = self.svc.generate_synthetic_readings(cfg)
        self.assertEqual(len(run1), 30)
        self.assertEqual([r.sample_key for r in run1], [r.sample_key for r in run2])
        self.assertEqual([r.oil_pressure_mpa for r in run1], [r.oil_pressure_mpa for r in run2])

    def test_memory_bench_rejects_non_positive_arguments(self) -> None:
        with self.assertRaises(ValueError):
            self.svc.run_memory_bench(items=0, batches=5)
        with self.assertRaises(ValueError):
            self.svc.run_memory_bench(items=10, batches=0)


if __name__ == "__main__":
    unittest.main()
