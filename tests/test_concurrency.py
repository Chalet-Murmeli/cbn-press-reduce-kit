"""Concurrency tests for interleaved recipe switches, commits, retractions, and rollbacks."""

from __future__ import annotations

import threading
import unittest

from cbn_press_reduce.anvil_fuzz import AnvilFuzzService, SyntheticChamberConfig
from cbn_press_reduce.chamber_predict import (
    REJECT_BATCH_INVALIDATED,
    ChamberPredictService,
)
from cbn_press_reduce.cycle_ledger import (
    CycleLedgerService,
    InvalidatedBatchError,
    RecipeMismatchError,
)
from cbn_press_reduce.press_verify import PressVerifyService


class TestConcurrentRollback(unittest.TestCase):
    """The verification checklist must converge on the restored recipe under concurrent writers."""

    def setUp(self) -> None:
        self.ledger = CycleLedgerService(":memory:")
        self.verify = PressVerifyService(ledger=self.ledger)
        self.predictor = ChamberPredictService(ledger=self.ledger)
        self.fuzz = AnvilFuzzService()
        self.barrier = threading.Barrier(4)
        self.errors: list[BaseException] = []

    def tearDown(self) -> None:
        self.ledger.close()

    def _commit_loop(self, prefix: str, count: int) -> None:
        try:
            self.barrier.wait()
            for idx in range(count):
                readings = self.fuzz.generate_synthetic_readings(
                    SyntheticChamberConfig(sample_count=18, seed=9000 + hash(prefix) % 1000 + idx)
                )
                try:
                    self.verify.run_synthesis_batch(
                        readings, batch_key=f"{prefix}-{idx}", micro_batch_size=6
                    )
                except (RecipeMismatchError, InvalidatedBatchError):
                    # Version moved underneath or the batch was invalidated: expected under races.
                    pass
        except BaseException as exc:  # pragma: no cover - surfaced via the errors list
            self.errors.append(exc)

    def test_concurrent_commits_retractions_and_rollback_leave_consistent_journal(self) -> None:
        writers = [
            threading.Thread(target=self._commit_loop, args=(f"press-{w}", 6))
            for w in range(3)
        ]
        init_ckpt = self.ledger.get_latest_checkpoint()

        def roller() -> None:
            try:
                self.barrier.wait()
                for _ in range(3):
                    # Publish baseline-only switches interleaved with the commit storm.
                    active = self.ledger.get_active_recipe()
                    try:
                        self.ledger.publish_recipe(
                            active.version,
                            {"baseline_oil_mpa": active.baseline_oil_mpa + 0.25},
                        )
                    except Exception:
                        pass
                    commits = self.ledger.list_valid_commits(limit=5)
                    if commits:
                        target = next((c for c in commits if c.status == "COMMITTED"), None)
                        if target is not None:
                            self.ledger.retract_late_shard(target.batch_key, reason="concurrent_retract")
                self.ledger.rollback_to_checkpoint(init_ckpt.ckpt_id, reason="concurrent_full_rollback")
            except BaseException as exc:  # pragma: no cover
                self.errors.append(exc)

        roller_thread = threading.Thread(target=roller)
        threads = writers + [roller_thread]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)

        self.assertEqual(self.errors, [])
        for thread in threads:
            self.assertFalse(thread.is_alive())

        # Post-rollback invariants: active recipe and checkpoint agree, checklist hides invalids.
        active = self.ledger.get_active_recipe()
        latest = self.ledger.get_latest_checkpoint()
        self.assertEqual(active.version, latest.recipe_version)
        valid = self.ledger.list_valid_commits(limit=1000)
        self.assertTrue(all(c.status in ("COMMITTED", "HELD") for c in valid))
        invalid = [c for c in self.ledger.list_commits(limit=1000) if c.status in ("RETRACTED", "ROLLED_BACK")]
        self.assertTrue(all(self.ledger.is_batch_invalidated(c.batch_key) for c in invalid))

        # Replaying any invalidated key is rejected; predictions resolve only to the restored state.
        for commit in invalid:
            with self.assertRaises(InvalidatedBatchError):
                self.ledger.commit_batch(
                    batch_key=commit.batch_key,
                    recipe_id=active.recipe_id,
                    recipe_version=active.version,
                    step_index=99,
                    weights=latest.weights,
                    bias=latest.bias,
                    sample_count=1,
                    active_count=1,
                    blank_count=0,
                    future_excluded=0,
                    max_deviation=0.0,
                )
        readings = self.fuzz.generate_synthetic_readings(
            SyntheticChamberConfig(sample_count=18, seed=9555)
        )
        prediction = self.predictor.predict_batch(readings)
        self.assertEqual(prediction.recipe_version, active.version)
        self.assertEqual(prediction.ckpt_id, latest.ckpt_id)

        gate = self.predictor.evaluate_eligibility(
            readings,
            sample_batch_owner={r.sample_key: invalid[0].batch_key for r in readings} if invalid else {},
        )
        if invalid:
            self.assertEqual(
                gate.reason_counts.get(REJECT_BATCH_INVALIDATED), len(readings)
            )


if __name__ == "__main__":
    unittest.main()
