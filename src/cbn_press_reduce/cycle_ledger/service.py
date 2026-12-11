"""SQLite WAL ledger managing recipe versions, checkpoints, retraction, and rollback."""

from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
import threading
from dataclasses import replace
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any, Sequence

from cbn_press_reduce.cycle_ledger.contracts import (
    AnvilCheckpoint,
    INVALID_COMMIT_STATUSES,
    InvalidatedBatchError,
    LedgerSnapshot,
    OptimisticLockError,
    PressBatchCommit,
    RecipeMismatchError,
    ShieldedAnvilRecord,
    SynthesisRecipe,
    VALID_COMMIT_STATUSES,
)

DEFAULT_INITIAL_WEIGHTS: tuple[float, ...] = (0.42, 0.18, 0.25, -0.14, 0.09)
DEFAULT_INITIAL_BIAS: float = 5.20

# Calibration fields grouped by how they move the linear-regression feature space.
_BASELINE_FIELDS: tuple[str, ...] = (
    "baseline_oil_mpa",
    "baseline_power_kw",
    "baseline_temp_k",
    "baseline_seal_mm",
    "baseline_hold_min",
)
_SCALE_FIELDS: tuple[str, ...] = (
    "scale_oil_mpa",
    "scale_power_kw",
    "scale_temp_k",
    "scale_seal_mm",
    "scale_hold_min",
)
_POLICY_FIELDS: tuple[str, ...] = (
    "overpressure_delta_mpa",
    "max_safe_oil_mpa",
    "clip_norm",
    "base_lr",
    "lr_decay",
    "l2_reg",
)


def _is_baseline_only_change(current: SynthesisRecipe, updates: dict[str, Any]) -> bool:
    """Return True when a recipe upgrade moves only the five calibration baselines."""
    changed: set[str] = set()
    for field in (*_BASELINE_FIELDS, *_SCALE_FIELDS, *_POLICY_FIELDS):
        if field in updates and float(updates[field]) != float(getattr(current, field)):
            changed.add(field)
    return bool(changed) and changed.issubset(set(_BASELINE_FIELDS))


def _baseline_continuity_bias(
    current: SynthesisRecipe,
    next_recipe: SynthesisRecipe,
    weights: Sequence[float],
    bias: float,
) -> float:
    """Absorb baseline-origin shifts into the bias so raw-reading predictions stay identical.

    With x_j = (r_j - b_j) / s_j fixed scales and weights, moving b_j -> b'_j changes each
    prediction by -sum_j w_j (b'_j - b_j) / s_j (a constant). Adding sum_j w_j db_j / s_j to
    the bias cancels it exactly, reproducing the old recipe's predictions on identical readings.
    """
    prev_b = current.baselines_tuple()
    next_b = next_recipe.baselines_tuple()
    scales = current.scales_tuple()
    with localcontext() as ctx:
        ctx.prec = 40
        correction = sum(
            (
                Decimal(str(w))
                * (Decimal(str(nb)) - Decimal(str(pb)))
                / Decimal(str(s))
                for w, pb, nb, s in zip(weights, prev_b, next_b, scales)
            ),
            Decimal(0),
        )
        return float(Decimal(str(bias)) + correction)
RECIPE_COLUMNS: tuple[str, ...] = (
    "recipe_id", "version", "active",
    "baseline_oil_mpa", "baseline_power_kw", "baseline_temp_k", "baseline_seal_mm", "baseline_hold_min",
    "scale_oil_mpa", "scale_power_kw", "scale_temp_k", "scale_seal_mm", "scale_hold_min",
    "overpressure_delta_mpa", "max_safe_oil_mpa", "clip_norm", "base_lr", "lr_decay", "l2_reg", "notes", "created_at",
    "arbitration_baseline_oil_mpa",
)

SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS synthesis_recipes ("
    "recipe_id TEXT NOT NULL, version INTEGER NOT NULL, active INTEGER NOT NULL DEFAULT 0,"
    "baseline_oil_mpa REAL NOT NULL, baseline_power_kw REAL NOT NULL, baseline_temp_k REAL NOT NULL,"
    "baseline_seal_mm REAL NOT NULL, baseline_hold_min REAL NOT NULL, scale_oil_mpa REAL NOT NULL,"
    "scale_power_kw REAL NOT NULL, scale_temp_k REAL NOT NULL, scale_seal_mm REAL NOT NULL,"
    "scale_hold_min REAL NOT NULL, overpressure_delta_mpa REAL NOT NULL, max_safe_oil_mpa REAL NOT NULL,"
    "clip_norm REAL NOT NULL, base_lr REAL NOT NULL, lr_decay REAL NOT NULL, l2_reg REAL NOT NULL,"
    "notes TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, arbitration_baseline_oil_mpa REAL, "
    "PRIMARY KEY (recipe_id, version));"
    "CREATE TABLE IF NOT EXISTS anvil_checkpoints ("
    "ckpt_id INTEGER PRIMARY KEY AUTOINCREMENT, recipe_id TEXT NOT NULL, recipe_version INTEGER NOT NULL,"
    "step_index INTEGER NOT NULL, weights_json TEXT NOT NULL, bias REAL NOT NULL, sample_count INTEGER NOT NULL,"
    "weight_norm REAL NOT NULL, checksum TEXT NOT NULL, rolled_back INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS press_batch_commits ("
    "commit_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_key TEXT NOT NULL UNIQUE, recipe_id TEXT NOT NULL,"
    "recipe_version INTEGER NOT NULL, ckpt_id INTEGER, status TEXT NOT NULL, active_count INTEGER NOT NULL,"
    "blank_count INTEGER NOT NULL, future_excluded INTEGER NOT NULL, max_deviation REAL NOT NULL,"
    "retracted_at TEXT, reason TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS shielded_anvils ("
    "shield_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_key TEXT NOT NULL, press_id TEXT NOT NULL,"
    "anvil_axis TEXT NOT NULL, oil_pressure_mpa REAL NOT NULL, delta_from_median_mpa REAL NOT NULL,"
    "action TEXT NOT NULL, scale_factor REAL NOT NULL, reason TEXT NOT NULL, created_at TEXT NOT NULL);"
)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")


class CycleLedgerService:
    """Thread-safe SQLite WAL persistence service for cBN press calibration state."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = self._configure_db()
        self._bootstrap_defaults()

    def _configure_db(self) -> str:
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.execute("PRAGMA synchronous = NORMAL;")
            row = self._conn.execute("PRAGMA journal_mode = WAL;").fetchone()
            self._conn.executescript(SCHEMA_SQL)
            return str(row[0]).lower() if row else "memory"

    def _bootstrap_defaults(self) -> None:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM synthesis_recipes").fetchone()
            if row and int(row["cnt"]) > 0:
                return
            now = _utc_now()
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                base = SynthesisRecipe(
                    recipe_id="cbn-std-6x", version=1, active=True,
                    notes="Initial six-anvil cBN synthesis baseline recipe", created_at=now,
                )
                self._insert_recipe_row(base)
                self._insert_checkpoint_row(
                    base.recipe_id, base.version, 0, DEFAULT_INITIAL_WEIGHTS, DEFAULT_INITIAL_BIAS, 0, now
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def close(self) -> None:
        """Close the underlying SQLite connection safely."""
        with self._lock:
            self._conn.close()

    def _insert_recipe_row(self, recipe: SynthesisRecipe) -> None:
        raw = recipe.to_dict()
        raw["active"] = 1 if recipe.active else 0
        raw["created_at"] = recipe.created_at or _utc_now()
        cols = ", ".join(RECIPE_COLUMNS)
        placeholders = ", ".join("?" for _ in RECIPE_COLUMNS)
        self._conn.execute(
            f"INSERT INTO synthesis_recipes ({cols}) VALUES ({placeholders})",
            tuple(raw[c] for c in RECIPE_COLUMNS),
        )

    def _insert_checkpoint_row(
        self, recipe_id: str, recipe_version: int, step_index: int,
        weights: tuple[float, ...], bias: float, sample_count: int, created_at: str,
    ) -> int:
        norm = math.sqrt(sum(w * w for w in weights))
        checksum = AnvilCheckpoint.compute_checksum(recipe_id, recipe_version, step_index, weights, bias)
        cur = self._conn.execute(
            "INSERT INTO anvil_checkpoints (recipe_id, recipe_version, step_index, weights_json, bias, "
            "sample_count, weight_norm, checksum, rolled_back, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)",
            (recipe_id, recipe_version, step_index, json.dumps(list(weights)), float(bias), int(sample_count), norm, checksum, created_at),
        )
        return int(cur.lastrowid)

    @staticmethod
    def _row_to_recipe(row: sqlite3.Row) -> SynthesisRecipe:
        kwargs: dict[str, Any] = {col: row[col] for col in RECIPE_COLUMNS}
        kwargs["active"] = bool(kwargs["active"])
        if kwargs.get("arbitration_baseline_oil_mpa") is not None:
            kwargs["arbitration_baseline_oil_mpa"] = float(kwargs["arbitration_baseline_oil_mpa"])
        return SynthesisRecipe(**kwargs)

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> AnvilCheckpoint:
        return AnvilCheckpoint(
            int(row["ckpt_id"]), str(row["recipe_id"]), int(row["recipe_version"]),
            int(row["step_index"]), tuple(float(v) for v in json.loads(row["weights_json"])),
            float(row["bias"]), int(row["sample_count"]), float(row["weight_norm"]),
            str(row["checksum"]), bool(row["rolled_back"]), str(row["created_at"]),
        )

    @staticmethod
    def _row_to_commit(row: sqlite3.Row) -> PressBatchCommit:
        return PressBatchCommit(
            int(row["commit_id"]), str(row["batch_key"]), str(row["recipe_id"]),
            int(row["recipe_version"]), int(row["ckpt_id"]) if row["ckpt_id"] is not None else None,
            str(row["status"]), int(row["active_count"]), int(row["blank_count"]),
            int(row["future_excluded"]), float(row["max_deviation"]),
            str(row["retracted_at"]) if row["retracted_at"] else None, str(row["reason"]), str(row["created_at"]),
        )

    def get_active_recipe(self) -> SynthesisRecipe:
        """Fetch the currently active synthesis recipe."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM synthesis_recipes WHERE active = 1 ORDER BY version DESC LIMIT 1"
            ).fetchone()
            if row is None:
                raise RuntimeError("No active synthesis recipe configured in cycle_ledger")
            return self._row_to_recipe(row)

    def list_recipes(self) -> list[SynthesisRecipe]:
        """Return all persisted recipe versions ordered newest first."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM synthesis_recipes ORDER BY recipe_id ASC, version DESC").fetchall()
            return [self._row_to_recipe(r) for r in rows]

    def publish_recipe(
        self, expected_version: int, updates: dict[str, float | str], recipe_id: str | None = None
    ) -> SynthesisRecipe:
        """Atomically publish a new recipe version guarded by optimistic locking."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT * FROM synthesis_recipes WHERE active = 1 ORDER BY version DESC LIMIT 1"
                ).fetchone()
                if row is None:
                    raise OptimisticLockError("No active recipe available to upgrade")
                current = self._row_to_recipe(row)
                if recipe_id is not None and recipe_id != current.recipe_id:
                    raise OptimisticLockError(f"Active recipe_id is {current.recipe_id}, not {recipe_id}")
                if current.version != expected_version:
                    raise OptimisticLockError(f"Expected version {expected_version}, found {current.version}")

                now = _utc_now()
                self._conn.execute("UPDATE synthesis_recipes SET active = 0 WHERE active = 1")
                allowed = {k: (str(v) if k == "notes" else float(v)) for k, v in updates.items() if k in RECIPE_COLUMNS and k not in {"recipe_id", "version", "active", "created_at"}}
                baseline_only = _is_baseline_only_change(current, allowed)
                carry_kwargs = dict(allowed)
                if baseline_only and "arbitration_baseline_oil_mpa" not in carry_kwargs:
                    # Keep the safety-shield reference frame fixed across a baseline-only handover
                    # so the same raw readings receive identical down-weight/quarantine verdicts.
                    carry_kwargs["arbitration_baseline_oil_mpa"] = current.shield_reference_oil_mpa
                next_recipe = replace(
                    current, version=current.version + 1, active=True, created_at=now, **carry_kwargs
                )
                self._insert_recipe_row(next_recipe)
                latest = self._latest_valid_checkpoint_unlocked()
                # Baseline-only handover: carry weights unchanged but absorb the origin shift into
                # the bias, so any raw sample keeps the identical chamber pressure prediction across
                # the handover. Full feature-space revisions carry weights verbatim for re-training.
                if baseline_only:
                    carried_bias = _baseline_continuity_bias(
                        current, next_recipe, latest.weights, latest.bias
                    )
                else:
                    carried_bias = latest.bias
                self._insert_checkpoint_row(
                    next_recipe.recipe_id, next_recipe.version, latest.step_index,
                    latest.weights, carried_bias, latest.sample_count, now,
                )
                self._conn.execute("COMMIT")
                return next_recipe
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _latest_valid_checkpoint_unlocked(self) -> AnvilCheckpoint:
        row = self._conn.execute(
            "SELECT * FROM anvil_checkpoints WHERE rolled_back = 0 ORDER BY ckpt_id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            raise RuntimeError("No valid checkpoint found in cycle_ledger")
        return self._row_to_checkpoint(row)

    def get_latest_checkpoint(self) -> AnvilCheckpoint:
        """Return the most recent non-rolled-back checkpoint."""
        with self._lock:
            return self._latest_valid_checkpoint_unlocked()

    def get_commit(self, batch_key: str) -> PressBatchCommit | None:
        """Lookup a batch commit by its idempotency batch_key."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM press_batch_commits WHERE batch_key = ?", (batch_key,)).fetchone()
            return self._row_to_commit(row) if row else None

    def commit_batch(
        self, batch_key: str, recipe_id: str, recipe_version: int, step_index: int,
        weights: tuple[float, ...], bias: float, sample_count: int, active_count: int,
        blank_count: int, future_excluded: int, max_deviation: float,
        shielded_records: Sequence[ShieldedAnvilRecord] = (), status: str = "COMMITTED", reason: str = "",
    ) -> tuple[PressBatchCommit, AnvilCheckpoint, bool]:
        """Atomically persist batch commit, checkpoint, and shielded anvils idempotently."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            invalidated_error: InvalidatedBatchError | None = None
            try:
                existing = self._conn.execute("SELECT * FROM press_batch_commits WHERE batch_key = ?", (batch_key,)).fetchone()
                if existing is not None:
                    if str(existing["status"]) in INVALID_COMMIT_STATUSES:
                        # 核对单不得再认作废批次：重放一个已撤回/回滚的 batch_key 必须显式失败，
                        # 调用方需换用新 batch_key 并按恢复后的配方重新出数。
                        invalidated_error = InvalidatedBatchError(
                            f"batch_key {batch_key} is {existing['status']} and cannot be replayed; "
                            "resubmit under a new batch_key against the restored recipe"
                        )
                        self._conn.execute("COMMIT")
                    else:
                        ckpt = self._latest_valid_checkpoint_unlocked()
                        self._conn.execute("COMMIT")
                        return self._row_to_commit(existing), ckpt, True
                else:
                    active_row = self._conn.execute("SELECT recipe_id, version FROM synthesis_recipes WHERE active = 1 LIMIT 1").fetchone()
                    if active_row is None or str(active_row["recipe_id"]) != recipe_id or int(active_row["version"]) != recipe_version:
                        active_ver = int(active_row["version"]) if active_row else -1
                        raise RecipeMismatchError(f"Stale recipe version {recipe_version}; active version is {active_ver}")

                    now = _utc_now()
                    ckpt_id = (
                        self._insert_checkpoint_row(recipe_id, recipe_version, step_index, weights, bias, sample_count, now)
                        if status == "COMMITTED" else None
                    )
                    cur = self._conn.execute(
                        "INSERT INTO press_batch_commits (batch_key, recipe_id, recipe_version, ckpt_id, status, "
                        "active_count, blank_count, future_excluded, max_deviation, retracted_at, reason, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)",
                        (batch_key, recipe_id, recipe_version, ckpt_id, status, int(active_count), int(blank_count), int(future_excluded), float(max_deviation), reason, now),
                    )
                    for rec in shielded_records:
                        self._conn.execute(
                            "INSERT INTO shielded_anvils (batch_key, press_id, anvil_axis, oil_pressure_mpa, "
                            "delta_from_median_mpa, action, scale_factor, reason, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            (batch_key, rec.press_id, rec.anvil_axis, float(rec.oil_pressure_mpa), float(rec.delta_from_median_mpa), rec.action, float(rec.scale_factor), rec.reason, now),
                        )
                    commit_row = self._conn.execute("SELECT * FROM press_batch_commits WHERE commit_id = ?", (int(cur.lastrowid),)).fetchone()
                    latest_ckpt = self._latest_valid_checkpoint_unlocked()
                    self._conn.execute("COMMIT")
                    return self._row_to_commit(commit_row), latest_ckpt, False
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            assert invalidated_error is not None
            raise invalidated_error

    def retract_late_shard(self, batch_key: str, reason: str = "late_shard_retraction") -> AnvilCheckpoint:
        """Retract a committed batch and roll back checkpoints created at or after it."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute("SELECT * FROM press_batch_commits WHERE batch_key = ?", (batch_key,)).fetchone()
                if row is None:
                    raise KeyError(f"Unknown batch_key: {batch_key}")
                target_ckpt = row["ckpt_id"]
                self._conn.execute(
                    "UPDATE press_batch_commits SET status = 'RETRACTED', retracted_at = ?, reason = ? WHERE batch_key = ?",
                    (_utc_now(), reason, batch_key),
                )
                if target_ckpt is not None:
                    self._conn.execute("UPDATE anvil_checkpoints SET rolled_back = 1 WHERE ckpt_id >= ?", (int(target_ckpt),))
                    self._conn.execute(
                        "UPDATE press_batch_commits SET status = 'ROLLED_BACK', reason = ? "
                        "WHERE ckpt_id > ? AND status = 'COMMITTED'",
                        (f"cascaded_from:{batch_key}", int(target_ckpt)),
                    )
                restored = self._latest_valid_checkpoint_unlocked()
                self._activate_recipe_unlocked(restored.recipe_id, restored.recipe_version)
                self._conn.execute("COMMIT")
                return restored
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def rollback_to_checkpoint(self, ckpt_id: int, reason: str = "operator_rollback") -> AnvilCheckpoint:
        """Roll back ledger state to an earlier checkpoint with full isolation."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                target = self._conn.execute(
                    "SELECT * FROM anvil_checkpoints WHERE ckpt_id = ? AND rolled_back = 0", (int(ckpt_id),)
                ).fetchone()
                if target is None:
                    raise KeyError(f"Checkpoint {ckpt_id} not found or already rolled back")
                self._conn.execute("UPDATE anvil_checkpoints SET rolled_back = 1 WHERE ckpt_id > ?", (int(ckpt_id),))
                self._conn.execute(
                    "UPDATE press_batch_commits SET status = 'ROLLED_BACK', reason = ? "
                    "WHERE ckpt_id > ? AND status IN ('COMMITTED', 'HELD')",
                    (reason, int(ckpt_id)),
                )
                restored = self._row_to_checkpoint(target)
                self._activate_recipe_unlocked(restored.recipe_id, restored.recipe_version)
                self._conn.execute("COMMIT")
                return restored
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _activate_recipe_unlocked(self, recipe_id: str, version: int) -> None:
        self._conn.execute("UPDATE synthesis_recipes SET active = 0 WHERE active = 1")
        self._conn.execute(
            "UPDATE synthesis_recipes SET active = 1 WHERE recipe_id = ? AND version = ?", (recipe_id, version)
        )

    def list_commits(self, limit: int = 50) -> list[PressBatchCommit]:
        """Return recent batch commits ordered newest first."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM press_batch_commits ORDER BY commit_id DESC LIMIT ?", (int(limit),)).fetchall()
            return [self._row_to_commit(r) for r in rows]

    def list_valid_commits(self, limit: int = 50) -> list[PressBatchCommit]:
        """Return only currently-effective commits (COMMITTED/HELD), hiding retracted/rolled-back rows.

        The verification checklist must never present invalidated batches as authoritative.
        """
        placeholders = ", ".join("?" for _ in VALID_COMMIT_STATUSES)
        query = (
            "SELECT * FROM press_batch_commits WHERE status IN "
            f"({placeholders}) ORDER BY commit_id DESC LIMIT ?"
        )
        params = tuple(VALID_COMMIT_STATUSES) + (int(limit),)
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
            return [self._row_to_commit(r) for r in rows]

    def is_batch_invalidated(self, batch_key: str) -> bool:
        """Return True when the batch key belongs to a retracted or rolled-back commit."""
        with self._lock:
            row = self._conn.execute(
                "SELECT status FROM press_batch_commits WHERE batch_key = ?", (batch_key,)
            ).fetchone()
            return row is not None and str(row["status"]) in INVALID_COMMIT_STATUSES

    def get_snapshot(self) -> LedgerSnapshot:
        """Return an atomic diagnostic snapshot of ledger tables and active versions."""
        with self._lock:
            counts = {
                str(r["status"]): int(r["cnt"])
                for r in self._conn.execute("SELECT status, COUNT(*) AS cnt FROM press_batch_commits GROUP BY status").fetchall()
            }
            shielded_row = self._conn.execute("SELECT COUNT(*) AS cnt FROM shielded_anvils").fetchone()
            return LedgerSnapshot(
                journal_mode=self._journal_mode,
                active_recipe=self.get_active_recipe(),
                latest_checkpoint=self._latest_valid_checkpoint_unlocked(),
                committed_batches=counts.get("COMMITTED", 0),
                held_batches=counts.get("HELD", 0),
                retracted_batches=counts.get("RETRACTED", 0),
                rolled_back_batches=counts.get("ROLLED_BACK", 0),
                shielded_anvils_total=int(shielded_row["cnt"]) if shielded_row else 0,
            )
