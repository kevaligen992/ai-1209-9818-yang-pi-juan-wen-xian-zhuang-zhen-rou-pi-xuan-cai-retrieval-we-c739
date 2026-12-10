"""SQLite WAL ledger implementing optimistic concurrency, dedupe, retraction, and rollback."""

from __future__ import annotations

import json
import sqlite3
import time
from fractions import Fraction
from pathlib import Path
from typing import Sequence

from ..archive_shard_sum.contracts import ReducedPoolSummary
from .contracts import (
    AcidHoldRecord,
    CheckpointRecord,
    CommitRequest,
    CommitResult,
    CurateStoreError,
    OptimisticConcurrencyError,
    RetractionResult,
    RollbackResult,
)

DEFAULT_WEIGHTS = (0.35, 0.25, 0.20, 0.20)
INSERT_VER_SQL = (
    "INSERT INTO curate_versions (version_id, generation, epoch, weights_json, bias, "
    "score_sum_num, score_sum_den, active_count, digest_hex, is_active, created_at, note) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS curate_versions (
    version_id INTEGER PRIMARY KEY, generation INTEGER NOT NULL, epoch INTEGER NOT NULL,
    weights_json TEXT NOT NULL, bias REAL NOT NULL, score_sum_num TEXT NOT NULL,
    score_sum_den TEXT NOT NULL, active_count INTEGER NOT NULL, digest_hex TEXT NOT NULL,
    is_active INTEGER NOT NULL, created_at REAL NOT NULL, note TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS folio_commits (
    batch_key TEXT PRIMARY KEY, query_id TEXT NOT NULL, version_id INTEGER NOT NULL,
    generation INTEGER NOT NULL, status TEXT NOT NULL, shards_json TEXT NOT NULL,
    retracted_shards_json TEXT NOT NULL, created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS acid_holds (
    hold_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_key TEXT NOT NULL, depot_id TEXT NOT NULL,
    status TEXT NOT NULL, attenuation_factor REAL NOT NULL, min_ph REAL NOT NULL,
    reason TEXT NOT NULL, ranker_version INTEGER NOT NULL, generation INTEGER NOT NULL,
    created_at REAL NOT NULL
);
"""


class CurateCkptStoreService:
    """Manages SQLite WAL checkpoints, idempotent batch commits, holds, and rollbacks."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(
            self._db_path, timeout=5.0, isolation_level=None, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
        self._conn.executescript(SCHEMA_SQL)
        self._seed_genesis_version()

    def _insert_version(
        self, ver: int, gen: int, epoch: int, weights_json: str, bias: float,
        score_sum: Fraction, active_count: int, digest: str, note: str,
    ) -> None:
        self._conn.execute(
            INSERT_VER_SQL,
            (ver, gen, epoch, weights_json, bias, str(score_sum.numerator),
             str(score_sum.denominator), active_count, digest, 1, time.time(), note),
        )

    def _seed_genesis_version(self) -> None:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            cnt = self._conn.execute("SELECT COUNT(*) AS cnt FROM curate_versions").fetchone()["cnt"]
            if cnt == 0:
                self._insert_version(
                    1, 1, 0, json.dumps(list(DEFAULT_WEIGHTS)), 0.0,
                    Fraction(0, 1), 0, "genesis", "genesis",
                )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def close(self) -> None:
        """Close the underlying SQLite connection cleanly."""
        self._conn.close()

    def journal_mode(self) -> str:
        """Return the active SQLite journal mode string."""
        row = self._conn.execute("PRAGMA journal_mode").fetchone()
        return str(row[0]).lower() if row else "unknown"

    def _row_to_checkpoint(self, row: sqlite3.Row) -> CheckpointRecord:
        w: Sequence[float] = json.loads(row["weights_json"])
        return CheckpointRecord(
            version_id=int(row["version_id"]), generation=int(row["generation"]),
            epoch=int(row["epoch"]),
            weights=(float(w[0]), float(w[1]), float(w[2]), float(w[3])),
            bias=float(row["bias"]),
            score_sum=Fraction(int(row["score_sum_num"]), int(row["score_sum_den"])),
            active_count=int(row["active_count"]), digest_hex=str(row["digest_hex"]),
            is_active=bool(row["is_active"]), note=str(row["note"]),
        )

    def get_active_checkpoint(self) -> CheckpointRecord:
        row = self._conn.execute(
            "SELECT * FROM curate_versions WHERE is_active = 1 ORDER BY version_id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            raise CurateStoreError("No active checkpoint found in curate_versions")
        return self._row_to_checkpoint(row)

    def get_checkpoint(self, version_id: int) -> CheckpointRecord:
        row = self._conn.execute(
            "SELECT * FROM curate_versions WHERE version_id = ?", (version_id,)
        ).fetchone()
        if row is None:
            raise CurateStoreError(f"Checkpoint version {version_id} not found")
        return self._row_to_checkpoint(row)

    def list_versions(self) -> list[CheckpointRecord]:
        rows = self._conn.execute("SELECT * FROM curate_versions ORDER BY version_id ASC").fetchall()
        return [self._row_to_checkpoint(r) for r in rows]

    def list_acid_holds(self, batch_key: str | None = None) -> list[AcidHoldRecord]:
        if batch_key is None:
            rows = self._conn.execute("SELECT * FROM acid_holds ORDER BY hold_id ASC").fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM acid_holds WHERE batch_key = ? ORDER BY hold_id ASC", (batch_key,)
            ).fetchall()
        return [
            AcidHoldRecord(
                hold_id=int(r["hold_id"]), batch_key=str(r["batch_key"]),
                depot_id=str(r["depot_id"]), status=str(r["status"]),
                attenuation_factor=float(r["attenuation_factor"]), min_ph=float(r["min_ph"]),
                reason=str(r["reason"]), ranker_version=int(r["ranker_version"]),
                generation=int(r["generation"]),
            )
            for r in rows
        ]

    def commit_batch(self, request: CommitRequest) -> CommitResult:
        """Persist a new checkpoint version with BEGIN IMMEDIATE fencing and dedupe."""
        if not request.batch_key.strip() or not request.query_id.strip():
            raise CurateStoreError("batch_key and query_id must be non-empty")
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            existing = self._conn.execute(
                "SELECT * FROM folio_commits WHERE batch_key = ?", (request.batch_key,)
            ).fetchone()
            if existing is not None:
                ckpt = self._row_to_checkpoint(self._conn.execute(
                    "SELECT * FROM curate_versions WHERE version_id = ?",
                    (int(existing["version_id"]),),
                ).fetchone())
                hold_cnt = int(self._conn.execute(
                    "SELECT COUNT(*) AS cnt FROM acid_holds WHERE batch_key = ?",
                    (request.batch_key,),
                ).fetchone()["cnt"])
                self._conn.execute("COMMIT")
                return CommitResult(request.batch_key, ckpt, True, hold_cnt)

            active_row = self._conn.execute(
                "SELECT * FROM curate_versions WHERE is_active = 1 LIMIT 1"
            ).fetchone()
            live_ver, live_gen = int(active_row["version_id"]), int(active_row["generation"])
            if live_ver != request.expected_version or live_gen != request.expected_generation:
                raise OptimisticConcurrencyError(
                    f"Optimistic concurrency conflict: expected=(v{request.expected_version}"
                    f"/g{request.expected_generation}), live=(v{live_ver}/g{live_gen})"
                )

            max_ver = int(self._conn.execute(
                "SELECT COALESCE(MAX(version_id), 0) AS mv FROM curate_versions"
            ).fetchone()["mv"])
            new_ver = max(max_ver + 1, request.next_state.ranker_version)
            now_ts = time.time()
            self._conn.execute("UPDATE curate_versions SET is_active = 0 WHERE is_active = 1")
            self._insert_version(
                new_ver, live_gen, request.next_state.epoch,
                json.dumps(list(request.next_state.weights)), request.next_state.bias,
                request.summary.score_sum, request.summary.active_count,
                request.summary.digest_hex, request.note,
            )
            self._conn.execute(
                "INSERT INTO folio_commits (batch_key, query_id, version_id, generation, "
                "status, shards_json, retracted_shards_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (request.batch_key, request.query_id, new_ver, live_gen, "committed",
                 json.dumps(list(request.summary.shard_ids)),
                 json.dumps(list(request.summary.retracted_shards)), now_ts),
            )
            holds_added = 0
            for dec in request.guard_decisions:
                if dec.status in ("attenuate", "quarantine"):
                    self._conn.execute(
                        "INSERT INTO acid_holds (batch_key, depot_id, status, attenuation_factor, "
                        "min_ph, reason, ranker_version, generation, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (request.batch_key, dec.depot_id, dec.status, dec.attenuation_factor,
                         dec.min_ph, dec.reason, new_ver, live_gen, now_ts),
                    )
                    holds_added += 1
            created = self._row_to_checkpoint(self._conn.execute(
                "SELECT * FROM curate_versions WHERE version_id = ?", (new_ver,)
            ).fetchone())
            self._conn.execute("COMMIT")
            return CommitResult(request.batch_key, created, False, holds_added)
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def retract_depot_shard(
        self, batch_key: str, retracted_shard_id: str, revised_summary: ReducedPoolSummary,
        expected_version: int, expected_generation: int,
    ) -> RetractionResult:
        """Record a late-depot shard retraction and bump generation to isolate stale workers."""
        if not batch_key.strip() or not retracted_shard_id.strip():
            raise CurateStoreError("batch_key and retracted_shard_id must be non-empty")
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            commit_row = self._conn.execute(
                "SELECT * FROM folio_commits WHERE batch_key = ?", (batch_key,)
            ).fetchone()
            if commit_row is None:
                raise CurateStoreError(f"Unknown batch_key for retraction: {batch_key}")
            active_row = self._conn.execute(
                "SELECT * FROM curate_versions WHERE is_active = 1 LIMIT 1"
            ).fetchone()
            live_ver, live_gen = int(active_row["version_id"]), int(active_row["generation"])
            if live_ver != expected_version or live_gen != expected_generation:
                raise OptimisticConcurrencyError(
                    f"Retraction concurrency conflict: expected=(v{expected_version}"
                    f"/g{expected_generation}), live=(v{live_ver}/g{live_gen})"
                )
            retracted_list = json.loads(commit_row["retracted_shards_json"])
            if retracted_shard_id not in retracted_list:
                retracted_list.append(retracted_shard_id)
            row_max = self._conn.execute(
                "SELECT COALESCE(MAX(version_id), 0) AS mv, COALESCE(MAX(generation), 0) AS mg "
                "FROM curate_versions"
            ).fetchone()
            new_ver, new_gen = int(row_max["mv"]) + 1, int(row_max["mg"]) + 1
            self._conn.execute("UPDATE curate_versions SET is_active = 0 WHERE is_active = 1")
            self._insert_version(
                new_ver, new_gen, int(active_row["epoch"]), active_row["weights_json"],
                float(active_row["bias"]), revised_summary.score_sum,
                revised_summary.active_count, revised_summary.digest_hex,
                f"retract:{retracted_shard_id}",
            )
            self._conn.execute(
                "UPDATE folio_commits SET status = ?, retracted_shards_json = ? WHERE batch_key = ?",
                ("retracted", json.dumps(sorted(retracted_list)), batch_key),
            )
            new_ckpt = self._row_to_checkpoint(self._conn.execute(
                "SELECT * FROM curate_versions WHERE version_id = ?", (new_ver,)
            ).fetchone())
            self._conn.execute("COMMIT")
            return RetractionResult(batch_key, retracted_shard_id, live_ver, new_ckpt)
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def rollback_to_version(
        self, target_version_id: int, expected_version: int | None = None,
    ) -> RollbackResult:
        """Roll back to a prior version and advance generation to fence stale accumulators."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            active_row = self._conn.execute(
                "SELECT * FROM curate_versions WHERE is_active = 1 LIMIT 1"
            ).fetchone()
            live_ver, live_gen = int(active_row["version_id"]), int(active_row["generation"])
            if expected_version is not None and live_ver != expected_version:
                raise OptimisticConcurrencyError(
                    f"Rollback concurrency conflict: expected v{expected_version}, live v{live_ver}"
                )
            target_row = self._conn.execute(
                "SELECT * FROM curate_versions WHERE version_id = ?", (target_version_id,)
            ).fetchone()
            if target_row is None:
                raise CurateStoreError(f"Target rollback version {target_version_id} not found")
            max_gen = int(self._conn.execute(
                "SELECT COALESCE(MAX(generation), 0) AS mg FROM curate_versions"
            ).fetchone()["mg"])
            new_gen = max_gen + 1
            self._conn.execute("UPDATE curate_versions SET is_active = 0 WHERE is_active = 1")
            self._conn.execute(
                "UPDATE curate_versions SET is_active = 1, generation = ?, note = ? WHERE version_id = ?",
                (new_gen, f"rollback-from-v{live_ver}", target_version_id),
            )
            restored = self._row_to_checkpoint(self._conn.execute(
                "SELECT * FROM curate_versions WHERE version_id = ?", (target_version_id,)
            ).fetchone())
            self._conn.execute("COMMIT")
            return RollbackResult(live_ver, target_version_id, live_gen, new_gen, restored)
        except Exception:
            self._conn.execute("ROLLBACK")
            raise
