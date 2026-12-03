from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from model_ops.config import READY_TIMEOUT, WINDOW_SIZE
from model_ops.schema import Label


class UnknownPrediction(ValueError):
    pass


class LabelConflict(ValueError):
    pass


class StaleActivation(RuntimeError):
    pass


@dataclass(frozen=True)
class Activation:
    id: int
    version: int
    previous_id: int | None
    operation_key: str
    reason: str
    status: str
    deadline: datetime


ACTIVATION_FIELDS = "id, version, previous_id, operation_key, reason, status, deadline"


class Store:
    def __init__(self, url: str):
        self.url = url

    def connect(self, *, autocommit: bool = False):
        return psycopg.connect(
            self.url, row_factory=dict_row, connect_timeout=3, autocommit=autocommit
        )

    @contextmanager
    def lock(self, name: str) -> Iterator[None]:
        with self.connect(autocommit=True) as conn:
            conn.execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", (name,))
            yield

    def _activation(self, conn, activation_id: int | None) -> Activation | None:
        if activation_id is None:
            return None
        row = conn.execute(
            f"SELECT {ACTIVATION_FIELDS} FROM activations WHERE id = %s", (activation_id,)
        ).fetchone()
        return Activation(**row)

    def activation(self, activation_id: int) -> Activation:
        with self.connect() as conn:
            return self._activation(conn, activation_id)

    def _active_id(self, conn, *, lock: bool = False) -> int | None:
        query = "SELECT activation_id FROM active_model WHERE singleton"
        if lock:
            query += " FOR UPDATE"
        return conn.execute(query).fetchone()["activation_id"]

    def active(self) -> Activation | None:
        with self.connect() as conn:
            return self._activation(conn, self._active_id(conn))

    def operation(self, key: str) -> Activation | None:
        with self.connect() as conn:
            row = conn.execute(
                f"SELECT {ACTIVATION_FIELDS} FROM activations WHERE operation_key = %s", (key,)
            ).fetchone()
            return Activation(**row) if row else None

    def _insert_activation(
        self, conn, version: int, previous_id: int | None, key: str, reason: str, status: str
    ) -> Activation:
        row = conn.execute(
            f"""
            INSERT INTO activations (version, previous_id, operation_key, reason, status, deadline)
            VALUES (%s, %s, %s, %s, %s, now() + %s * interval '1 second')
            RETURNING {ACTIVATION_FIELDS}
            """,
            (version, previous_id, key, reason, status, READY_TIMEOUT),
        ).fetchone()
        conn.execute("UPDATE active_model SET activation_id = %s WHERE singleton", (row["id"],))
        return Activation(**row)

    def activate(
        self, version: int, expected_id: int | None, key: str, reason: str
    ) -> Activation | None:
        with self.connect() as conn:
            active_id = self._active_id(conn, lock=True)
            existing = conn.execute(
                f"SELECT {ACTIVATION_FIELDS} FROM activations WHERE operation_key = %s", (key,)
            ).fetchone()
            if existing:
                return Activation(**existing)
            if active_id != expected_id:
                return None
            active = self._activation(conn, active_id)
            if active and active.status != "healthy":
                return None
            return self._insert_activation(conn, version, active_id, key, reason, "pending")

    def confirm(self, expected_id: int) -> bool:
        with self.connect() as conn:
            if self._active_id(conn, lock=True) != expected_id:
                return False
            updated = conn.execute(
                "UPDATE activations SET status = 'healthy' "
                "WHERE id = %s AND status = 'pending' AND deadline > clock_timestamp()",
                (expected_id,),
            )
            return updated.rowcount == 1

    def rollback(
        self, expected_id: int, reason: str, *, pending_only: bool = False
    ) -> Activation | None:
        with self.connect() as conn:
            if self._active_id(conn, lock=True) != expected_id:
                return None
            active = self._activation(conn, expected_id)
            if pending_only and active.status != "pending":
                return None
            if active.previous_id is None:
                if active.status == "pending":
                    conn.execute(
                        "UPDATE activations SET status = 'failed' WHERE id = %s", (active.id,)
                    )
                    conn.execute("UPDATE active_model SET activation_id = NULL WHERE singleton")
                return None
            previous = self._activation(conn, active.previous_id)
            conn.execute("UPDATE activations SET status = 'failed' WHERE id = %s", (active.id,))
            return self._insert_activation(
                conn,
                previous.version,
                previous.previous_id,
                f"rollback:{active.id}",
                reason,
                "healthy",
            )

    def save_prediction(
        self, prediction_id: UUID, activation: Activation, features: dict, probability: float
    ) -> None:
        with self.connect() as conn:
            # Commit prediction IDs in order within each activation so windows cannot miss a row.
            current = conn.execute(
                "SELECT status FROM activations WHERE id = %s FOR NO KEY UPDATE", (activation.id,)
            ).fetchone()
            if current["status"] == "failed":
                raise StaleActivation("The serving activation has been rolled back")
            conn.execute(
                """
                INSERT INTO predictions (prediction_id, activation_id, features, probability)
                VALUES (%s, %s, %s, %s)
                """,
                (prediction_id, activation.id, Jsonb(features), probability),
            )

    def save_labels(self, labels: list[Label]) -> int:
        unique: dict[UUID, int] = {}
        for label in labels:
            if unique.setdefault(label.prediction_id, label.churn) != label.churn:
                raise LabelConflict(f"Conflicting labels for {label.prediction_id}")
        with self.connect() as conn:
            known = conn.execute(
                "SELECT prediction_id FROM predictions WHERE prediction_id = ANY(%s)",
                (list(unique),),
            ).fetchall()
            missing = unique.keys() - {row["prediction_id"] for row in known}
            if missing:
                raise UnknownPrediction(f"Unknown prediction ID {min(missing)}")
            for prediction_id, churn in sorted(unique.items()):
                row = conn.execute(
                    """
                    INSERT INTO labels (prediction_id, churn) VALUES (%s, %s)
                    ON CONFLICT (prediction_id) DO UPDATE SET churn = labels.churn
                    WHERE labels.churn = EXCLUDED.churn
                    RETURNING prediction_id
                    """,
                    (prediction_id, churn),
                ).fetchone()
                if row is None:
                    raise LabelConflict(f"Conflicting label for {prediction_id}")
        return len(unique)

    def close_windows(self, activation_id: int) -> None:
        with self.connect() as conn:
            conn.execute(
                "SELECT id FROM activations WHERE id = %s FOR NO KEY UPDATE", (activation_id,)
            )
            cursor = conn.execute(
                "SELECT COALESCE(max(last_event), 0) AS cursor FROM monitoring_windows "
                "WHERE activation_id = %s",
                (activation_id,),
            ).fetchone()["cursor"]
            pending = conn.execute(
                "SELECT id FROM predictions WHERE activation_id = %s AND id > %s ORDER BY id",
                (activation_id, cursor),
            ).fetchall()
            with conn.cursor() as cursor:
                cursor.executemany(
                    "INSERT INTO monitoring_windows (activation_id, first_event, last_event) "
                    "VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                    [
                        (activation_id, pending[end - WINDOW_SIZE]["id"], pending[end - 1]["id"])
                        for end in range(WINDOW_SIZE, len(pending) + 1, WINDOW_SIZE)
                    ],
                )

    def windows(self, activation_id: int) -> list[dict]:
        with self.connect() as conn:
            return conn.execute(
                "SELECT * FROM monitoring_windows WHERE activation_id = %s ORDER BY first_event",
                (activation_id,),
            ).fetchall()

    def window_rows(self, window: dict) -> list[dict]:
        with self.connect() as conn:
            return conn.execute(
                """
                SELECT p.prediction_id, p.features, p.probability, l.churn
                FROM predictions p LEFT JOIN labels l USING (prediction_id)
                WHERE p.activation_id = %s AND p.id BETWEEN %s AND %s ORDER BY p.id
                """,
                (window["activation_id"], window["first_event"], window["last_event"]),
            ).fetchall()

    def record_report(self, window_id: int, report: dict) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE monitoring_windows SET report = %s, updated_at = now() "
                "WHERE id = %s AND report IS NULL",
                (Jsonb(report), window_id),
            )

    def record_quality(self, window_id: int, quality: dict) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE monitoring_windows SET quality = %s, updated_at = now() "
                "WHERE id = %s AND quality IS NULL",
                (Jsonb(quality), window_id),
            )

    def retraining_job(self, key: str, activation_id: int, prediction_ids: list[UUID]) -> dict:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO retraining_jobs (key, activation_id, prediction_ids) "
                "VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                (key, activation_id, prediction_ids),
            )
            return conn.execute("SELECT * FROM retraining_jobs WHERE key = %s", (key,)).fetchone()

    def pending_jobs(self) -> list[dict]:
        with self.connect() as conn:
            return conn.execute(
                "SELECT * FROM retraining_jobs WHERE result IS NULL ORDER BY key",
            ).fetchall()

    def reserved_jobs(self, activation_id: int) -> set[str]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT key FROM retraining_jobs WHERE activation_id = %s", (activation_id,)
            ).fetchall()
            return {row["key"] for row in rows}

    def job_rows(self, prediction_ids: list[UUID]) -> list[dict]:
        with self.connect() as conn:
            return conn.execute(
                "SELECT p.features, l.churn FROM predictions p JOIN labels l USING (prediction_id) "
                "WHERE p.prediction_id = ANY(%s) ORDER BY p.id",
                (prediction_ids,),
            ).fetchall()

    def finish_job(self, key: str, result: dict) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE retraining_jobs SET result = %s WHERE key = %s AND result IS NULL",
                (Jsonb(result), key),
            )

    def monitoring_metrics(self) -> dict:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT w.report, w.quality, extract(epoch FROM w.updated_at) AS updated_at,
                    (SELECT count(*) FROM predictions p JOIN labels l USING (prediction_id)
                     WHERE p.activation_id = w.activation_id
                       AND p.id BETWEEN w.first_event AND w.last_event) AS labeled
                FROM monitoring_windows w JOIN active_model a ON a.activation_id = w.activation_id
                WHERE w.report IS NOT NULL ORDER BY w.last_event DESC LIMIT 1
                """
            ).fetchone()
            return row or {}
