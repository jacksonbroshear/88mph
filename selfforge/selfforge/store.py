"""SQLite persistence: the telemetry store and the loop's long-lived state.

One database holds raw execution events, tagged episodes, failure clusters
with their attempted-vs-solved history, model versions and cycle records.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
    id TEXT PRIMARY KEY,
    goal TEXT NOT NULL,              -- JSON Goal
    status TEXT NOT NULL,            -- running | success | failure
    model_version TEXT,
    started_at REAL NOT NULL,
    ended_at REAL,
    analyzed INTEGER NOT NULL DEFAULT 0,
    cluster_id TEXT,
    analysis TEXT                    -- JSON FailureAnalysis
);
CREATE INDEX IF NOT EXISTS episodes_status ON episodes(status, analyzed);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    episode_id TEXT NOT NULL,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,              -- command | syscall | file_op | agent | goal_check
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_episode ON events(episode_id, id);

CREATE TABLE IF NOT EXISTS clusters (
    id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    category TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    centroid TEXT NOT NULL,          -- JSON vector
    size INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'open',  -- open | solved | abandoned
    attempts INTEGER NOT NULL DEFAULT 0,
    reopens INTEGER NOT NULL DEFAULT 0,
    last_attempt_at REAL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cluster_id TEXT NOT NULL,
    cycle_id TEXT NOT NULL,
    started_at REAL NOT NULL,
    ended_at REAL,
    outcome TEXT,                    -- solved | not_solved | regressed | error | already_solved
    details TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS model_versions (
    id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    parent TEXT,
    artifact_path TEXT,
    manifest_sha256 TEXT,
    status TEXT NOT NULL,            -- candidate | active | retired | rejected
    metrics TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS cycles (
    id TEXT PRIMARY KEY,
    started_at REAL NOT NULL,
    ended_at REAL,
    trigger TEXT NOT NULL,
    status TEXT NOT NULL,            -- running | completed | failed
    summary TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class Store:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA busy_timeout=10000")
            self._conn.executescript(SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def _all(self, sql: str, args: tuple = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, args).fetchall()]

    def _one(self, sql: str, args: tuple = ()) -> dict[str, Any] | None:
        rows = self._all(sql, args)
        return rows[0] if rows else None

    def _exec(self, sql: str, args: tuple = ()) -> None:
        with self._lock:
            self._conn.execute(sql, args)

    # ---- episodes & events -------------------------------------------------

    def create_episode(self, goal: dict, model_version: str | None) -> str:
        eid = new_id("ep")
        self._exec(
            "INSERT INTO episodes(id, goal, status, model_version, started_at) VALUES (?,?,?,?,?)",
            (eid, json.dumps(goal), "running", model_version, time.time()),
        )
        return eid

    def finish_episode(self, episode_id: str, status: str) -> None:
        assert status in ("success", "failure")
        self._exec(
            "UPDATE episodes SET status=?, ended_at=? WHERE id=?", (status, time.time(), episode_id)
        )

    def add_events(self, episode_id: str, events: list[tuple[str, dict]]) -> None:
        now = time.time()
        with self.tx() as conn:
            conn.executemany(
                "INSERT INTO events(episode_id, ts, kind, payload) VALUES (?,?,?,?)",
                [(episode_id, now, kind, json.dumps(payload)) for kind, payload in events],
            )

    def get_episode(self, episode_id: str) -> dict | None:
        return self._decode_episode(self._one("SELECT * FROM episodes WHERE id=?", (episode_id,)))

    def get_events(self, episode_id: str, kinds: tuple[str, ...] | None = None) -> list[dict]:
        sql, args = "SELECT * FROM events WHERE episode_id=?", [episode_id]
        if kinds:
            sql += f" AND kind IN ({','.join('?' * len(kinds))})"
            args += list(kinds)
        rows = self._all(sql + " ORDER BY id", tuple(args))
        for r in rows:
            r["payload"] = json.loads(r["payload"])
        return rows

    def list_episodes(
        self, status: str | None = None, analyzed: bool | None = None, limit: int | None = None
    ) -> list[dict]:
        sql, args, where = "SELECT * FROM episodes", [], []
        if status:
            where.append("status=?")
            args.append(status)
        if analyzed is not None:
            where.append("analyzed=?")
            args.append(int(analyzed))
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY started_at DESC"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return [self._decode_episode(r) for r in self._all(sql, tuple(args))]

    def count_episodes(self, status: str, analyzed: bool | None = None) -> int:
        sql, args = "SELECT COUNT(*) AS n FROM episodes WHERE status=?", [status]
        if analyzed is not None:
            sql += " AND analyzed=?"
            args.append(int(analyzed))
        return self._one(sql, tuple(args))["n"]

    def mark_analyzed(self, episode_id: str, cluster_id: str | None, analysis: dict) -> None:
        self._exec(
            "UPDATE episodes SET analyzed=1, cluster_id=?, analysis=? WHERE id=?",
            (cluster_id, json.dumps(analysis), episode_id),
        )

    @staticmethod
    def _decode_episode(row: dict | None) -> dict | None:
        if row is None:
            return None
        row["goal"] = json.loads(row["goal"])
        row["analysis"] = json.loads(row["analysis"]) if row["analysis"] else None
        return row

    # ---- clusters & attempts -----------------------------------------------

    def upsert_cluster(self, cluster: dict) -> None:
        now = time.time()
        with self.tx() as conn:
            conn.execute(
                """INSERT INTO clusters(id, label, category, description, centroid, size,
                                         created_at, updated_at)
                   VALUES (:id, :label, :category, :description, :centroid, :size, :now, :now)
                   ON CONFLICT(id) DO UPDATE SET label=:label, category=:category,
                       description=:description, centroid=:centroid, size=:size, updated_at=:now""",
                {**cluster, "centroid": json.dumps(cluster["centroid"]), "now": now},
            )

    def list_clusters(self, status: str | None = None) -> list[dict]:
        if status:
            rows = self._all("SELECT * FROM clusters WHERE status=? ORDER BY size DESC", (status,))
        else:
            rows = self._all("SELECT * FROM clusters ORDER BY size DESC")
        for r in rows:
            r["centroid"] = json.loads(r["centroid"])
        return rows

    def get_cluster(self, cluster_id: str) -> dict | None:
        row = self._one("SELECT * FROM clusters WHERE id=?", (cluster_id,))
        if row:
            row["centroid"] = json.loads(row["centroid"])
        return row

    def set_cluster_status(self, cluster_id: str, status: str, reopen: bool = False) -> None:
        self._exec(
            "UPDATE clusters SET status=?, reopens=reopens+?, attempts=CASE WHEN ? THEN 0 ELSE attempts END,"
            " updated_at=? WHERE id=?",
            (status, int(reopen), int(reopen), time.time(), cluster_id),
        )

    def cluster_episodes(self, cluster_id: str, limit: int = 50) -> list[dict]:
        rows = self._all(
            "SELECT * FROM episodes WHERE cluster_id=? ORDER BY started_at DESC LIMIT ?",
            (cluster_id, limit),
        )
        return [self._decode_episode(r) for r in rows]

    def begin_attempt(self, cluster_id: str, cycle_id: str) -> int:
        now = time.time()
        with self.tx() as conn:
            cur = conn.execute(
                "INSERT INTO attempts(cluster_id, cycle_id, started_at) VALUES (?,?,?)",
                (cluster_id, cycle_id, now),
            )
            conn.execute(
                "UPDATE clusters SET attempts=attempts+1, last_attempt_at=?, updated_at=? WHERE id=?",
                (now, now, cluster_id),
            )
            return cur.lastrowid

    def end_attempt(self, attempt_id: int, outcome: str, details: dict) -> None:
        self._exec(
            "UPDATE attempts SET ended_at=?, outcome=?, details=? WHERE id=?",
            (time.time(), outcome, json.dumps(details), attempt_id),
        )

    def list_attempts(self, cluster_id: str | None = None) -> list[dict]:
        if cluster_id:
            rows = self._all("SELECT * FROM attempts WHERE cluster_id=? ORDER BY id", (cluster_id,))
        else:
            rows = self._all("SELECT * FROM attempts ORDER BY id")
        for r in rows:
            r["details"] = json.loads(r["details"])
        return rows

    # ---- model versions ------------------------------------------------------

    def add_model_version(
        self, version_id: str, parent: str | None, artifact_path: str | None,
        manifest_sha256: str | None, status: str = "candidate", metrics: dict | None = None,
    ) -> None:
        self._exec(
            "INSERT INTO model_versions(id, created_at, parent, artifact_path, manifest_sha256,"
            " status, metrics) VALUES (?,?,?,?,?,?,?)",
            (version_id, time.time(), parent, artifact_path, manifest_sha256, status,
             json.dumps(metrics or {})),
        )

    def get_model_version(self, version_id: str) -> dict | None:
        row = self._one("SELECT * FROM model_versions WHERE id=?", (version_id,))
        if row:
            row["metrics"] = json.loads(row["metrics"])
        return row

    def active_model_version(self) -> dict | None:
        row = self._one(
            "SELECT * FROM model_versions WHERE status='active' ORDER BY created_at DESC LIMIT 1"
        )
        if row:
            row["metrics"] = json.loads(row["metrics"])
        return row

    def list_model_versions(self) -> list[dict]:
        rows = self._all("SELECT * FROM model_versions ORDER BY created_at")
        for r in rows:
            r["metrics"] = json.loads(r["metrics"])
        return rows

    def set_model_status(self, version_id: str, status: str, metrics: dict | None = None) -> None:
        with self.tx() as conn:
            if metrics is not None:
                conn.execute(
                    "UPDATE model_versions SET status=?, metrics=? WHERE id=?",
                    (status, json.dumps(metrics), version_id),
                )
            else:
                conn.execute("UPDATE model_versions SET status=? WHERE id=?", (status, version_id))

    def activate_model_version(self, version_id: str) -> None:
        """Atomically retire the current active version and activate a new one."""
        with self.tx() as conn:
            conn.execute("UPDATE model_versions SET status='retired' WHERE status='active'")
            conn.execute("UPDATE model_versions SET status='active' WHERE id=?", (version_id,))

    # ---- cycles & kv ---------------------------------------------------------

    def begin_cycle(self, trigger: str) -> str:
        cid = new_id("cyc")
        self._exec(
            "INSERT INTO cycles(id, started_at, trigger, status) VALUES (?,?,?,?)",
            (cid, time.time(), trigger, "running"),
        )
        return cid

    def end_cycle(self, cycle_id: str, status: str, summary: dict) -> None:
        self._exec(
            "UPDATE cycles SET ended_at=?, status=?, summary=? WHERE id=?",
            (time.time(), status, json.dumps(summary), cycle_id),
        )

    def list_cycles(self, limit: int = 20) -> list[dict]:
        rows = self._all("SELECT * FROM cycles ORDER BY started_at DESC LIMIT ?", (limit,))
        for r in rows:
            r["summary"] = json.loads(r["summary"])
        return rows

    def kv_get(self, key: str, default: Any = None) -> Any:
        row = self._one("SELECT value FROM kv WHERE key=?", (key,))
        return json.loads(row["value"]) if row else default

    def kv_set(self, key: str, value: Any) -> None:
        self._exec(
            "INSERT INTO kv(key, value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, json.dumps(value)),
        )
