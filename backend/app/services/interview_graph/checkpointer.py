"""Persistent LangGraph checkpointer lifecycle (PostgreSQL / SQLite / Memory).

Keeps checkpoint storage decoupled from business ORM sessions so graph superstep
checkpoints survive worker crashes and container restarts cleanly, while enforcing
single-writer claim_version fencing per thread_id.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
import re
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)

from app.config import settings
from app.services.interview_graph.runtime_context import (
    assert_claim_active,
    peek_runtime_context,
)

logger = logging.getLogger(__name__)


class StaleClaimError(RuntimeError):
    """Raised when a stale worker tries to write a checkpoint after losing claim_version."""


class FencedCheckpointer(BaseCheckpointSaver):
    """Proxy checkpointer enforcing single-writer serialization + claim_version fencing.

    Before every checkpoint write (put / put_writes), acquires a per-thread_id lock
    (process-local RLock + PostgreSQL advisory lock when backed by Postgres) and runs
    the invocation's claim_guard. A stale worker whose lease expired and was reclaimed
    by a newer claim_version is rejected BEFORE mutating the checkpoint thread.
    """

    def __init__(self, inner: BaseCheckpointSaver, *, pg_pool: Any = None) -> None:
        super().__init__(serde=inner.serde)
        self._inner = inner
        self._pg_pool = pg_pool
        self._locks_guard = threading.Lock()
        self._thread_locks: dict[str, threading.RLock] = {}

    @property
    def config_specs(self):
        return self._inner.config_specs

    def _get_thread_lock(self, thread_id: str) -> threading.RLock:
        key = thread_id or "__default__"
        with self._locks_guard:
            lock = self._thread_locks.get(key)
            if lock is None:
                # Bound map growth over very long process lifetimes.
                if len(self._thread_locks) > 4096:
                    self._thread_locks.clear()
                lock = threading.RLock()
                self._thread_locks[key] = lock
            return lock

    @contextmanager
    def _thread_write_lock(self, thread_id: str) -> Iterator[None]:
        proc_lock = self._get_thread_lock(thread_id)
        with proc_lock:
            if self._pg_pool is not None and thread_id:
                with self._pg_pool.connection() as conn:
                    conn.execute("SELECT pg_advisory_lock(hashtext(%s))", (thread_id,))
                    try:
                        yield
                    finally:
                        try:
                            conn.execute("SELECT pg_advisory_unlock(hashtext(%s))", (thread_id,))
                        except Exception:  # noqa: BLE001
                            logger.debug("pg_advisory_unlock failed thread_id=%s", thread_id, exc_info=True)
            else:
                yield

    def _assert_fenced(self, config: RunnableConfig) -> None:
        ctx = peek_runtime_context(config)
        assert_claim_active(ctx)

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return self._inner.get_tuple(config)

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        return self._inner.list(config, filter=filter, before=before, limit=limit)

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        thread_id = str(((config or {}).get("configurable") or {}).get("thread_id") or "")
        with self._thread_write_lock(thread_id):
            self._assert_fenced(config)
            return self._inner.put(config, checkpoint, metadata, new_versions)

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        thread_id = str(((config or {}).get("configurable") or {}).get("thread_id") or "")
        with self._thread_write_lock(thread_id):
            self._assert_fenced(config)
            return self._inner.put_writes(config, writes, task_id, task_path)

    def delete_thread(self, thread_id: str) -> None:
        with self._thread_write_lock(thread_id):
            self._inner.delete_thread(thread_id)
        with self._locks_guard:
            self._thread_locks.pop(thread_id, None)

    def discover_session_threads(
        self,
        session_id: int,
        known_thread_ids: Iterable[str] = (),
    ) -> list[str]:
        """Discover all LangGraph thread_ids belonging to a specific session_id."""
        sid = int(session_id)
        if sid <= 0:
            raise ValueError(f"invalid session_id: {session_id}")
        found: set[str] = {str(t).strip() for t in known_thread_ids if str(t or "").strip()}
        pattern = re.compile(rf"^[A-Za-z0-9_-]+:{sid}(?::|$)")
        like_patterns = (
            f"create:{sid}:%",
            f"answer:{sid}:%",
            f"code:{sid}:%",
            f"abandon:{sid}:%",
            f"%:{sid}:%",
        )

        if self._pg_pool is not None:
            with self._pg_pool.connection() as conn:
                for table in ("checkpoints", "checkpoint_blobs", "checkpoint_writes"):
                    rows = conn.execute(
                        f"SELECT DISTINCT thread_id FROM {table} "
                        "WHERE thread_id LIKE %s OR thread_id LIKE %s OR thread_id LIKE %s "
                        "OR thread_id LIKE %s OR thread_id LIKE %s",
                        like_patterns,
                    ).fetchall()
                    for row in rows:
                        tid = row["thread_id"] if isinstance(row, dict) else row[0]
                        tid_s = str(tid or "").strip()
                        if tid_s and pattern.match(tid_s):
                            found.add(tid_s)
        elif hasattr(self._inner, "conn") and hasattr(self._inner, "cursor"):
            with self._inner.cursor() as cur:
                for table in ("checkpoints", "writes"):
                    rows = cur.execute(
                        f"SELECT DISTINCT thread_id FROM {table} "
                        "WHERE thread_id LIKE ? OR thread_id LIKE ? OR thread_id LIKE ? "
                        "OR thread_id LIKE ? OR thread_id LIKE ?",
                        like_patterns,
                    ).fetchall()
                    for row in rows:
                        tid_s = str((row[0] if row else "") or "").strip()
                        if tid_s and pattern.match(tid_s):
                            found.add(tid_s)
        else:
            storage = getattr(self._inner, "storage", None)
            if isinstance(storage, dict):
                for key in list(storage.keys()):
                    tid_s = str(key or "").strip()
                    if tid_s and pattern.match(tid_s):
                        found.add(tid_s)
            for attr in ("writes", "blobs"):
                mapping = getattr(self._inner, attr, None)
                if isinstance(mapping, dict):
                    for key in list(mapping.keys()):
                        tid = key[0] if isinstance(key, tuple) and key else key
                        tid_s = str(tid or "").strip()
                        if tid_s and pattern.match(tid_s):
                            found.add(tid_s)

        return sorted(found)

    def delete_session_threads(
        self,
        session_id: int,
        known_thread_ids: Iterable[str] = (),
    ) -> list[str]:
        """Targeted deletion of every LangGraph checkpoint thread owned by session_id."""
        thread_ids = self.discover_session_threads(session_id, known_thread_ids)
        for tid in thread_ids:
            self.delete_thread(tid)
        return thread_ids

    def get_next_version(self, current: str | None, channel: None) -> str:
        return self._inner.get_next_version(current, channel)


_lock = threading.RLock()
_saver: Any = None
_pool: Any = None
_sqlite_conn: sqlite3.Connection | None = None
_active_backend: str = ""
_active_dsn: str = ""


def _normalize_pg_dsn(url: str) -> str:
    dsn = str(url or "").strip()
    if dsn.startswith("postgresql+psycopg2://"):
        return "postgresql://" + dsn[len("postgresql+psycopg2://") :]
    if dsn.startswith("postgresql+psycopg://"):
        return "postgresql://" + dsn[len("postgresql+psycopg://") :]
    return dsn


def _resolve_sqlite_path(url: str) -> str:
    raw = str(url or "").strip()
    if raw.startswith("sqlite:///"):
        db_file = Path(raw[len("sqlite:///") :])
        if not db_file.is_absolute():
            db_file = Path(__file__).resolve().parents[3] / db_file
        cp_file = db_file.with_name(db_file.stem + "_lg_checkpoints.sqlite")
        cp_file.parent.mkdir(parents=True, exist_ok=True)
        return str(cp_file)
    return ":memory:"


def get_checkpointer() -> Any:
    """Return a singleton fenced LangGraph checkpointer configured for the current database."""
    global _saver, _pool, _sqlite_conn, _active_backend, _active_dsn
    with _lock:
        backend = (settings.langgraph_checkpoint_backend or "auto").strip().lower()
        db_url = str(settings.database_url or "")
        desired_dsn = db_url if backend == "auto" else f"{backend}:{db_url}"
        if _saver is not None and _active_dsn == desired_dsn:
            return _saver
        if _saver is not None:
            close_checkpointer()

        if backend == "auto":
            if db_url.startswith("postgresql"):
                backend = "postgres"
            elif db_url.startswith("sqlite"):
                backend = "sqlite"
            else:
                backend = "memory"

        if backend == "postgres":
            from langgraph.checkpoint.postgres import PostgresSaver
            from psycopg.rows import dict_row
            from psycopg_pool import ConnectionPool

            dsn = _normalize_pg_dsn(db_url)
            pool = ConnectionPool(
                conninfo=dsn,
                min_size=1,
                max_size=16,
                kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
            )
            saver = PostgresSaver(pool)
            saver.setup()
            _pool = pool
            _saver = FencedCheckpointer(saver, pg_pool=pool)
            _active_backend = "postgres"
            _active_dsn = desired_dsn
            logger.info("LangGraph PostgresSaver initialized (fenced)")
            return _saver

        if backend == "sqlite":
            from langgraph.checkpoint.sqlite import SqliteSaver

            cp_path = _resolve_sqlite_path(db_url)
            conn = sqlite3.connect(cp_path, check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=30000")
            saver = SqliteSaver(conn)
            saver.setup()
            _sqlite_conn = conn
            _saver = FencedCheckpointer(saver)
            _active_backend = "sqlite"
            _active_dsn = desired_dsn
            logger.info("LangGraph SqliteSaver initialized (fenced) path=%s", cp_path)
            return _saver

        from langgraph.checkpoint.memory import MemorySaver

        _saver = FencedCheckpointer(MemorySaver())
        _active_backend = "memory"
        _active_dsn = desired_dsn
        logger.info("LangGraph MemorySaver initialized (fenced)")
        return _saver


def close_checkpointer() -> None:
    """Release checkpointer connections cleanly on shutdown or test teardown."""
    global _saver, _pool, _sqlite_conn, _active_backend, _active_dsn
    with _lock:
        if _pool is not None:
            try:
                _pool.close()
            except Exception:  # noqa: BLE001
                logger.debug("checkpointer pool close failed", exc_info=True)
            _pool = None
        if _sqlite_conn is not None:
            try:
                _sqlite_conn.close()
            except Exception:  # noqa: BLE001
                logger.debug("checkpointer sqlite close failed", exc_info=True)
            _sqlite_conn = None
        _saver = None
        _active_backend = ""
        _active_dsn = ""


def inspect_thread_checkpoint(thread_id: str) -> dict[str, Any]:
    """Return latest checkpoint summary and serialized byte size for observability/auditing."""
    saver = get_checkpointer()
    config = {"configurable": {"thread_id": thread_id}}
    tup = saver.get_tuple(config)
    if tup is None:
        return {"exists": False, "backend": _active_backend, "bytes": 0, "channels": []}
    cp = tup.checkpoint or {}
    channels = cp.get("channel_values") or {}
    serialized = json.dumps(channels, ensure_ascii=False, default=str).encode("utf-8")
    return {
        "exists": True,
        "backend": _active_backend,
        "checkpoint_id": cp.get("id"),
        "bytes": len(serialized),
        "channels": sorted(channels.keys()),
        "channel_bytes": {
            k: len(json.dumps(v, ensure_ascii=False, default=str).encode("utf-8"))
            for k, v in channels.items()
        },
    }


def delete_session_checkpoints(
    session_id: int,
    known_thread_ids: Iterable[str] = (),
) -> dict[str, Any]:
    """Delete all LangGraph checkpoints (create + turn + recovery threads) for session_id."""
    saver = get_checkpointer()
    deleted = saver.delete_session_threads(session_id, known_thread_ids)
    return {
        "backend": _active_backend or "unknown",
        "deleted_thread_ids": deleted,
        "count": len(deleted),
    }
