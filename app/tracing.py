import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from typing import Iterator
from app.config import settings


def init_trace_db(db_path: str | None = None) -> None:
    path = db_path or settings.trace_db_path
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS spans (
                span_id TEXT PRIMARY KEY,
                trace_id TEXT NOT NULL,
                name TEXT NOT NULL,
                started_at REAL NOT NULL,
                duration_ms REAL NOT NULL,
                status TEXT NOT NULL,
                metadata_json TEXT NOT NULL
            )
            """
        )
        conn.commit()


@contextmanager
def trace_span(name: str, trace_id: str | None = None, metadata: dict | None = None) -> Iterator[dict]:
    init_trace_db()
    tid = trace_id or uuid.uuid4().hex[:12]
    sid = uuid.uuid4().hex[:12]
    meta = dict(metadata or {})
    t0 = time.perf_counter()
    status = "ok"
    try:
        yield meta
    except Exception as exc:
        status = "error"
        meta["error"] = str(exc)
        raise
    finally:
        duration_ms = (time.perf_counter() - t0) * 1000.0
        with sqlite3.connect(settings.trace_db_path) as conn:
            conn.execute(
                "INSERT INTO spans VALUES (?, ?, ?, ?, ?, ?, ?)",
                (sid, tid, name, time.time(), round(duration_ms, 2), status, json.dumps(meta)),
            )
            conn.commit()
