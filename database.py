"""Thread-safe database layer supporting Turso (libSQL HTTP v2 pipeline) with local SQLite fallback."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from pathlib import Path
from typing import Any, Optional

import httpx

DB_PATH = Path(__file__).resolve().parent / "nightwatch.db"

_SCHEMA_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS camera_configs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        protocol TEXT NOT NULL,
        ip TEXT DEFAULT '',
        port INTEGER DEFAULT 554,
        stream_path TEXT DEFAULT '',
        masked_url TEXT NOT NULL,
        encrypted_url TEXT NOT NULL,
        encrypted_username TEXT DEFAULT '',
        encrypted_password TEXT DEFAULT '',
        is_active INTEGER DEFAULT 0,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS zones (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        zone_type TEXT NOT NULL DEFAULT 'polygon',
        points_json TEXT NOT NULL,
        direction TEXT DEFAULT 'both',
        enabled INTEGER NOT NULL DEFAULT 1,
        color TEXT DEFAULT '#facc15',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS events (
        id TEXT PRIMARY KEY,
        event_type TEXT NOT NULL,
        camera_name TEXT NOT NULL,
        camera_ip TEXT NOT NULL,
        zone_name TEXT DEFAULT '',
        track_id INTEGER,
        object_class TEXT NOT NULL,
        confidence REAL NOT NULL,
        status TEXT NOT NULL,
        alert_message TEXT NOT NULL,
        snapshot_annotated TEXT DEFAULT '',
        snapshot_crop TEXT DEFAULT '',
        clip_file TEXT DEFAULT '',
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_events_created_at ON events(created_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type)",
    """
    CREATE TABLE IF NOT EXISTS app_settings (
        key TEXT PRIMARY KEY,
        value_json TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
]


def _encode_hrana_arg(val: Any) -> dict[str, Any]:
    if val is None:
        return {"type": "null"}
    if isinstance(val, bool):
        return {"type": "integer", "value": "1" if val else "0"}
    if isinstance(val, int):
        return {"type": "integer", "value": str(val)}
    if isinstance(val, float):
        return {"type": "float", "value": val}
    return {"type": "text", "value": str(val)}


def _decode_hrana_cell(cell: dict[str, Any]) -> Any:
    ctype = cell.get("type")
    if ctype == "null":
        return None
    if ctype == "integer":
        return int(cell["value"])
    if ctype == "float":
        return float(cell["value"])
    if ctype == "text":
        return str(cell["value"])
    if ctype == "blob":
        return cell.get("base64")
    return cell.get("value")


class Database:
    """Unified thread-safe database client for Turso cloud libSQL and local SQLite."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()

        raw_turso_url = os.getenv("TURSO_DATABASE_URL", "").strip()
        turso_token = os.getenv("TURSO_AUTH_TOKEN", "").strip()

        self._use_turso = bool(raw_turso_url)
        self._turso_endpoint = ""
        self._turso_token = turso_token
        self._http: Optional[httpx.Client] = None
        self.last_error: str = ""

        if self._use_turso:
            base = raw_turso_url.rstrip("/")
            if base.startswith("libsql://"):
                base = "https://" + base[len("libsql://") :]
            elif base.startswith("wss://"):
                base = "https://" + base[len("wss://") :]
            elif base.startswith("ws://"):
                base = "http://" + base[len("ws://") :]
            self._turso_endpoint = f"{base}/v2/pipeline"
            self._http = httpx.Client(
                timeout=httpx.Timeout(connect=8.0, read=15.0, write=10.0, pool=8.0),
                headers={
                    "Authorization": f"Bearer {self._turso_token}",
                    "Content-Type": "application/json",
                },
            )

        self._init_schema()

    @property
    def backend_name(self) -> str:
        return "turso" if self._use_turso else "sqlite"

    def _connect_sqlite(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _turso_pipeline(self, statements: list[tuple[str, tuple[Any, ...]]]) -> list[dict[str, Any]]:
        if not self._http or not self._turso_endpoint:
            raise RuntimeError("Turso HTTP client is not initialized")
        requests_payload: list[dict[str, Any]] = []
        for sql, params in statements:
            stmt: dict[str, Any] = {"sql": sql}
            if params:
                stmt["args"] = [_encode_hrana_arg(v) for v in params]
            requests_payload.append({"type": "execute", "stmt": stmt})
        requests_payload.append({"type": "close"})

        resp = self._http.post(self._turso_endpoint, json={"requests": requests_payload})
        resp.raise_for_status()
        data = resp.json()

        results: list[dict[str, Any]] = []
        for item in data.get("results", []):
            if item.get("type") == "error":
                err = item.get("error", {})
                raise RuntimeError(f"Turso SQL error: {err.get('message', err)}")
            response_obj = item.get("response", {})
            if response_obj.get("type") == "execute":
                results.append(response_obj.get("result", {}))
        self.last_error = ""
        return results

    def _init_schema(self) -> None:
        with self._lock:
            if self._use_turso:
                try:
                    self._turso_pipeline([(stmt, ()) for stmt in _SCHEMA_STATEMENTS])
                except Exception as exc:
                    self.last_error = str(exc)
                    # Do not crash app startup if Turso is temporarily unreachable
                return

            conn = self._connect_sqlite()
            try:
                for stmt in _SCHEMA_STATEMENTS:
                    conn.execute(stmt)
                conn.commit()
            finally:
                conn.close()

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        with self._lock:
            if self._use_turso:
                self._turso_pipeline([(sql, params)])
                return
            conn = self._connect_sqlite()
            try:
                conn.execute(sql, params)
                conn.commit()
            finally:
                conn.close()

    def fetch_one(self, sql: str, params: tuple[Any, ...] = ()) -> Optional[dict[str, Any]]:
        rows = self.fetch_all(sql, params)
        return rows[0] if rows else None

    def fetch_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self._lock:
            if self._use_turso:
                results = self._turso_pipeline([(sql, params)])
                if not results:
                    return []
                res = results[0]
                col_names = [c.get("name", f"col_{i}") for i, c in enumerate(res.get("cols", []))]
                out: list[dict[str, Any]] = []
                for row_cells in res.get("rows", []):
                    out.append({col_names[i]: _decode_hrana_cell(cell) for i, cell in enumerate(row_cells)})
                return out

            conn = self._connect_sqlite()
            try:
                rows = conn.execute(sql, params).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    def get_setting(self, key: str, default: Any = None) -> Any:
        try:
            row = self.fetch_one("SELECT value_json FROM app_settings WHERE key = ?", (key,))
        except Exception:
            return default
        if not row:
            return default
        try:
            return json.loads(row["value_json"])
        except Exception:
            return default

    def set_setting(self, key: str, value: Any, updated_at: str) -> None:
        self.execute(
            """
            INSERT INTO app_settings (key, value_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
            """,
            (key, json.dumps(value), updated_at),
        )


db = Database()
