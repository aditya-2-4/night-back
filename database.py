"""Thread-safe SQLite database layer for NightWatch AI."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Optional

DB_PATH = Path(__file__).resolve().parent / "nightwatch.db"


class Database:
    """Thread-safe SQLite wrapper using WAL mode."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(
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
                    );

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
                    );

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
                    );

                    CREATE INDEX IF NOT EXISTS idx_events_created_at ON events(created_at DESC);
                    CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type);

                    CREATE TABLE IF NOT EXISTS app_settings (
                        key TEXT PRIMARY KEY,
                        value_json TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(sql, params)
                conn.commit()
            finally:
                conn.close()

    def fetch_one(self, sql: str, params: tuple[Any, ...] = ()) -> Optional[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(sql, params).fetchone()
                return dict(row) if row else None
            finally:
                conn.close()

    def fetch_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(sql, params).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    def get_setting(self, key: str, default: Any = None) -> Any:
        row = self.fetch_one("SELECT value_json FROM app_settings WHERE key = ?", (key,))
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
