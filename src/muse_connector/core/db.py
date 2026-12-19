"""SQLite storage. Prompts and responses are never stored — only identities,
OAuth state, encrypted credentials and usage counters."""

import json
import sqlite3
import threading
import time
import uuid
from datetime import date
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    email TEXT,
    user_token TEXT UNIQUE NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS oauth_clients (
    client_id TEXT PRIMARY KEY,
    info_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS kv (
    kind TEXT NOT NULL,
    key TEXT NOT NULL,
    data_json TEXT NOT NULL,
    expires_at REAL,
    PRIMARY KEY (kind, key)
);
CREATE TABLE IF NOT EXISTS tokens (
    token TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    client_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    scopes TEXT NOT NULL,
    resource TEXT,
    expires_at REAL,
    grant_id TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS tokens_grant ON tokens(grant_id);
CREATE TABLE IF NOT EXISTS credentials (
    user_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    secret_enc TEXT NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (user_id, provider)
);
CREATE TABLE IF NOT EXISTS usage (
    user_id TEXT NOT NULL,
    day TEXT NOT NULL,
    backend TEXT NOT NULL,
    calls INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, day, backend)
);
"""


class Database:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(SCHEMA)

    def _exec(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, params)

    def _one(self, sql: str, params: tuple = ()) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute(sql, params).fetchone()

    def _all(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    # users
    def get_or_create_user(self, user_id: str, email: str | None = None) -> sqlite3.Row:
        row = self._one("SELECT * FROM users WHERE id = ?", (user_id,))
        if row:
            return row
        self._exec(
            "INSERT INTO users (id, email, user_token, created_at) VALUES (?, ?, ?, ?)",
            (user_id, email, str(uuid.uuid4()), time.time()),
        )
        return self._one("SELECT * FROM users WHERE id = ?", (user_id,))

    def get_user(self, user_id: str) -> sqlite3.Row | None:
        return self._one("SELECT * FROM users WHERE id = ?", (user_id,))

    def delete_user_data(self, user_id: str) -> None:
        """Remove everything tied to a user (account deletion / Muse revocation)."""
        for table in ("tokens", "credentials", "usage", "users"):
            column = "id" if table == "users" else "user_id"
            self._exec(f"DELETE FROM {table} WHERE {column} = ?", (user_id,))

    # OAuth clients
    def save_client(self, client_id: str, info: dict[str, Any]) -> None:
        self._exec(
            "INSERT OR REPLACE INTO oauth_clients (client_id, info_json) VALUES (?, ?)",
            (client_id, json.dumps(info)),
        )

    def get_client(self, client_id: str) -> dict[str, Any] | None:
        row = self._one("SELECT info_json FROM oauth_clients WHERE client_id = ?", (client_id,))
        return json.loads(row["info_json"]) if row else None

    # short-lived key/value records (auth codes, pending authorizations, web sessions)
    def kv_put(self, kind: str, key: str, data: dict[str, Any], ttl_s: float | None) -> None:
        expires = time.time() + ttl_s if ttl_s else None
        self._exec(
            "INSERT OR REPLACE INTO kv (kind, key, data_json, expires_at) VALUES (?, ?, ?, ?)",
            (kind, key, json.dumps(data), expires),
        )

    def kv_get(self, kind: str, key: str) -> dict[str, Any] | None:
        row = self._one("SELECT data_json, expires_at FROM kv WHERE kind = ? AND key = ?", (kind, key))
        if not row:
            return None
        if row["expires_at"] and row["expires_at"] < time.time():
            self.kv_delete(kind, key)
            return None
        return json.loads(row["data_json"])

    def kv_delete(self, kind: str, key: str) -> None:
        self._exec("DELETE FROM kv WHERE kind = ? AND key = ?", (kind, key))

    # tokens
    def save_token(
        self,
        token: str,
        kind: str,
        client_id: str,
        user_id: str,
        scopes: list[str],
        resource: str | None,
        expires_at: float | None,
        grant_id: str,
    ) -> None:
        self._exec(
            "INSERT INTO tokens (token, kind, client_id, user_id, scopes, resource, expires_at, grant_id)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (token, kind, client_id, user_id, " ".join(scopes), resource, expires_at, grant_id),
        )

    def get_token(self, token: str, kind: str) -> sqlite3.Row | None:
        row = self._one("SELECT * FROM tokens WHERE token = ? AND kind = ?", (token, kind))
        if row and row["expires_at"] and row["expires_at"] < time.time():
            return None
        return row

    def revoke_grant(self, grant_id: str) -> None:
        self._exec("DELETE FROM tokens WHERE grant_id = ?", (grant_id,))

    # credentials (already encrypted by the caller)
    def save_credential(self, user_id: str, provider: str, secret_enc: str) -> None:
        self._exec(
            "INSERT OR REPLACE INTO credentials (user_id, provider, secret_enc, updated_at) VALUES (?, ?, ?, ?)",
            (user_id, provider, secret_enc, time.time()),
        )

    def get_credential(self, user_id: str, provider: str) -> str | None:
        row = self._one(
            "SELECT secret_enc FROM credentials WHERE user_id = ? AND provider = ?", (user_id, provider)
        )
        return row["secret_enc"] if row else None

    def list_credential_providers(self, user_id: str) -> list[str]:
        rows = self._all("SELECT provider FROM credentials WHERE user_id = ? ORDER BY provider", (user_id,))
        return [r["provider"] for r in rows]

    def delete_credential(self, user_id: str, provider: str) -> None:
        self._exec("DELETE FROM credentials WHERE user_id = ? AND provider = ?", (user_id, provider))

    # usage
    def record_usage(
        self, user_id: str, backend: str, input_tokens: int, output_tokens: int, cost_usd: float
    ) -> None:
        self._exec(
            "INSERT INTO usage (user_id, day, backend, calls, input_tokens, output_tokens, cost_usd)"
            " VALUES (?, ?, ?, 1, ?, ?, ?)"
            " ON CONFLICT(user_id, day, backend) DO UPDATE SET calls = calls + 1,"
            " input_tokens = input_tokens + excluded.input_tokens,"
            " output_tokens = output_tokens + excluded.output_tokens,"
            " cost_usd = cost_usd + excluded.cost_usd",
            (user_id, date.today().isoformat(), backend, input_tokens, output_tokens, cost_usd),
        )

    def usage_between(self, user_id: str, start: str, end: str) -> list[dict[str, Any]]:
        rows = self._all(
            "SELECT backend, SUM(calls) calls, SUM(input_tokens) input_tokens,"
            " SUM(output_tokens) output_tokens, SUM(cost_usd) cost_usd FROM usage"
            " WHERE user_id = ? AND day BETWEEN ? AND ? GROUP BY backend ORDER BY backend",
            (user_id, start, end),
        )
        return [dict(r) for r in rows]

    def calls_today(self, user_id: str) -> int:
        row = self._one(
            "SELECT COALESCE(SUM(calls), 0) n FROM usage WHERE user_id = ? AND day = ?",
            (user_id, date.today().isoformat()),
        )
        return int(row["n"])
