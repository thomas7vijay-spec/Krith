
import json
import sqlite3
import time
from pathlib import Path
from typing import Any


CACHE_DB = (
    Path(__file__).resolve().parent
    / "data"
    / "cache"
    / "krith_cache.sqlite"
)


def _connect():
    CACHE_DB.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(CACHE_DB)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS cache_entries (
            cache_key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            expires_at REAL NOT NULL
        )
    """)
    return connection


def get_cache(key: str) -> Any | None:
    """Retrieve a cached value if it exists and hasn't expired."""
    with _connect() as connection:
        row = connection.execute(
            """
            SELECT value, expires_at
            FROM cache_entries
            WHERE cache_key = ?
            """,
            (key,),
        ).fetchone()

        if row is None:
            return None

        value, expires_at = row

        if expires_at <= time.time():
            connection.execute(
                "DELETE FROM cache_entries WHERE cache_key = ?",
                (key,),
            )
            return None

        return json.loads(value)


def set_cache(
    key: str,
    value: Any,
    ttl_seconds: int = 3600,
) -> None:
    """Store a value with an expiration time."""
    if ttl_seconds <= 0:
        raise ValueError("ttl_seconds must be greater than zero.")

    serialized = json.dumps(value, ensure_ascii=False)
    expires_at = time.time() + ttl_seconds

    with _connect() as connection:
        connection.execute(
            """
            INSERT INTO cache_entries (cache_key, value, expires_at)
            VALUES (?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                value = excluded.value,
                expires_at = excluded.expires_at
            """,
            (key, serialized, expires_at),
        )


def delete_expired_cache() -> int:
    """Remove expired entries and return the number deleted."""
    with _connect() as connection:
        cursor = connection.execute(
            "DELETE FROM cache_entries WHERE expires_at <= ?",
            (time.time(),),
        )
        return cursor.rowcount
