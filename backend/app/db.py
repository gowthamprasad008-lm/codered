import json
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from .config import DB_PATH


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                facts_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                citations_json TEXT NOT NULL DEFAULT '[]',
                metrics_json TEXT NOT NULL DEFAULT '{}',
                mode TEXT NOT NULL DEFAULT 'optimized',
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS semantic_cache (
                id TEXT PRIMARY KEY,
                query_text TEXT NOT NULL,
                embedding_json TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                conditions_json TEXT NOT NULL DEFAULT '{}',
                answer TEXT NOT NULL,
                citations_json TEXT NOT NULL DEFAULT '[]',
                hits INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def create_session(title: str = "New Conversation") -> dict[str, Any]:
    session_id = str(uuid.uuid4())
    now = _utc_now()
    conn = get_conn()
    try:
        conn.execute(
            "INSERT INTO sessions (id, title, facts_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (session_id, title, "{}", now, now),
        )
        conn.commit()
    finally:
        conn.close()
    return {
        "id": session_id,
        "title": title,
        "facts": {},
        "created_at": now,
        "updated_at": now,
    }


def list_sessions() -> list[dict[str, Any]]:
    conn = get_conn()
    try:
        rows = conn.execute(
            "SELECT id, title, facts_json, created_at, updated_at FROM sessions ORDER BY updated_at DESC"
        ).fetchall()
        return [
            {
                "id": r["id"],
                "title": r["title"],
                "facts": json.loads(r["facts_json"]),
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]
    finally:
        conn.close()


def get_session(session_id: str) -> Optional[dict[str, Any]]:
    conn = get_conn()
    try:
        row = conn.execute(
            "SELECT id, title, facts_json, created_at, updated_at FROM sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
        if not row:
            return None
        return {
            "id": row["id"],
            "title": row["title"],
            "facts": json.loads(row["facts_json"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
    finally:
        conn.close()


def update_session(
    session_id: str,
    title: Optional[str] = None,
    facts: Optional[dict[str, Any]] = None,
) -> None:
    conn = get_conn()
    try:
        now = _utc_now()
        if title is not None and facts is not None:
            conn.execute(
                "UPDATE sessions SET title = ?, facts_json = ?, updated_at = ? WHERE id = ?",
                (title, json.dumps(facts), now, session_id),
            )
        elif title is not None:
            conn.execute(
                "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
                (title, now, session_id),
            )
        elif facts is not None:
            conn.execute(
                "UPDATE sessions SET facts_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(facts), now, session_id),
            )
        else:
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (now, session_id),
            )
        conn.commit()
    finally:
        conn.close()


def delete_session(session_id: str) -> None:
    conn = get_conn()
    try:
        conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        conn.commit()
    finally:
        conn.close()


def clear_all_sessions() -> int:
    conn = get_conn()
    try:
        cur = conn.execute("SELECT COUNT(*) AS cnt FROM sessions")
        count = cur.fetchone()["cnt"]
        conn.execute("DELETE FROM messages")
        conn.execute("DELETE FROM sessions")
        conn.commit()
        return int(count)
    finally:
        conn.close()


def add_message(
    session_id: str,
    role: str,
    content: str,
    citations: Optional[list[dict[str, Any]]] = None,
    metrics: Optional[dict[str, Any]] = None,
    mode: str = "optimized",
) -> dict[str, Any]:
    msg_id = str(uuid.uuid4())
    now = _utc_now()
    citations = citations or []
    metrics = metrics or {}
    conn = get_conn()
    try:
        conn.execute(
            """
            INSERT INTO messages (id, session_id, role, content, citations_json, metrics_json, mode, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                msg_id,
                session_id,
                role,
                content,
                json.dumps(citations),
                json.dumps(metrics),
                mode,
                now,
            ),
        )
        conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))
        conn.commit()
    finally:
        conn.close()
    return {
        "id": msg_id,
        "session_id": session_id,
        "role": role,
        "content": content,
        "citations": citations,
        "metrics": metrics,
        "mode": mode,
        "created_at": now,
    }


def get_messages(session_id: str, limit: Optional[int] = None) -> list[dict[str, Any]]:
    conn = get_conn()
    try:
        if limit is not None:
            rows = conn.execute(
                """
                SELECT * FROM (
                    SELECT id, session_id, role, content, citations_json, metrics_json, mode, created_at
                    FROM messages WHERE session_id = ? ORDER BY created_at DESC LIMIT ?
                ) ORDER BY created_at ASC
                """,
                (session_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, session_id, role, content, citations_json, metrics_json, mode, created_at
                FROM messages WHERE session_id = ? ORDER BY created_at ASC
                """,
                (session_id,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "session_id": r["session_id"],
                "role": r["role"],
                "content": r["content"],
                "citations": json.loads(r["citations_json"]),
                "metrics": json.loads(r["metrics_json"]),
                "mode": r["mode"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]
    finally:
        conn.close()


def get_all_cache_entries(policy_version: str) -> list[dict[str, Any]]:
    conn = get_conn()
    try:
        rows = conn.execute(
            """
            SELECT id, query_text, embedding_json, policy_version, conditions_json, answer, citations_json, hits, created_at
            FROM semantic_cache WHERE policy_version = ?
            """,
            (policy_version,),
        ).fetchall()
        return [
            {
                "id": r["id"],
                "query_text": r["query_text"],
                "embedding": json.loads(r["embedding_json"]),
                "policy_version": r["policy_version"],
                "conditions": json.loads(r["conditions_json"]),
                "answer": r["answer"],
                "citations": json.loads(r["citations_json"]),
                "hits": r["hits"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]
    finally:
        conn.close()


def insert_cache_entry(
    query_text: str,
    embedding: list[float],
    policy_version: str,
    conditions: dict[str, Any],
    answer: str,
    citations: list[dict[str, Any]],
) -> None:
    entry_id = str(uuid.uuid4())
    now = _utc_now()
    conn = get_conn()
    try:
        conn.execute(
            """
            INSERT INTO semantic_cache (id, query_text, embedding_json, policy_version, conditions_json, answer, citations_json, hits, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (
                entry_id,
                query_text,
                json.dumps(embedding),
                policy_version,
                json.dumps(conditions),
                answer,
                json.dumps(citations),
                now,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def increment_cache_hit(entry_id: str) -> None:
    conn = get_conn()
    try:
        conn.execute("UPDATE semantic_cache SET hits = hits + 1 WHERE id = ?", (entry_id,))
        conn.commit()
    finally:
        conn.close()


def get_cache_stats() -> dict[str, Any]:
    conn = get_conn()
    try:
        row = conn.execute(
            "SELECT COUNT(*) AS entries, COALESCE(SUM(hits), 0) AS total_hits FROM semantic_cache"
        ).fetchone()
        return {
            "entries": row["entries"],
            "total_hits": row["total_hits"],
        }
    finally:
        conn.close()


def clear_cache() -> None:
    conn = get_conn()
    try:
        conn.execute("DELETE FROM semantic_cache")
        conn.commit()
    finally:
        conn.close()
