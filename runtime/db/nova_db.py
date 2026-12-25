from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = ROOT_DIR / "runtime" / "db" / "nova.db"
CHAT_SEARCH_STOP_WORDS = {
    "about", "after", "again", "and", "are", "did", "do", "for", "from",
    "have", "how", "into", "last", "that", "the", "then", "this", "was",
    "we", "what", "when", "where", "which", "who", "with", "would", "you",
    "your",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class NovaDB:
    """SQLite persistence for conversations, memories, and approval-gated actions."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    token_count INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    key TEXT UNIQUE NOT NULL,
                    value TEXT NOT NULL,
                    source TEXT DEFAULT 'user',
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS action_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT REFERENCES conversations(id) ON DELETE SET NULL,
                    action_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(str(self.db_path), timeout=5.0)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA journal_mode=WAL;")
            connection.execute("PRAGMA synchronous=NORMAL;")
            connection.execute("PRAGMA busy_timeout=5000;")
            connection.execute("PRAGMA foreign_keys=ON;")
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _dict(row: sqlite3.Row | None) -> dict | None:
        return dict(row) if row is not None else None

    def get_conversation(self, conversation_id: str) -> dict | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
        return self._dict(row)

    def create_conversation(
        self,
        conversation_id: str,
        title: str = "New Chat",
        model_name: str = "NOVA-Micro INT8",
    ) -> dict:
        created_at = _now()
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO conversations (id, title, model_name, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (conversation_id, title, model_name, created_at, created_at),
            )
            row = connection.execute(
                "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
        result = self._dict(row)
        if result is None:
            raise RuntimeError("Could not read back inserted conversation")
        return result

    def list_conversations(self) -> list[dict]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM conversations ORDER BY updated_at DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        token_count: int = 0,
    ) -> dict:
        created_at = _now()
        with self._connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO messages (conversation_id, role, content, token_count, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (conversation_id, role, content, token_count, created_at),
            )
            connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (created_at, conversation_id),
            )
            row = connection.execute(
                "SELECT * FROM messages WHERE id = ?", (cursor.lastrowid,)
            ).fetchone()
        result = self._dict(row)
        if result is None:
            raise RuntimeError("Could not read back inserted message")
        return result

    def get_messages(self, conversation_id: str) -> list[dict]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id",
                (conversation_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def search_chat_history(
        self,
        query: str,
        limit: int = 5,
        active_conversation_id: str | None = None,
    ) -> list[dict]:
        """Search older turns from the active conversation and prior chats."""
        terms = list(
            dict.fromkeys(
                term.lower()
                for term in re.findall(r"[\w'-]{2,}", query)
                if term.lower() not in CHAT_SEARCH_STOP_WORDS
            )
        )[:8]
        if not terms:
            return []

        patterns = [f"%{term}%" for term in terms]
        score = " + ".join(
            "CASE WHEN LOWER(m.content) LIKE ? THEN 1 ELSE 0 END" for _ in terms
        )
        matches = " OR ".join("LOWER(m.content) LIKE ?" for _ in terms)
        where = f"({matches})"
        parameters: list[str | int] = [*patterns, *patterns]
        if active_conversation_id is not None:
            where += """
                AND (
                    m.conversation_id != ?
                    OR m.id NOT IN (
                        SELECT id FROM messages
                        WHERE conversation_id = ?
                        ORDER BY id DESC LIMIT 20
                    )
                )
            """
            parameters.extend([active_conversation_id, active_conversation_id])
        parameters.append(max(1, min(int(limit), 10)))
        with self._connection() as connection:
            rows = connection.execute(
                f"""
                SELECT m.id, m.conversation_id, c.title, m.role, m.content,
                       m.created_at, ({score}) AS match_score
                FROM messages AS m
                JOIN conversations AS c ON c.id = m.conversation_id
                WHERE {where}
                ORDER BY match_score DESC, m.created_at DESC, m.id DESC
                LIMIT ?
                """,
                parameters,
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_conversation(self, conversation_id: str) -> bool:
        with self._connection() as connection:
            cursor = connection.execute(
                "DELETE FROM conversations WHERE id = ?", (conversation_id,)
            )
        return cursor.rowcount > 0

    def set_memory(self, key: str, value: str, source: str = "user") -> dict:
        updated_at = _now()
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO memories (key, value, source, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    source = excluded.source,
                    updated_at = excluded.updated_at
                """,
                (key, value, source, updated_at),
            )
            row = connection.execute(
                "SELECT * FROM memories WHERE key = ?", (key,)
            ).fetchone()
        result = self._dict(row)
        if result is None:
            raise RuntimeError("Could not read back saved memory")
        return result

    def get_memories(self) -> list[dict]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM memories ORDER BY updated_at DESC, id DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def log_action(
        self,
        action_type: str,
        payload: dict,
        status: str = "pending",
        conversation_id: str | None = None,
    ) -> dict:
        with self._connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO action_logs
                    (conversation_id, action_type, payload_json, status, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    action_type,
                    json.dumps(payload, ensure_ascii=False),
                    status,
                    _now(),
                ),
            )
            row = connection.execute(
                "SELECT * FROM action_logs WHERE id = ?", (cursor.lastrowid,)
            ).fetchone()
        result = self._dict(row)
        if result is None:
            raise RuntimeError("Could not read back inserted action log")
        result["payload"] = json.loads(result["payload_json"])
        return result

    def update_action_status(self, action_id: int, status: str) -> bool:
        with self._connection() as connection:
            cursor = connection.execute(
                "UPDATE action_logs SET status = ? WHERE id = ?",
                (status, action_id),
            )
        return cursor.rowcount > 0

    def get_action_logs(self, conversation_id: str | None = None) -> list[dict]:
        with self._connection() as connection:
            if conversation_id is None:
                rows = connection.execute(
                    "SELECT * FROM action_logs ORDER BY id DESC"
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM action_logs WHERE conversation_id = ? ORDER BY id DESC",
                    (conversation_id,),
                ).fetchall()
        result = []
        for row in rows:
            action = dict(row)
            action["payload"] = json.loads(action["payload_json"])
            result.append(action)
        return result
