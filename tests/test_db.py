import sqlite3

from runtime.db import NovaDB


def test_database_wal_and_conversation_cascade_delete(tmp_path) -> None:
    db_path = tmp_path / "nested" / "nova.db"
    database = NovaDB(db_path)
    conversation = database.create_conversation("chat-1", "Test")
    database.add_message(conversation["id"], "user", "Hello")
    database.log_action("save_note", {"value": "hello"}, conversation_id="chat-1")

    with sqlite3.connect(db_path) as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    with database._connection() as connection:
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert connection.execute("PRAGMA synchronous").fetchone()[0] == 1
        assert connection.execute("PRAGMA busy_timeout").fetchone()[0] == 5000

    assert database.delete_conversation("chat-1") is True
    assert database.get_messages("chat-1") == []
    assert database.get_action_logs()[0]["conversation_id"] is None


def test_conversations_memories_and_action_status(tmp_path) -> None:
    database = NovaDB(tmp_path / "nova.db")
    database.create_conversation("chat-2", "First")
    database.create_conversation("chat-3", "Second")
    assert {item["id"] for item in database.list_conversations()} == {"chat-2", "chat-3"}

    stored = database.set_memory("favorite", "violet")
    updated = database.set_memory("favorite", "magenta", source="test")
    assert stored["value"] == "violet"
    assert updated["value"] == "magenta"
    assert updated["source"] == "test"
    assert database.get_memories()[0]["key"] == "favorite"

    action = database.log_action("save_note", {"value": "local"}, conversation_id="chat-2")
    assert action["status"] == "pending"
    assert database.update_action_status(action["id"], "approved") is True
    assert database.get_action_logs("chat-2")[0]["status"] == "approved"
