from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from runtime.db import NovaDB
from runtime.web.ollama_engine import NovaOllamaEngine
from runtime.web.server import create_app
from runtime.web.tools import move_workspace_file


class FakeLocalInference:
    vocab_size = 4096

    def generate(self, prompt, max_new_tokens=80, temperature=0.8, top_k=40):
        return "Legacy reply."


def test_move_workspace_file_sandbox_and_execution(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    src = ws / "draft.txt"
    src.write_text("hello", encoding="utf-8")

    with pytest.raises(ValueError, match="traversal"):
        move_workspace_file("../secret.txt", "archive", workspace_dir=ws)

    with pytest.raises(ValueError, match="Absolute"):
        move_workspace_file(str(src), "archive", workspace_dir=ws)

    res = move_workspace_file("draft.txt", "archive/2026", workspace_dir=ws)
    assert res["ok"] is True
    assert not src.exists()
    assert (ws / "archive" / "2026" / "draft.txt").read_text(encoding="utf-8") == "hello"


def test_ollama_loop_auto_runs_safe_and_pauses_write_action(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "report.txt").write_text("data", encoding="utf-8")

    db = NovaDB(tmp_path / "nova.db")
    conv = db.create_conversation("c1", "Test", "NOVA Local")
    db.add_message("c1", "user", "Check time and move report.txt to done")

    engine = NovaOllamaEngine()
    engine.list_models = lambda: ["qwen3.5:4b"]  # type: ignore[method-assign]

    # Turn 1: calls safe get_current_datetime -> Turn 2: calls system move_workspace_file (must pause!)
    responses = [
        {"message": {"role": "assistant", "tool_calls": [{"function": {"name": "get_current_datetime", "arguments": {}}}]}},
        {
            "message": {
                "role": "assistant",
                "tool_calls": [
                    {
                        "function": {
                            "name": "move_workspace_file",
                            "arguments": {"source_name": "report.txt", "dest_folder": "done"},
                        }
                    }
                ],
            }
        },
    ]
    engine._post_chat = MagicMock(side_effect=responses)  # type: ignore[method-assign]

    app = create_app(
        db_path=tmp_path / "nova.db",
        inference=FakeLocalInference(),
        ollama_engine=engine,
        workspace_dir=ws,
    )
    with TestClient(app) as client:
        resp = client.post(
            "/api/conversations/c1/chat",
            json={"content": "Please check the time and move report.txt to done", "mode": "nova-ollama"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert "Checked Date/Time" in body["tools_used"]
        assert "Move File Request" in body["tools_used"]
        pending = body["pending_action"]
        assert pending is not None and pending["status"] == "pending"
        # MUST NOT have moved before approval!
        assert (ws / "report.txt").exists()

        dec = client.post(f"/api/actions/{pending['id']}/decision", json={"decision": "approved"})
        assert dec.status_code == 200
        assert dec.json()["status"] == "executed"
        assert (ws / "done" / "report.txt").exists()


def test_ollama_agent_retrieves_previous_chat_history(tmp_path: Path) -> None:
    db = NovaDB(tmp_path / "history.db")
    db.create_conversation("older", "Migration plan", "NOVA Local")
    db.add_message("older", "user", "The database migration deadline is March 15.")
    db.create_conversation("active", "Follow-up", "NOVA Local")
    db.add_message("active", "user", "What deadline did we discuss for migration?")

    engine = NovaOllamaEngine()
    engine.list_models = lambda: ["qwen3.5:4b"]  # type: ignore[method-assign]
    engine._post_chat = MagicMock(
        side_effect=[
            {
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "search_chat_history",
                                "arguments": {"query": "database migration deadline"},
                            }
                        }
                    ],
                }
            },
            {"message": {"role": "assistant", "content": "We discussed March 15."}},
        ]
    )  # type: ignore[method-assign]

    result = engine.run(db, "active")

    assert result["reply"] == "We discussed March 15."
    assert result["tools_used"] == ["Searched Chat History"]
    follow_up_messages = engine._post_chat.call_args_list[1].args[0]["messages"]
    history_result = follow_up_messages[-1]
    assert history_result["role"] == "tool"
    assert "March 15" in history_result["content"]
    assert "Migration plan" in history_result["content"]


def test_rag_proxy_health_and_documents(tmp_path: Path) -> None:
    fake_health_resp = MagicMock()
    fake_health_resp.json.return_value = {"status": "ok", "doc_count": 3}
    fake_health_resp.raise_for_status.return_value = None

    fake_docs_resp = MagicMock()
    fake_docs_resp.json.return_value = [{"id": "d1", "filename": "guide.pdf", "chunk_count": 12}]
    fake_docs_resp.raise_for_status.return_value = None

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = False
    mock_client.get.side_effect = [fake_health_resp, fake_docs_resp]

    engine = NovaOllamaEngine()
    engine.list_models = lambda: ["qwen3.5:4b"]  # type: ignore[method-assign]

    app = create_app(
        db_path=tmp_path / "nova.db",
        inference=FakeLocalInference(),
        ollama_engine=engine,
    )
    with patch("runtime.web.server.httpx.Client", return_value=mock_client):
        with TestClient(app) as client:
            health = client.get("/api/health")
            assert health.status_code == 200
            h = health.json()
            assert h["ollama_connected"] is True
            assert h["rag_connected"] is True
            assert h["rag_doc_count"] == 3

            docs = client.get("/api/rag/documents")
            assert docs.status_code == 200
            assert docs.json()[0]["filename"] == "guide.pdf"


def test_rag_document_delete_proxy(tmp_path: Path) -> None:
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"deleted": True}
    mock_response.raise_for_status.return_value = None
    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = False
    mock_client.delete.return_value = mock_response
    engine = NovaOllamaEngine()
    engine.list_models = lambda: ["qwen3.5:4b"]  # type: ignore[method-assign]
    app = create_app(
        db_path=tmp_path / "delete.db",
        inference=FakeLocalInference(),
        ollama_engine=engine,
    )

    with patch("runtime.web.server.httpx.Client", return_value=mock_client):
        with TestClient(app) as client:
            response = client.delete("/api/rag/documents/doc-123")

    assert response.status_code == 200
    assert response.json() == {"deleted": True}
    mock_client.delete.assert_called_once_with(
        "http://127.0.0.1:8001/api/rag/documents/doc-123"
    )


def test_fusion_local_action_regex_catches_rag_prompts() -> None:
    from runtime.web.server import NovaFusionEngine

    rx = NovaFusionEngine.LOCAL_ACTION_RE
    for text in (
        "Search my documents for the deadline",
        "what's in my uploaded files?",
        "summarise this pdf",
        "summarize the document",
        "open https://github.com",
    ):
        assert rx.search(text) is not None, f"Should match local/RAG route: {text!r}"
