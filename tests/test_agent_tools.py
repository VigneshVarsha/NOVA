from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from runtime.web.agent_engine import NovaAgentEngine
from runtime.web.server import create_app
from runtime.web.tools import create_local_note, open_app


class FakeLocalInference:
    vocab_size = 4096

    def generate(self, prompt, max_new_tokens=80, temperature=0.8, top_k=40):
        return "Local reply."


def test_create_local_note_blocks_path_traversal(tmp_path: Path) -> None:
    notes_dir = tmp_path / "notes"
    res = create_local_note("todo.md", "buy milk", notes_dir=notes_dir)
    assert res["ok"] is True
    assert (notes_dir / "todo.md").read_text(encoding="utf-8") == "buy milk"

    with pytest.raises(ValueError, match="traversal"):
        create_local_note("../evil.txt", "nope", notes_dir=notes_dir)

    with pytest.raises(ValueError, match="Absolute"):
        create_local_note(str(tmp_path / "abs.txt"), "nope", notes_dir=notes_dir)


def test_open_app_allowlist_only() -> None:
    with patch("runtime.web.tools.subprocess.Popen") as mock_popen:
        res = open_app("notepad")
        assert res["ok"] is True
        mock_popen.assert_called_once_with(["notepad.exe"], shell=False)

    with pytest.raises(ValueError, match="not allowlisted"):
        open_app("powershell")


def test_agent_pending_approved_executed_flow(tmp_path: Path) -> None:
    notes_dir = tmp_path / "notes"

    # Mock Gemini client returning a single system action tool call
    fake_client = MagicMock()
    fake_fc = SimpleNamespace(
        name="create_local_note",
        args={"filename": "plan.md", "content": "# NOVA Plan\nStep 1"},
    )
    fake_response = SimpleNamespace(
        function_calls=[fake_fc],
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=[]))],
        text="",
    )
    fake_client.models.generate_content.return_value = fake_response

    agent = NovaAgentEngine(client=fake_client)
    app = create_app(
        db_path=tmp_path / "nova.db",
        inference=FakeLocalInference(),
        agent_engine=agent,
        notes_dir=notes_dir,
    )

    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert "gemini_configured" in health.json()
        assert "tavily_configured" in health.json()

        conv_id = client.post("/api/conversations", json={"title": "Agent test"}).json()["id"]
        resp = client.post(
            f"/api/conversations/{conv_id}/chat",
            json={"content": "Create a plan note", "mode": "nova-agent"},
        )
        assert resp.status_code == 200
        body = resp.json()
        pending = body["pending_action"]
        assert pending is not None
        assert pending["status"] == "pending"
        assert pending["action_type"] == "create_local_note"
        # File MUST NOT exist before approval
        assert not (notes_dir / "plan.md").exists()

        # Approve -> executes and marks status="executed"
        decision = client.post(
            f"/api/actions/{pending['id']}/decision",
            json={"decision": "approved"},
        )
        assert decision.status_code == 200
        assert decision.json()["status"] == "executed"
        assert (notes_dir / "plan.md").read_text(encoding="utf-8") == "# NOVA Plan\nStep 1"
