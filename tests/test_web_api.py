from fastapi.testclient import TestClient

from runtime.web.server import create_app


class FakeInference:
    vocab_size = 4096

    def generate(self, prompt, max_new_tokens=80, temperature=0.8, top_k=40):
        assert "User: hello NOVA" in prompt
        return "Hello from local NOVA."


def test_chat_health_and_approved_note_action(tmp_path) -> None:
    app = create_app(tmp_path / "nova.db", inference=FakeInference())
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["vocab_size"] == 4096

        created = client.post("/api/conversations", json={"title": "Test chat"})
        assert created.status_code == 201
        conversation_id = created.json()["id"]

        response = client.post(
            f"/api/conversations/{conversation_id}/chat",
            json={"content": "hello NOVA", "mode": "nova-micro"},
        )
        assert response.status_code == 200
        assert response.json()["message"]["content"] == "Hello from local NOVA."

        note = client.post(
            f"/api/conversations/{conversation_id}/chat",
            json={"content": "/note remember to stretch"},
        )
        pending_action = note.json()["pending_action"]
        assert pending_action["status"] == "pending"
        # Creator identity is auto-seeded, and the note is NOT saved until approved.
        initial_memories = client.get("/api/memories").json()
        assert [m["key"] for m in initial_memories] == ["creator"]
        actions = client.get(f"/api/conversations/{conversation_id}/actions")
        assert actions.json()[0]["status"] == "pending"

        decision = client.post(
            f"/api/actions/{pending_action['id']}/decision",
            json={"decision": "approved"},
        )
        assert decision.status_code == 200
        assert decision.json()["status"] == "executed"
        memories = client.get("/api/memories").json()
        assert any(m["value"] == "remember to stretch" for m in memories)
        assert any(m["key"] == "creator" and "Devarakonda Vignesh Varsha" in m["value"] for m in memories)
        assert client.get("/").status_code == 200
