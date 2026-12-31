import importlib

from fastapi.testclient import TestClient


def test_health_and_approve_flow(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "t.db"))
    import app.api as api
    importlib.reload(api)
    tid = api.memory.save_topic("Tool calling", "s", "https://a.com")
    with TestClient(api.app) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert client.post(f"/topics/{tid}/approve").json()["status"] == "Approved"
        assert client.post("/topics/999/approve").status_code == 404
        assert client.get("/topics").json()[0]["status"] == "Approved"
