import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.agent.runner import AgentResponse
from app.config import Settings
from app.main import create_app


def _make_sqlite_bytes(tmp_path: Path, sql: str, name: str = "club_upload.db") -> bytes:
    path = tmp_path / name
    conn = sqlite3.connect(path)
    try:
        conn.executescript(sql)
        conn.commit()
    finally:
        conn.close()
    return path.read_bytes()


@pytest.fixture()
def unconfigured_client(tmp_path: Path):
    db_path = tmp_path / "fleet_telemetry.db"
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{db_path.as_posix()}",
        hf_token=None,
        gemini_api_key=None,
        groq_api_key=None,
        openai_api_key=None,
        session_root_dir=str(tmp_path / "sessions"),
        upload_max_mb=1,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        yield client


def test_health_reports_unconfigured_model_when_no_token(unconfigured_client: TestClient):
    res = unconfigured_client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["model_configured"] is False
    assert body["llm_provider"] == "huggingface"
    assert body["llm_model"] == "Qwen/Qwen2.5-72B-Instruct"


def test_ask_returns_503_when_model_unconfigured(unconfigured_client: TestClient):
    res = unconfigured_client.post("/ask", json={"question": "How many vehicles?"})
    assert res.status_code == 503
    assert "HF_TOKEN" in res.json()["detail"]


def test_schema_auto_seeds_and_returns_fleet_tables(unconfigured_client: TestClient):
    res = unconfigured_client.get("/schema")
    assert res.status_code == 200
    body = res.json()
    table_names = {t["name"] for t in body["tables"]}
    assert table_names == {"vehicles", "trips", "fuel_logs", "maintenance_events"}


def test_upload_and_delete_sqlite_db_lifecycle(unconfigured_client: TestClient, tmp_path: Path):
    club_bytes = _make_sqlite_bytes(
        tmp_path,
        "CREATE TABLE members (id INTEGER PRIMARY KEY, full_name TEXT, tier TEXT);"
        "INSERT INTO members VALUES (1, 'Asha Patel', 'annual');",
    )
    up = unconfigured_client.post(
        "/db/upload",
        files={"file": ("club.db", club_bytes, "application/octet-stream")},
    )
    assert up.status_code == 200
    up_data = up.json()
    sid = up_data["session_id"]
    assert up_data["filename"] == "club.db"
    assert [t["name"] for t in up_data["tables"]] == ["members"]

    schema_res = unconfigured_client.get(f"/schema?session_id={sid}")
    assert schema_res.status_code == 200
    assert [t["name"] for t in schema_res.json()["tables"]] == ["members"]

    del_res = unconfigured_client.delete(f"/db/session/{sid}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True

    missing_res = unconfigured_client.get(f"/schema?session_id={sid}")
    assert missing_res.status_code == 404


def test_upload_rejects_fake_db_400_and_oversize_413(unconfigured_client: TestClient):
    bad = unconfigured_client.post(
        "/db/upload",
        files={"file": ("fake.db", b"plain text", "application/octet-stream")},
    )
    assert bad.status_code == 400

    oversize = b"SQLite format 3\x00" + (b"a" * (1024 * 1024 + 64))
    big = unconfigured_client.post(
        "/db/upload",
        files={"file": ("big.db", oversize, "application/octet-stream")},
    )
    assert big.status_code == 413


def test_ask_rejects_empty_question_422_and_unknown_session_404(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "fleet_telemetry.db"
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{db_path.as_posix()}",
        hf_token="hf_dummy",
        session_root_dir=str(tmp_path / "sessions"),
    )
    app = create_app(settings)
    with TestClient(app) as client:
        blank = client.post("/ask", json={"question": "   "})
        assert blank.status_code == 422

        missing = client.post(
            "/ask",
            json={"question": "How many vehicles?", "session_id": "nonexistent"},
        )
        assert missing.status_code == 404


def test_ask_executes_agent_and_returns_structured_payload(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "fleet_telemetry.db"
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{db_path.as_posix()}",
        hf_token="hf_dummy",
        session_root_dir=str(tmp_path / "sessions"),
    )

    monkeypatch.setattr("app.main.build_model", lambda s: object())

    def fake_run(question: str, engine, model, max_steps: int = 6, max_rows: int = 100):
        res = engine.execute_readonly(
            "SELECT home_hub, COUNT(*) AS vehicle_count FROM vehicles GROUP BY home_hub ORDER BY vehicle_count DESC",
            max_rows=max_rows,
        )
        return AgentResponse(
            answer="Chicago Hub has the highest count among active fleet hubs.",
            sql_executed=res.sql,
            columns=res.columns,
            rows=res.rows,
            row_count=res.row_count,
            execution_ms=res.execution_ms,
            chart_spec={
                "data": [{"type": "bar", "x": [r["home_hub"] for r in res.rows], "y": [r["vehicle_count"] for r in res.rows]}],
                "layout": {"title": {"text": "Vehicles by Home Hub"}},
            },
            steps_used=3,
            duration_ms=42.5,
        )

    monkeypatch.setattr("app.main.run_analyst_agent", fake_run)

    app = create_app(settings)
    with TestClient(app) as client:
        res = client.post("/ask", json={"question": "How many vehicles are at each hub?"})
        assert res.status_code == 200
        body = res.json()
        assert "Chicago Hub" in body["answer"]
        assert "SELECT" in body["sql_executed"].upper()
        assert body["columns"] == ["home_hub", "vehicle_count"]
        assert body["row_count"] == 6
        assert body["chart_spec"]["data"][0]["type"] == "bar"
        assert body["steps_used"] == 3


def test_root_serves_html_dashboard(unconfigured_client: TestClient):
    res = unconfigured_client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    assert "Safe SQL" in res.text
    assert "/db/upload" in res.text
    assert "/ask" in res.text
