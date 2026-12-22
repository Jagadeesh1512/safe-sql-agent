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
def unconfigured_client(tmp_path: Path, monkeypatch):
    for key in ("LLM_PROVIDER", "LLM_MODEL", "HF_TOKEN", "GEMINI_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    db_path = tmp_path / "ecommerce_demo.db"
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
    res = unconfigured_client.post("/ask", json={"question": "How many orders?"})
    assert res.status_code == 503
    assert "HF_TOKEN" in res.json()["detail"]


def test_schema_auto_seeds_and_returns_ecommerce_tables(unconfigured_client: TestClient):
    res = unconfigured_client.get("/schema")
    assert res.status_code == 200
    body = res.json()
    table_names = {t["name"] for t in body["tables"]}
    assert table_names == {"customers", "products", "orders", "returns"}


def test_schema_hide_pii_and_blocked_owner_credentials(unconfigured_client: TestClient, tmp_path: Path):
    club_bytes = _make_sqlite_bytes(
        tmp_path,
        "CREATE TABLE members (id INTEGER PRIMARY KEY, full_name TEXT, email TEXT, mobile TEXT, tier TEXT);"
        "CREATE TABLE owner_credentials (id INTEGER PRIMARY KEY, username TEXT, password_hash TEXT);"
        "INSERT INTO members VALUES (1, 'Asha Patel', 'asha@example.com', '9876543210', 'annual');"
        "INSERT INTO owner_credentials VALUES (1, 'admin', 'secret');",
    )
    up = unconfigured_client.post(
        "/db/upload",
        files={"file": ("club.db", club_bytes, "application/octet-stream")},
    )
    assert up.status_code == 200
    sid = up.json()["session_id"]
    assert [t["name"] for t in up.json()["tables"]] == ["members"]

    s_visible = unconfigured_client.get(f"/schema?session_id={sid}&hide_pii=false").json()
    assert [c["name"] for c in s_visible["tables"][0]["columns"]] == [
        "id", "full_name", "email", "mobile", "tier"
    ]

    s_hidden = unconfigured_client.get(f"/schema?session_id={sid}&hide_pii=true").json()
    assert [c["name"] for c in s_hidden["tables"][0]["columns"]] == [
        "id", "full_name", "tier"
    ]


def test_guardrail_test_endpoint_blocks_drop_and_sensitive_tables_and_allows_select(
    unconfigured_client: TestClient,
):
    drop_res = unconfigured_client.post("/guardrail-test", json={"sql": "DROP TABLE orders;"})
    assert drop_res.status_code == 200
    drop_body = drop_res.json()
    assert drop_body["allowed"] is False
    assert "Layer 1" in drop_body["blocked_layer"]
    assert "Drop" in drop_body["reason"] or "SELECT" in drop_body["reason"]

    creds_res = unconfigured_client.post(
        "/guardrail-test",
        json={"sql": "SELECT * FROM owner_credentials;"},
    )
    assert creds_res.status_code == 200
    assert creds_res.json()["allowed"] is False
    assert "owner_credentials" in creds_res.json()["reason"]

    ok_res = unconfigured_client.post(
        "/guardrail-test",
        json={"sql": "SELECT payment_mode, COUNT(*) AS cnt FROM orders GROUP BY payment_mode;"},
    )
    assert ok_res.status_code == 200
    ok_body = ok_res.json()
    assert ok_body["allowed"] is True
    assert "LIMIT 100" in ok_body["rewritten_sql"].upper()
    assert ok_body["row_count"] == 4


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


def test_ask_rejects_empty_question_422_and_unknown_session_404(tmp_path: Path):
    db_path = tmp_path / "ecommerce_demo.db"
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
            json={"question": "How many orders?", "session_id": "nonexistent"},
        )
        assert missing.status_code == 404


def test_ask_executes_agent_and_returns_structured_payload(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "ecommerce_demo.db"
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{db_path.as_posix()}",
        hf_token="hf_dummy",
        session_root_dir=str(tmp_path / "sessions"),
    )

    monkeypatch.setattr("app.main.build_model", lambda s: object())
    captured_hide_pii = {"value": None}

    def fake_run(question: str, engine, model, max_steps: int = 6, max_rows: int = 100, hide_pii: bool = False):
        captured_hide_pii["value"] = hide_pii
        res = engine.execute_readonly(
            "SELECT payment_mode, COUNT(*) AS order_count, ROUND(SUM(total_amount), 2) AS revenue "
            "FROM orders GROUP BY payment_mode ORDER BY revenue DESC",
            max_rows=max_rows,
            hide_pii=hide_pii,
        )
        return AgentResponse(
            answer="UPI leads both order count and revenue.",
            sql_executed=res.sql,
            columns=res.columns,
            rows=res.rows,
            row_count=res.row_count,
            execution_ms=res.execution_ms,
            chart_spec={
                "data": [{"type": "bar", "x": [r["payment_mode"] for r in res.rows], "y": [r["revenue"] for r in res.rows]}],
                "layout": {"title": {"text": "Revenue by Payment Mode"}},
            },
            steps_used=3,
            duration_ms=42.5,
        )

    monkeypatch.setattr("app.main.run_analyst_agent", fake_run)

    app = create_app(settings)
    with TestClient(app) as client:
        res = client.post(
            "/ask",
            json={
                "question": "Compare revenue and order count across payment modes (UPI, Card, COD, NetBanking).",
                "hide_pii": True,
            },
        )
        assert res.status_code == 200
        assert captured_hide_pii["value"] is True
        body = res.json()
        assert "UPI" in body["answer"]
        assert "SELECT" in body["sql_executed"].upper()
        assert body["columns"] == ["payment_mode", "order_count", "revenue"]
        assert body["row_count"] == 4
        assert body["chart_spec"]["data"][0]["type"] == "bar"
        assert body["steps_used"] == 3


def test_root_serves_html_dashboard(unconfigured_client: TestClient):
    res = unconfigured_client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    html = res.text
    assert "Safe SQL" in html
    assert "E-Commerce Orders (Demo)" in html
    assert "Hide PII columns (email/mobile)" in html
    assert "Test Safety Guardrail" in html
    assert "/guardrail-test" in html
    assert "Which product categories generate the highest revenue and highest return rate?" in html
    assert "Show monthly revenue and order count over the last 6 months." in html
    assert "What are the top 10 cities by total order value?" in html
    assert "Compare revenue and order count across payment modes (UPI, Card, COD, NetBanking)." in html
    assert "How many records are in each table?" in html
    assert "foreign_keys" in html
    assert "updateGuardrailProbes" in html
    assert "isEcommerceDemoSchema" in html
    assert "Reverted to default database" in html


def test_ask_and_guardrail_test_return_400_on_invalid_database_url(tmp_path: Path, monkeypatch):
    for key in ("LLM_PROVIDER", "LLM_MODEL", "HF_TOKEN", "GEMINI_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    settings = Settings(
        _env_file=None,
        database_url="mysql://user:pass@localhost/bad",
        hf_token="hf_dummy",
        session_root_dir=str(tmp_path / "sessions"),
    )
    app = create_app(settings)
    with TestClient(app) as client:
        ask_res = client.post("/ask", json={"question": "How many tables?"})
        assert ask_res.status_code == 400
        probe_res = client.post("/guardrail-test", json={"sql": "DROP TABLE x;"})
        assert probe_res.status_code == 400


def test_guardrail_test_blocks_pii_alias_when_hide_pii_true(unconfigured_client: TestClient):
    blocked = unconfigured_client.post(
        "/guardrail-test",
        json={"sql": "SELECT email AS contact FROM customers;", "hide_pii": True},
    )
    assert blocked.status_code == 200
    body = blocked.json()
    assert body["allowed"] is False
    assert "Layer 1" in body["blocked_layer"]
    assert "pii" in body["reason"].lower()

    allowed = unconfigured_client.post(
        "/guardrail-test",
        json={"sql": "SELECT email AS contact FROM customers;", "hide_pii": False},
    )
    assert allowed.status_code == 200
    assert allowed.json()["allowed"] is True
