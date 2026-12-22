import sqlite3
from pathlib import Path

import pytest
from smolagents import Model
from smolagents.models import (
    ChatMessage,
    ChatMessageToolCall,
    ChatMessageToolCallFunction,
    MessageRole,
)

from app.agent.llm import build_model, is_model_configured
from app.agent.runner import run_analyst_agent
from app.agent.tools import build_agent_tools
from app.agent.trace import TraceRecorder
from app.config import Settings
from app.db.engine import SQLiteReadOnlyEngine


@pytest.fixture()
def sample_engine(tmp_path: Path) -> SQLiteReadOnlyEngine:
    db_path = tmp_path / "fleet_mini.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE vehicles (
                id INTEGER PRIMARY KEY,
                unit_code TEXT NOT NULL,
                home_hub TEXT NOT NULL,
                odometer_km INTEGER NOT NULL
            );
            INSERT INTO vehicles VALUES
                (1, 'FLT-101', 'Chicago Hub', 120000),
                (2, 'FLT-102', 'Dallas Hub', 85000),
                (3, 'FLT-103', 'Chicago Hub', 64000);
            """
        )
        conn.commit()
    finally:
        conn.close()
    return SQLiteReadOnlyEngine(db_path)


class FakeToolModel(Model):
    """Deterministic offline Model driving real ToolCallingAgent tool loops."""

    def __init__(self, responses: list[ChatMessage]) -> None:
        super().__init__(model_id="fake-test-model")
        self._responses = list(responses)
        self._idx = 0

    def generate(
        self,
        messages,
        stop_sequences=None,
        response_format=None,
        tools_to_call_from=None,
        **kwargs,
    ) -> ChatMessage:
        if self._idx >= len(self._responses):
            return ChatMessage(
                role=MessageRole.ASSISTANT,
                content="Completed.",
                tool_calls=[
                    ChatMessageToolCall(
                        id="call_final_fallback",
                        type="function",
                        function=ChatMessageToolCallFunction(
                            name="final_answer",
                            arguments={"answer": "Done."},
                        ),
                    )
                ],
            )
        resp = self._responses[self._idx]
        self._idx += 1
        return resp


def test_is_model_configured_for_huggingface_and_litellm(monkeypatch):
    for key in ("LLM_PROVIDER", "LLM_MODEL", "HF_TOKEN", "GEMINI_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    hf_unconfigured = Settings(_env_file=None, llm_provider="huggingface", hf_token=None)
    assert is_model_configured(hf_unconfigured) is False

    hf_configured = Settings(_env_file=None, llm_provider="huggingface", hf_token="hf_test_123")
    assert is_model_configured(hf_configured) is True
    model = build_model(hf_configured)
    assert model.model_id == "Qwen/Qwen2.5-72B-Instruct"

    gemini_missing = Settings(
        _env_file=None,
        llm_provider="litellm",
        llm_model="gemini/gemini-2.5-flash",
        gemini_api_key=None,
    )
    assert is_model_configured(gemini_missing) is False

    gemini_ok = Settings(
        _env_file=None,
        llm_provider="litellm",
        llm_model="gemini/gemini-2.5-flash",
        gemini_api_key="gem_test_123",
    )
    assert is_model_configured(gemini_ok) is True
    lt_model = build_model(gemini_ok)
    assert lt_model.model_id == "gemini/gemini-2.5-flash"

    mismatched_prefix = Settings(
        _env_file=None,
        llm_provider="litellm",
        llm_model="Qwen/Qwen2.5-72B-Instruct",
        gemini_api_key="gem_test_123",
    )
    assert is_model_configured(mismatched_prefix) is False


def test_tools_get_database_schema_formats_tables_and_columns(sample_engine: SQLiteReadOnlyEngine):
    trace = TraceRecorder()
    tools = {t.name: t for t in build_agent_tools(sample_engine, trace, max_rows=100)}
    schema_text = tools["get_database_schema"]()
    assert "vehicles" in schema_text
    assert "unit_code" in schema_text
    assert "home_hub" in schema_text
    assert "rows" in schema_text.lower()


def test_tools_run_safe_sql_records_trace_and_blocks_writes(sample_engine: SQLiteReadOnlyEngine):
    trace = TraceRecorder()
    tools = {t.name: t for t in build_agent_tools(sample_engine, trace, max_rows=100)}

    ok_out = tools["run_safe_sql"]("SELECT home_hub, COUNT(*) AS cnt FROM vehicles GROUP BY home_hub ORDER BY cnt DESC")
    assert "Chicago Hub" in ok_out
    assert trace.sql_executed is not None
    assert trace.columns == ["home_hub", "cnt"]
    assert trace.row_count == 2

    err_out = tools["run_safe_sql"]("DROP TABLE vehicles")
    assert err_out.startswith("ERROR:")
    # Prior valid query trace remains intact when a blocked attempt occurs
    assert trace.row_count == 2


def test_tools_create_chart_validates_result_and_columns(sample_engine: SQLiteReadOnlyEngine):
    trace = TraceRecorder()
    tools = {t.name: t for t in build_agent_tools(sample_engine, trace, max_rows=100)}

    # Premature chart call before any SQL execution
    early = tools["create_chart"]("bar", "Hubs", "home_hub", "cnt")
    assert early.startswith("ERROR:")

    tools["run_safe_sql"]("SELECT home_hub, COUNT(*) AS cnt FROM vehicles GROUP BY home_hub")

    bad_col = tools["create_chart"]("bar", "Hubs", "missing_col", "cnt")
    assert bad_col.startswith("ERROR:")

    bad_type = tools["create_chart"]("radar", "Hubs", "home_hub", "cnt")
    assert bad_type.startswith("ERROR:")

    ok_chart = tools["create_chart"]("bar", "Vehicles by Hub", "home_hub", "cnt", "Vehicles")
    assert "created" in ok_chart.lower()
    assert trace.chart_spec is not None
    assert trace.chart_spec["data"][0]["type"] == "bar"
    assert trace.chart_spec["layout"]["title"]["text"] == "Vehicles by Hub"


def test_run_analyst_agent_uses_tool_calling_agent_and_returns_trace(sample_engine: SQLiteReadOnlyEngine):
    fake_model = FakeToolModel(
        responses=[
            ChatMessage(
                role=MessageRole.ASSISTANT,
                content="",
                tool_calls=[
                    ChatMessageToolCall(
                        id="call_1",
                        type="function",
                        function=ChatMessageToolCallFunction(
                            name="get_database_schema",
                            arguments={},
                        ),
                    )
                ],
            ),
            ChatMessage(
                role=MessageRole.ASSISTANT,
                content="",
                tool_calls=[
                    ChatMessageToolCall(
                        id="call_2",
                        type="function",
                        function=ChatMessageToolCallFunction(
                            name="run_safe_sql",
                            arguments={
                                "sql": "SELECT home_hub, COUNT(*) AS vehicle_count FROM vehicles GROUP BY home_hub ORDER BY vehicle_count DESC"
                            },
                        ),
                    )
                ],
            ),
            ChatMessage(
                role=MessageRole.ASSISTANT,
                content="",
                tool_calls=[
                    ChatMessageToolCall(
                        id="call_3",
                        type="function",
                        function=ChatMessageToolCallFunction(
                            name="create_chart",
                            arguments={
                                "chart_type": "bar",
                                "title": "Vehicles by Home Hub",
                                "x_column": "home_hub",
                                "y_column": "vehicle_count",
                                "series_label": "Vehicles",
                            },
                        ),
                    )
                ],
            ),
            ChatMessage(
                role=MessageRole.ASSISTANT,
                content="",
                tool_calls=[
                    ChatMessageToolCall(
                        id="call_4",
                        type="function",
                        function=ChatMessageToolCallFunction(
                            name="final_answer",
                            arguments={
                                "answer": "Chicago Hub leads with 2 vehicles, followed by Dallas Hub with 1."
                            },
                        ),
                    )
                ],
            ),
        ]
    )

    resp = run_analyst_agent(
        question="Which hub has the most vehicles?",
        engine=sample_engine,
        model=fake_model,
        max_steps=6,
        max_rows=100,
    )
    assert "Chicago Hub" in resp.answer
    assert resp.sql_executed is not None
    assert "GROUP BY home_hub" in resp.sql_executed
    assert resp.columns == ["home_hub", "vehicle_count"]
    assert resp.row_count == 2
    assert resp.chart_spec is not None
    assert resp.steps_used == 4
    assert resp.duration_ms >= 0.0


def test_agent_tools_respect_hide_pii_flag(tmp_path: Path):
    db_path = tmp_path / "pii_agent.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE customers (
                id INTEGER PRIMARY KEY,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL,
                mobile TEXT NOT NULL
            );
            INSERT INTO customers VALUES (1, 'Asha Patel', 'asha@example.com', '9876543210');
            """
        )
        conn.commit()
    finally:
        conn.close()

    engine = SQLiteReadOnlyEngine(db_path)
    trace = TraceRecorder()
    tools = {t.name: t for t in build_agent_tools(engine, trace, max_rows=100, hide_pii=True)}

    schema_text = tools["get_database_schema"]()
    assert "full_name" in schema_text
    assert "email" not in schema_text.lower()
    assert "mobile" not in schema_text.lower()

    sql_out = tools["run_safe_sql"]("SELECT * FROM customers")
    assert "asha@example.com" not in sql_out
    assert "9876543210" not in sql_out
    assert "***REDACTED***" in sql_out
    assert trace.rows[0]["email"] == "***REDACTED***"

    aliased_out = tools["run_safe_sql"]("SELECT email AS contact FROM customers")
    assert aliased_out.startswith("ERROR:")


def test_litellm_model_retries_on_503_and_falls_back_for_gemini(monkeypatch):
    import litellm

    settings = Settings(
        _env_file=None,
        llm_provider="litellm",
        llm_model="gemini/gemini-2.5-flash",
        gemini_api_key="gem_test_123",
    )
    model = build_model(settings)

    calls: list[str] = []

    class FakeMsg:
        role = "assistant"
        content = "Done."
        tool_calls = None

    class FakeChoice:
        message = FakeMsg()

    class FakeUsage:
        prompt_tokens = 10
        completion_tokens = 5

    class FakeResp:
        choices = [FakeChoice()]
        usage = FakeUsage()

    def fake_completion(**kwargs):
        calls.append(kwargs["model"])
        if len(calls) <= 2:
            raise litellm.ServiceUnavailableError(
                message="high demand",
                llm_provider="gemini",
                model=kwargs["model"],
            )
        return FakeResp()

    monkeypatch.setattr(model.client, "completion", fake_completion)
    monkeypatch.setattr("app.agent.llm.time.sleep", lambda _s: None)

    out = model.generate([{"role": "user", "content": "hi"}])
    assert out.content == "Done."
    assert calls == [
        "gemini/gemini-2.5-flash",
        "gemini/gemini-2.5-flash",
        "gemini/gemini-2.5-flash-lite",
    ]


def test_tools_create_chart_rejects_zero_row_query_result(sample_engine: SQLiteReadOnlyEngine):
    trace = TraceRecorder()
    tools = {t.name: t for t in build_agent_tools(sample_engine, trace, max_rows=100)}

    tools["run_safe_sql"]("SELECT home_hub, odometer_km FROM vehicles WHERE id = -999")
    assert trace.row_count == 0

    err = tools["create_chart"]("bar", "Empty", "home_hub", "odometer_km")
    assert err.startswith("ERROR:")
    assert trace.chart_spec is None


def test_tools_create_chart_supports_line_pie_scatter_and_null_series_label(
    sample_engine: SQLiteReadOnlyEngine,
):
    trace = TraceRecorder()
    tools = {t.name: t for t in build_agent_tools(sample_engine, trace, max_rows=100)}
    tools["run_safe_sql"]("SELECT unit_code, odometer_km FROM vehicles ORDER BY id")

    tools["create_chart"]("line", "Odometer Trend", "unit_code", "odometer_km", series_label=None)
    assert trace.chart_spec["data"][0]["type"] == "scatter"
    assert trace.chart_spec["data"][0]["mode"] == "lines+markers"
    assert trace.chart_spec["data"][0]["name"] == "odometer_km"

    tools["create_chart"]("pie", "Odometer Share", "unit_code", "odometer_km")
    assert trace.chart_spec["data"][0]["type"] == "pie"
    assert trace.chart_spec["data"][0]["hole"] == 0.35

    tools["create_chart"]("scatter", "Odometer Points", "unit_code", "odometer_km")
    assert trace.chart_spec["data"][0]["mode"] == "markers"
