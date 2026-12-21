from app.config import Settings, get_settings


def test_default_settings_values(monkeypatch):
    for key in [
        "DATABASE_URL",
        "LLM_PROVIDER",
        "LLM_MODEL",
        "HF_TOKEN",
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "OPENAI_API_KEY",
        "MAX_ROWS",
        "UPLOAD_MAX_MB",
        "SESSION_TTL_MINUTES",
        "QUERY_TIMEOUT_SECONDS",
        "SESSION_ROOT_DIR",
    ]:
        monkeypatch.delenv(key, raising=False)
    get_settings.cache_clear()
    settings = Settings(_env_file=None)
    assert settings.database_url == "sqlite:///./data/fleet_telemetry.db"
    assert settings.llm_provider == "huggingface"
    assert settings.llm_model == "Qwen/Qwen2.5-72B-Instruct"
    assert settings.max_rows == 100
    assert settings.upload_max_mb == 50
    assert settings.session_ttl_minutes == 60
    assert settings.query_timeout_seconds == 3.0
    assert settings.session_root_dir == "./tmp_sessions"
