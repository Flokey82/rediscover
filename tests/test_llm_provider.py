"""Unit tests for unified Lemonade + OpenRouter Layer-2 LLM provider."""
from __future__ import annotations

from pathlib import Path

import pytest

from rediscover.core.llm_provider import (
    DEFAULT_LEMONADE_MODEL,
    DEFAULT_OPENROUTER_MODEL,
    LEMONADE_CHAT_URL,
    OPENROUTER_CHAT_URL,
    UsageTracker,
    build_chat_request,
    default_model_for_provider,
    extract_json_object,
    get_openrouter_api_key,
    save_openrouter_api_key,
)


def test_key_resolution_precedence_and_save(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    key_file = tmp_path / "openrouter.local.json"
    dotenv_file = tmp_path / ".env"
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    assert get_openrouter_api_key(key_file=key_file, dotenv_file=dotenv_file) == ""

    save_openrouter_api_key("sk-or-v1-file-key", key_file=key_file)
    assert get_openrouter_api_key(key_file=key_file, dotenv_file=dotenv_file) == "sk-or-v1-file-key"

    dotenv_file.write_text('OPENROUTER_API_KEY="sk-or-v1-dotenv-key"\n', encoding="utf-8")
    assert get_openrouter_api_key(key_file=key_file, dotenv_file=dotenv_file) == "sk-or-v1-dotenv-key"

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-env-key")
    assert get_openrouter_api_key(key_file=key_file, dotenv_file=dotenv_file) == "sk-or-v1-env-key"


def test_build_chat_request_openrouter_and_lemonade():
    url_or, hdrs_or, body_or = build_chat_request(
        provider="openrouter",
        model=DEFAULT_OPENROUTER_MODEL,
        system_prompt="sys",
        user_prompt="usr",
        api_key="sk-or-v1-test",
    )
    assert url_or == OPENROUTER_CHAT_URL
    assert hdrs_or["Authorization"] == "Bearer sk-or-v1-test"
    assert body_or["model"] == "google/gemma-4-31b-it"
    assert body_or["reasoning"] == {"effort": "none", "exclude": True}
    assert "chat_template_kwargs" not in body_or

    url_lm, hdrs_lm, body_lm = build_chat_request(
        provider="lemonade",
        model=DEFAULT_LEMONADE_MODEL,
        system_prompt="sys",
        user_prompt="usr",
    )
    assert url_lm == LEMONADE_CHAT_URL
    assert "Authorization" not in hdrs_lm
    assert body_lm["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning" not in body_lm

    assert default_model_for_provider("openrouter") == "google/gemma-4-31b-it"
    assert default_model_for_provider("lemonade") == DEFAULT_LEMONADE_MODEL


def test_extract_json_and_usage_tracker():
    raw = '```json\n{"summary_en": "Captured schooner.", "drama_score": 4}\n```'
    obj = extract_json_object(raw)
    assert obj["summary_en"] == "Captured schooner."
    assert obj["drama_score"] == 4

    tr = UsageTracker()
    tr.record({"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000}, model="google/gemma-4-31b-it", provider="openrouter")
    assert tr.calls_ok == 1
    assert abs(tr.total_cost_usd - (0.055 + 0.093)) < 1e-6
    # Explicit provider cost takes precedence over fallback table
    tr.record({"prompt_tokens": 500, "completion_tokens": 200, "cost": 0.0012}, model="google/gemma-4-31b-it", provider="openrouter")
    assert tr.calls_ok == 2
    assert abs(tr.total_cost_usd - (0.148 + 0.0012)) < 1e-6
