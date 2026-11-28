"""llm/interface.py's request shaping and stop-reason handling, against a fake
Anthropic client - no network, no API key spend."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from llm import interface
from llm.interface import (
    CHAT_EFFORT,
    CHAT_MAX_TOKENS,
    DEFAULT_MODEL,
    SCORING_RULES_EFFORT,
    SCORING_RULES_MAX_TOKENS,
    ChatAnswer,
    LLMResponseError,
    parse_custom_scoring_rules,
    run_chat_llm,
)
from pipeline.scoring import PRESET_PPR


@pytest.fixture
def fake_client(monkeypatch):
    """Patch anthropic.Anthropic; returns the recorded parse() kwargs and lets a
    test set the canned response via `state["response"]`."""
    state: dict = {"calls": []}

    class FakeMessages:
        def parse(self, **kwargs):
            state["calls"].append(kwargs)
            return state["response"]

    class FakeAnthropic:
        def __init__(self, api_key):
            self.messages = FakeMessages()

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    monkeypatch.setattr(interface.anthropic, "Anthropic", FakeAnthropic)
    return state


def _response(parsed, stop_reason="end_turn"):
    return SimpleNamespace(parsed_output=parsed, stop_reason=stop_reason)


def test_default_model_is_haiku_5_5():
    assert DEFAULT_MODEL == "claude-haiku-5-5"


def test_chat_uses_high_effort_and_room_for_thinking(fake_client):
    fake_client["response"] = _response(ChatAnswer(answer="Start him."))

    answer = run_chat_llm("ctx", "Should I start X?", [{"role": "user", "content": "hi"}])

    assert answer.answer == "Start him."
    call = fake_client["calls"][0]
    assert call["model"] == "claude-haiku-5-5"
    assert call["output_config"] == {"effort": "high"} and CHAT_EFFORT == "high"
    assert call["max_tokens"] == CHAT_MAX_TOKENS > 1024
    assert call["output_format"] is ChatAnswer
    assert call["messages"][0] == {"role": "user", "content": "hi"}
    assert call["messages"][-1]["role"] == "user"
    assert "temperature" not in call


def test_scoring_rules_parse_uses_medium_effort(fake_client):
    fake_client["response"] = _response(PRESET_PPR)

    assert parse_custom_scoring_rules(PRESET_PPR, "no changes") == PRESET_PPR

    call = fake_client["calls"][0]
    assert call["output_config"] == {"effort": "medium"} and SCORING_RULES_EFFORT == "medium"
    assert call["max_tokens"] == SCORING_RULES_MAX_TOKENS


def test_anthropic_model_env_var_still_overrides_the_default(fake_client, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    fake_client["response"] = _response(ChatAnswer(answer="ok"))

    run_chat_llm("ctx", "q")

    assert fake_client["calls"][0]["model"] == "claude-sonnet-5-5"


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_unusable_stop_reasons_raise_llm_response_error(fake_client, stop_reason):
    fake_client["response"] = _response(None, stop_reason=stop_reason)

    with pytest.raises(LLMResponseError) as excinfo:
        run_chat_llm("ctx", "q")

    assert excinfo.value.stop_reason == stop_reason


def test_missing_parsed_output_raises_instead_of_returning_none(fake_client):
    fake_client["response"] = _response(None, stop_reason="end_turn")

    with pytest.raises(LLMResponseError):
        run_chat_llm("ctx", "q")


def test_missing_api_key_still_fails_fast(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY is not set"):
        run_chat_llm("ctx", "q")
