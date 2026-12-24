"""llm/interface.py's request shaping and stop-reason handling, against a fake
Anthropic client - no network, no API key spend."""
from __future__ import annotations

from types import SimpleNamespace

import pydantic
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
    """Patch anthropic.Anthropic with a fake whose messages.create() records its
    kwargs and returns the raw (unparsed) response a test sets via
    `state["response"]` - the shape the real API returns, so refusal text and
    truncated JSON reach our code exactly as they would in production."""
    state: dict = {"calls": []}

    class FakeMessages:
        def create(self, **kwargs):
            state["calls"].append(kwargs)
            return state["response"]

        def parse(self, **kwargs):
            raise AssertionError("parse() validates before stop_reason can be checked - use create()")

    class FakeAnthropic:
        def __init__(self, api_key):
            self.messages = FakeMessages()

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    monkeypatch.setattr(interface.anthropic, "Anthropic", FakeAnthropic)
    return state


def _response(text, stop_reason="end_turn"):
    """A raw Message: a thinking block first (adaptive thinking is on by
    default), then the text block carrying the JSON - selected by type."""
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[
            SimpleNamespace(type="thinking", thinking="", signature="sig"),
            SimpleNamespace(type="text", text=text),
        ],
    )


def test_default_model_is_haiku_5_5():
    assert DEFAULT_MODEL == "claude-haiku-5-5"


def test_chat_uses_high_effort_and_room_for_thinking(fake_client):
    fake_client["response"] = _response(ChatAnswer(answer="Start him.").model_dump_json())

    answer = run_chat_llm("ctx", "Should I start X?", [{"role": "user", "content": "hi"}])

    assert answer.answer == "Start him."
    call = fake_client["calls"][0]
    assert call["model"] == "claude-haiku-5-5"
    assert call["output_config"]["effort"] == "high" and CHAT_EFFORT == "high"
    assert call["output_config"]["format"]["type"] == "json_schema"
    assert "answer" in call["output_config"]["format"]["schema"]["properties"]
    assert call["max_tokens"] == CHAT_MAX_TOKENS > 1024
    assert call["messages"][0] == {"role": "user", "content": "hi"}
    assert call["messages"][-1]["role"] == "user"
    assert "temperature" not in call


def test_chat_model_receives_and_parses_an_array_per_lineup_group(fake_client):
    fake_client["response"] = _response(
        '{"answer":"Start A and B","recommendation":{"start":["A","B"],"bench":["C"],'
        '"confidence":0.8,"key_factors":[],"risk_factors":[]}}'
    )
    answer = run_chat_llm("A, B, C", "Pick two")
    schema = fake_client["calls"][0]["output_config"]["format"]["schema"]
    fields = schema["$defs"]["ChatRecommendation"]["properties"]
    for side in ("start", "bench"):
        assert fields[side]["type"] == "array"
        assert fields[side]["items"]["type"] == "string"
    assert answer.recommendation.start == ["A", "B"]
    assert answer.recommendation.bench == ["C"]


def test_scoring_rules_parse_uses_medium_effort(fake_client):
    fake_client["response"] = _response(PRESET_PPR.model_dump_json())

    assert parse_custom_scoring_rules(PRESET_PPR, "no changes") == PRESET_PPR

    call = fake_client["calls"][0]
    assert call["output_config"]["effort"] == "medium" and SCORING_RULES_EFFORT == "medium"
    assert call["max_tokens"] == SCORING_RULES_MAX_TOKENS


def test_anthropic_model_env_var_still_overrides_the_default(fake_client, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    fake_client["response"] = _response(ChatAnswer(answer="ok").model_dump_json())

    run_chat_llm("ctx", "q")

    assert fake_client["calls"][0]["model"] == "claude-sonnet-5-5"


@pytest.mark.parametrize(
    ("stop_reason", "text"),
    [
        # Codex review on PR #17: the SDK's parse() validates the text before we
        # can look at stop_reason, so these used to surface as ValidationError.
        ("refusal", "I can't help with that request."),
        ("max_tokens", '{"answer": "Start Player A because his targ'),
    ],
)
def test_unusable_stop_reasons_raise_llm_response_error(fake_client, stop_reason, text):
    fake_client["response"] = _response(text, stop_reason=stop_reason)

    with pytest.raises(LLMResponseError) as excinfo:
        run_chat_llm("ctx", "q")

    assert excinfo.value.stop_reason == stop_reason


def test_truncated_scoring_rules_are_not_reported_as_invalid_user_rules(fake_client):
    fake_client["response"] = _response('{"receptions": 0.5, "pass_y', stop_reason="max_tokens")

    with pytest.raises(LLMResponseError) as excinfo:
        parse_custom_scoring_rules(PRESET_PPR, "catches are 0.5")

    assert excinfo.value.stop_reason == "max_tokens"


def test_response_with_no_text_block_raises(fake_client):
    fake_client["response"] = SimpleNamespace(
        stop_reason="end_turn", content=[SimpleNamespace(type="thinking", thinking="", signature="s")]
    )

    with pytest.raises(LLMResponseError):
        run_chat_llm("ctx", "q")


def test_schema_invalid_output_on_a_normal_stop_still_raises_validation_error(fake_client):
    # Out-of-range confidence: the API's schema can't express every Pydantic
    # constraint, so this stays a ValidationError for /scoring-rules' 400 path.
    bad = '{"answer": "x", "recommendation": {"start": ["A"], "bench": ["B"], "confidence": 7, "key_factors": [], "risk_factors": []}}'
    fake_client["response"] = _response(bad)

    with pytest.raises(pydantic.ValidationError):
        run_chat_llm("ctx", "q")


def test_missing_api_key_still_fails_fast(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY is not set"):
        run_chat_llm("ctx", "q")
