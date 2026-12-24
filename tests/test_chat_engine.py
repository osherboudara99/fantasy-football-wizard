import polars as pl
import pytest

from llm.interface import ChatAnswer, ChatRecommendation, LLMResponseError
from pipeline.chat_engine import NoPlayersFoundError, chat, resolve_chat_players
from retrieval.news_retriever import NewsItem


def _fixture_tables():
    """Round per-game rates so the math is easy to hand-check: Love = 100
    rec_yards + 5 receptions/game -> PPR 15.0/game. Goff = 50 rec_yards + 5
    receptions -> PPR 10.0. Nix = 70 rec_yards + 5 receptions -> PPR 12.0.
    """
    player_stats = pl.DataFrame([
        {"player_id": pid, "player_name": name, "season": 2026, "week": w,
         "pass_yards": 0, "pass_tds": 0, "pass_interceptions": 0, "pass_2pt": 0,
         "rush_yards": 0, "rush_tds": 0, "rush_2pt": 0, "rush_attempts": 0,
         "receptions": 5, "rec_yards": rec_yards, "rec_tds": 0, "rec_2pt": 0, "fumbles_lost": 0}
        for pid, name, rec_yards in [
            ("00-love", "Jordan Love", 100), ("00-goff", "Jared Goff", 50), ("00-nix", "Bo Nix", 70),
        ]
        for w in range(1, 5)
    ])
    projections = pl.DataFrame({
        "player_id": ["00-love", "00-goff", "00-nix"],
        "player_name": ["Jordan Love", "Jared Goff", "Bo Nix"],
        "season": [2026, 2026, 2026], "week": [5, 5, 5],
        "pass_yards": [0, 0, 0], "pass_tds": [0, 0, 0], "pass_interceptions": [0, 0, 0],
        "pass_2pt": [0, 0, 0], "rush_yards": [0, 0, 0], "rush_tds": [0, 0, 0],
        "rush_2pt": [0, 0, 0], "rush_attempts": [0, 0, 0],
        "receptions": [5, 5, 5], "rec_yards": [80, 60, 70], "rec_tds": [0, 0, 0],
        "rec_2pt": [0, 0, 0], "fumbles_lost": [0, 0, 0],
    })
    injuries = pl.DataFrame({
        "player_id": ["00-love"], "player_name": ["Jordan Love"],
        "status": ["Questionable"], "practice_level": ["Full practice Friday"],
    })
    return {"player_stats": player_stats, "projections": projections, "injuries": injuries}


def _news_item(name, link="https://example.com/a"):
    return NewsItem(
        title=f"{name} update", snippet=f"{name} update\nDetails.",
        link=link, source="ESPN", published_at="2026-09-01T00:00:00+00:00",
    )


@pytest.fixture
def stub_run_chat_llm(monkeypatch):
    """Capture what chat() sends to the LLM without spending a real API call."""
    calls = {}

    def fake(context, message, history=None):
        calls.update(context=context, message=message, history=history)
        return ChatAnswer(answer="Start Jordan Love, he has the better matchup.")

    monkeypatch.setattr("pipeline.chat_engine.run_chat_llm", fake)
    return calls


def test_resolve_chat_players_prefers_mentions_then_extracted_text():
    result = resolve_chat_players(
        "Should I start Bo Nix or @Jordan Love?", ["Jordan Love"], known_names=["Bo Nix", "Jordan Love"]
    )
    assert result == ["Jordan Love", "Bo Nix"]


def test_resolve_chat_players_deduplicates_case_insensitively():
    result = resolve_chat_players("jordan love?", ["Jordan Love"], known_names=["Jordan Love"])
    assert result == ["Jordan Love"]


def test_resolve_chat_players_raises_when_nothing_found():
    with pytest.raises(NoPlayersFoundError):
        resolve_chat_players("How's the waiver wire looking?", [], known_names=["Jordan Love"])


def test_chat_matches_punctuation_and_surnames_without_consuming_extra_players():
    names = ["Ja'Marr Chase", "A.J. Brown", "Chase Brown", "Malik Nabers", "Jordan Love"]
    message = "I love AJ Brown, but should I start Chase Brown, Ja’Marr Chase or nabers?"
    assert resolve_chat_players(message, [], known_names=names) == [
        "A.J. Brown", "Chase Brown", "Ja'Marr Chase", "Malik Nabers",
    ]


def test_lowercase_words_after_prepositions_do_not_add_players():
    names = ["Mike Evans", "DJ Moore", "Hunter Long", "Cooper Rush"]
    question = "Should I start Mike Evans or DJ Moore? Is either out for long?"
    assert resolve_chat_players(question, [], known_names=names) == names[:2]
    assert resolve_chat_players("Mike Evans with rush yards?", [], known_names=names) == names[:1]
    assert resolve_chat_players("Should I start long?", [], known_names=names) == ["Hunter Long"]


def test_ambiguous_surname_needs_clarification_or_unique_prior_reference():
    names = ["DJ Moore", "David Moore", "Malik Nabers"]
    with pytest.raises(NoPlayersFoundError, match="full name"):
        resolve_chat_players("Moore or Nabers?", [], known_names=names)
    history = [{"role": "user", "content": "D.J. Moore or Malik Nabers?"}]
    assert resolve_chat_players("How is Moore's ankle?", [], history, names) == ["DJ Moore"]


@pytest.mark.parametrize(("question", "mentions"), [
    ("Should I start DJ Moore or Malik Nabers if Moore is healthy?", []),
    ("If Moore is healthy, should I start DJ Moore or Malik Nabers?", []),
    ("Should I start Moore or Malik Nabers?", ["DJ Moore"]),
])
def test_current_names_disambiguate_surnames_before_history(question, mentions):
    names = ["DJ Moore", "David Moore", "Malik Nabers"]
    history = [{"role": "user", "content": "What about David Moore?"}]
    assert resolve_chat_players(question, mentions, history, names) == ["DJ Moore", "Malik Nabers"]


def test_current_surname_stays_ambiguous_with_two_current_matches():
    history = [{"role": "user", "content": "How is DJ Moore doing?"}]
    with pytest.raises(NoPlayersFoundError, match="full name"):
        resolve_chat_players(
            "DJ Moore or David Moore if Moore plays?", [], history, ["DJ Moore", "David Moore"]
        )


def test_replay_keeps_the_entire_comparison_after_a_pronoun():
    names = ["Malik Nabers", "Mike Evans"]
    history = [
        {"role": "user", "content": "Should I start Malik Nabers?"},
        {"role": "user", "content": "Should I start him over Mike Evans?"},
    ]
    assert resolve_chat_players("Which of them has a safer floor?", [], history, names) == [
        "Mike Evans", "Malik Nabers",
    ]


def test_follow_up_uses_latest_group_but_explicit_new_question_stands_alone():
    names = ["Malik Nabers", "Mike Evans", "KC Concepcion"]
    history = [
        {"role": "user", "content": "Malik Nabers?"},
        {"role": "user", "content": "Mike Evans vs K.C. Concepcion?"},
    ]
    assert resolve_chat_players("Which of them?", [], history, names) == names[1:]
    assert resolve_chat_players("Nabers, is he healthy?", [], history, names) == names[:1]
    with pytest.raises(NoPlayersFoundError):
        resolve_chat_players("How does PPR work?", [], history, names)


@pytest.mark.parametrize("question", [
    "Pick two from everyone discussed above plus Mike Evans",
    "Compare Mike Evans with the players we mentioned earlier",
    "Add Mike Evans to all of them",
])
def test_follow_up_combines_an_explicit_group_with_a_new_player(question):
    names = ["Malik Nabers", "DJ Moore", "Mike Evans"]
    history = [{"role": "user", "content": "Should I start Malik Nabers or DJ Moore?"}]
    assert resolve_chat_players(question, [], history, names) == ["Mike Evans", *names[:2]]


@pytest.mark.parametrize("question", [
    "Should I start him over Mike Evans or DJ Moore?",
    "Should I start Mike Evans or DJ Moore over him?",
    "Should I start him versus Mike Evans or DJ Moore?",
    "Should I start Mike Evans or DJ Moore instead of him?",
    "Should I start him instead of Mike Evans or DJ Moore?",
    "Should I start Mike Evans or DJ Moore vs. him?",
])
def test_comparison_includes_pronoun_with_multiple_new_candidates(question):
    history = [{"role": "user", "content": "Should I start Malik Nabers?"}]
    names = ["Mike Evans", "DJ Moore", "Malik Nabers"]
    assert resolve_chat_players(question, [], history, names) == names


def test_reference_to_one_earlier_player_does_not_expand_the_group():
    names = ["Malik Nabers", "DJ Moore", "Mike Evans"]
    history = [{"role": "user", "content": "Should I start Malik Nabers or DJ Moore?"}]
    question = "I mentioned DJ Moore earlier. Should I start him or Mike Evans?"
    assert resolve_chat_players(question, [], history, names) == ["DJ Moore", "Mike Evans"]


@pytest.mark.parametrize(("message", "expected"), [
    ("Pick two from Malik Nabers, DJ Moore and Mike Evans if all three are healthy",
     ["Malik Nabers", "DJ Moore", "Mike Evans"]),
    ("Mike Evans is healthy. Should I start DJ Moore over him?", ["Mike Evans", "DJ Moore"]),
    ("If Mike Evans plays, start DJ Moore over him?", ["Mike Evans", "DJ Moore"]),
    ("Mike Evans or DJ Moore if everyone is healthy?", ["Mike Evans", "DJ Moore"]),
    ("Should I start Mike Evans or DJ Moore if both of them play?", ["Mike Evans", "DJ Moore"]),
])
def test_current_list_references_do_not_import_unrelated_players(message, expected):
    names = ["Malik Nabers", "DJ Moore", "Mike Evans", "Jordan Love"]
    history = [{"role": "user", "content": "How about Jordan Love?"}]
    assert resolve_chat_players(message, [], history, names) == expected


def test_follow_up_cannot_expand_context_beyond_player_limit():
    names = [f"Player Number{i}" for i in range(11)]
    history = [{"role": "user", "content": name} for name in names]
    with pytest.raises(NoPlayersFoundError, match="10 players"):
        resolve_chat_players("Rank everyone", [], history, names)


def test_chat_builds_context_for_all_resolved_players(stub_run_chat_llm):
    result = chat(
        "Should I start Jordan Love or Jared Goff?",
        mentioned_players=["Jordan Love", "Jared Goff"],
        season=2026, week=5,
        tables=_fixture_tables(),
        news_fn=lambda *_: [],
    )
    assert "Jordan Love:" in stub_run_chat_llm["context"]
    assert "Jared Goff:" in stub_run_chat_llm["context"]
    assert result.players_discussed == ["Jordan Love", "Jared Goff"]
    assert result.week == 5
    assert result.answer == "Start Jordan Love, he has the better matchup."


def test_chat_passes_history_through_to_the_llm(stub_run_chat_llm):
    history = [{"role": "user", "content": "Who's playing this week?"}]
    chat(
        "What about Bo Nix?",
        mentioned_players=["Bo Nix"],
        season=2026, week=5,
        history=history,
        tables=_fixture_tables(),
        news_fn=lambda *_: [],
    )
    assert stub_run_chat_llm["history"] == history


def test_chat_collects_and_deduplicates_sources_across_players(stub_run_chat_llm):
    shared = _news_item("shared", link="https://example.com/shared")

    def news_fn(player_id, player_name):
        return [shared] if player_name in ("Jordan Love", "Jared Goff") else []

    result = chat(
        "Should I start Jordan Love or Jared Goff?",
        mentioned_players=["Jordan Love", "Jared Goff"],
        season=2026, week=5,
        tables=_fixture_tables(),
        news_fn=news_fn,
    )
    assert result.sources == [shared]


def test_chat_passes_through_a_recommendation_when_the_llm_returns_one(monkeypatch):
    rec = ChatRecommendation(
        start=["Jordan Love"], bench=["Jared Goff"], confidence=0.8,
        key_factors=["Better matchup"], risk_factors=[],
    )
    monkeypatch.setattr(
        "pipeline.chat_engine.run_chat_llm",
        lambda *_a, **_k: ChatAnswer(answer="Start Jordan Love.", recommendation=rec),
    )
    result = chat(
        "Should I start Jordan Love or Jared Goff?",
        mentioned_players=["Jordan Love", "Jared Goff"],
        season=2026, week=5,
        tables=_fixture_tables(),
        news_fn=lambda *_: [],
    )
    assert result.recommendation == rec


def test_chat_leaves_recommendation_none_for_a_general_question(stub_run_chat_llm):
    result = chat(
        "How many points will Jordan Love score?",
        mentioned_players=["Jordan Love"],
        season=2026, week=5,
        tables=_fixture_tables(),
        news_fn=lambda *_: [],
    )
    assert result.recommendation is None


@pytest.mark.parametrize(("start", "bench"), [
    (["Somebody Else"], ["Jared Goff"]),
    (["Jordan Love"], ["jordan love"]),
    (["Jordan Love", "Jordan Love"], ["Jared Goff"]),
    (["Jordan Love"], []),
    ([], ["Jordan Love", "Jared Goff"]),
    (["Jordan Love and Jared Goff"], []),
])
def test_chat_rejects_invalid_lineups(monkeypatch, start, bench):
    rec = ChatRecommendation(
        start=start, bench=bench, confidence=0.8,
        key_factors=[], risk_factors=[],
    )
    monkeypatch.setattr(
        "pipeline.chat_engine.run_chat_llm",
        lambda *_a, **_k: ChatAnswer(answer="x", recommendation=rec),
    )
    with pytest.raises(LLMResponseError, match="each candidate"):
        chat(
            "Should I start Jordan Love or Jared Goff?",
            mentioned_players=["Jordan Love", "Jared Goff"],
            season=2026, week=5,
            tables=_fixture_tables(),
            news_fn=lambda *_: [],
        )


def test_chat_passes_scoring_rules_through_to_context(stub_run_chat_llm):
    from pipeline.scoring import PRESET_STANDARD

    chat(
        "Should I start Jordan Love or Jared Goff?",
        mentioned_players=["Jordan Love", "Jared Goff"],
        season=2026, week=5,
        tables=_fixture_tables(), news_fn=lambda *_: [],
        scoring_rules=PRESET_STANDARD,
    )
    # Love's PPR season avg would be 15.0 (10.0 rec_yards + 5.0 reception credit).
    # Standard drops the reception credit entirely - if scoring_rules were being
    # silently ignored, "15.0" would still show up; it must not.
    assert "15.0" not in stub_run_chat_llm["context"]
    assert "10.0 season avg" in stub_run_chat_llm["context"]


def test_chat_flags_a_question_as_future_when_asked_far_beyond_the_target(
    monkeypatch, stub_run_chat_llm
):
    monkeypatch.setattr("pipeline.decision_engine.target_season_week", lambda: (2026, 5))
    chat(
        "What about Jordan Love in week 10?",
        mentioned_players=["Jordan Love"],
        season=2026, week=10,
        tables=_fixture_tables(), news_fn=lambda *_: [],
    )
    assert "hasn't been prepared yet" in stub_run_chat_llm["context"]


def test_chat_flags_a_question_as_historical_even_with_no_later_game_for_that_player(
    monkeypatch, stub_run_chat_llm
):
    """Same gap as decision_engine's equivalent test: the per-player fallback
    heuristic alone can't tell "most recently played week" apart from "hasn't
    happened yet" - comparing against the real target (mocked well past the
    fixture's last played week) must still surface the disclaimer.
    """
    monkeypatch.setattr("pipeline.decision_engine.target_season_week", lambda: (2026, 8))
    chat(
        "What about Jordan Love in week 4?",
        mentioned_players=["Jordan Love"],
        season=2026, week=4,
        tables=_fixture_tables(), news_fn=lambda *_: [],
    )
    assert "only the real stat line above reflects week 4 itself" in stub_run_chat_llm["context"]
