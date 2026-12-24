"""Chat engine: generalizes decision_engine.decide() beyond a fixed two-player
start/sit question (docs/superpowers/specs/2026-09-09-chat-assistant-design.md).

Players can come from mentions, plain names or prior questions. The response only
carries a start/bench recommendation when the LLM judges the question to be
shaped that way, and always carries the news sources it drew on.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

import polars as pl

from llm.interface import ChatRecommendation, LLMResponseError, run_chat_llm
from pipeline.chat_players import NoPlayersFoundError, PlayerNameIndex, resolve_chat_players
from pipeline.context_builder import build_context
from pipeline.decision_engine import (
    is_future_query,
    is_historical_query,
    resolve_season,
    resolve_week,
)
from pipeline.scoring import ScoringRules
from retrieval.news_retriever import NewsItem, retrieve_news

logger = logging.getLogger("ffw.chat_engine")

__all__ = ["ChatResult", "NoPlayersFoundError", "chat", "resolve_chat_players"]


@dataclass
class ChatResult:
    """A chat answer plus everything that produced it, for the API/UI to render."""

    answer: str
    sources: list[NewsItem]
    players_discussed: list[str]
    recommendation: ChatRecommendation | None
    week: int
    context: str


def _check_recommendation(recommendation: ChatRecommendation | None, players: list[str]) -> None:
    """Each candidate must appear exactly once, even for multi-slot lineups."""
    if recommendation is None:
        return
    candidates = PlayerNameIndex(players)
    starters = [candidates.canonical_name(name) for name in recommendation.start]
    bench = [candidates.canonical_name(name) for name in recommendation.bench]
    if not starters or sorted(starters + bench) != sorted(players):
        raise LLMResponseError("invalid_lineup", "Expected each candidate exactly once.")
    recommendation.start = starters
    recommendation.bench = bench


def chat(
    message: str,
    mentioned_players: list[str] | None = None,
    season: int | None = None,
    week: int | None = None,
    history: list[dict[str, str]] | None = None,
    tables: dict[str, pl.DataFrame] | None = None,
    news_fn: Callable[[str | None, str], list[NewsItem]] | None = None,
    scoring_rules: ScoringRules | None = None,
) -> ChatResult:
    """Answer any fantasy-football question about the resolved players.

    `tables`/`news_fn` are injectable for tests, matching decision_engine.decide().
    `news_fn` defaults to the real Chroma-backed retriever; every NewsItem it
    returns is collected (de-duplicated by link) into the response's sources.
    `scoring_rules` defaults to full PPR when omitted (build_context's own
    default) - see docs/superpowers/specs/2026-09-19-custom-league-scoring-design.md.
    """
    mentioned_players = mentioned_players or []
    history = history or []
    names = None
    if tables is not None:
        names = tables["player_stats"]["player_name"].drop_nulls().unique().to_list()
    players = resolve_chat_players(message, mentioned_players, history, names)
    resolved_week = resolve_week(message, week)
    resolved_season = resolve_season(season)
    logger.info(
        "resolved players=%s (mentioned=%s) season=%s week=%s history_turns=%d",
        players, mentioned_players, resolved_season, resolved_week, len(history),
    )

    news_fn = news_fn if news_fn is not None else retrieve_news
    collected: list[NewsItem] = []

    def _tracking_news_fn(player_id: str | None, player_name: str) -> list[NewsItem]:
        items = news_fn(player_id, player_name)
        collected.extend(items)
        return items

    context = build_context(
        players, resolved_season, resolved_week,
        tables=tables, news_fn=_tracking_news_fn, scoring_rules=scoring_rules,
        is_historical=is_historical_query(resolved_season, resolved_week),
        is_future=is_future_query(resolved_season, resolved_week),
    )
    logger.info("context built: %d chars, %d news items", len(context), len(collected))
    answer = run_chat_llm(context, message, history)
    if answer.recommendation is not None:
        logger.info(
            "LLM recommendation: start=%r bench=%r confidence=%s",
            answer.recommendation.start, answer.recommendation.bench,
            answer.recommendation.confidence,
        )
    _check_recommendation(answer.recommendation, players)

    seen_links: set[str] = set()
    sources: list[NewsItem] = []
    for item in collected:
        if item.link not in seen_links:
            seen_links.add(item.link)
            sources.append(item)

    return ChatResult(
        answer=answer.answer,
        sources=sources,
        players_discussed=players,
        recommendation=answer.recommendation,
        week=resolved_week,
        context=context,
    )
