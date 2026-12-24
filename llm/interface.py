from __future__ import annotations

import os
from typing import Literal, TypeVar

import anthropic
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from pipeline.scoring import ScoringRules

DEFAULT_MODEL = "claude-haiku-5-5"

Effort = Literal["low", "medium", "high"]

# Haiku 5.5 thinks adaptively by default, and thinking tokens count against
# max_tokens - the old 1024 cap could stop a response mid-thought with no
# output at all. Effort steers how much it thinks (and so output cost): chat
# answers and start/sit calls get the deepest reasoning, the scoring-rule
# parser is a narrow extraction task that runs once per settings save.
CHAT_EFFORT: Effort = "high"
CHAT_MAX_TOKENS = 8192
SCORING_RULES_EFFORT: Effort = "medium"
SCORING_RULES_MAX_TOKENS = 4096

RECENCY_WEIGHTING_GUIDANCE = (
    "The context separates a player's this-season stats from their last-season stats — "
    "never average or blend the two yourself. This season's games, injury reports, and "
    "news (depth-chart moves, a new starting QB, a scheme or coaching change, a trade) "
    "are the primary signal; treat them as far more predictive of what happens next than "
    "how the player performed last season. Last season's numbers are lower-confidence "
    "background, useful mainly when this season's sample is small (0-2 games) or absent — "
    "lean on them only to the extent this season's data doesn't yet answer the question, "
    "and say so explicitly (e.g. 'with only one game of current-season data, last season's "
    "usage is still informative here') rather than citing both seasons as if equally strong "
    "evidence. If news describes a change that would make last season's stats stop applying "
    "(new team, new role, new starter under center), say so and discount them accordingly. "
    "If the context includes a note that historical projections/news aren't available for a "
    "past week, state that limitation plainly in your answer rather than ignoring it or "
    "answering as if you had the full picture for that week. If the context instead notes "
    "that a future week hasn't been prepared yet (no projection exists for it), you may "
    "still reason from current-form trends, but say plainly that you don't have a specific "
    "projection for that week rather than presenting the trend as if it were one."
)

SYSTEM_PROMPT = (
    "You are a fantasy football analyst. "
    "Use only the provided context — do not rely on outside knowledge of players. "
    "Explain your reasoning clearly and explicitly assess risk. "
    + RECENCY_WEIGHTING_GUIDANCE
)


class LLMResponseError(RuntimeError):
    """The model returned no usable structured output.

    `stop_reason` says why: "refusal" (the model's safety classifiers declined
    the request - the caller's input is the likely cause), "max_tokens" (it ran
    out of room, usually while thinking), or anything else unexpected.
    """

    def __init__(self, stop_reason: str | None, message: str) -> None:
        super().__init__(message)
        self.stop_reason = stop_reason


class RecommendationDetails(BaseModel):
    confidence: float = Field(ge=0, le=1, description="Confidence between 0 and 1")
    key_factors: list[str] = Field(description="Main reasons for the recommendation")
    risk_factors: list[str] = Field(description="Risks that could invalidate it")


class Recommendation(RecommendationDetails):
    """The CLI decision engine compares exactly two players."""

    start: str = Field(description="The player to start")
    bench: str = Field(description="The player to bench")


class ChatRecommendation(RecommendationDetails):
    start: list[str] = Field(description="One exact player name per starter, best pick first")
    bench: list[str] = Field(description="One exact player name per remaining candidate")


class ChatAnswer(BaseModel):
    answer: str = Field(description="Prose answer to the user's fantasy football question")
    recommendation: ChatRecommendation | None = Field(
        default=None,
        description=(
            "A start/bench recommendation, populated only when the question is a "
            "start/sit or flex-style comparison; left unset for any other question."
        ),
    )


CHAT_SYSTEM_PROMPT = (
    "You are a fantasy football analyst answering questions in a chat interface. "
    "Use only the provided context — do not rely on outside knowledge of players. "
    "Use history to understand follow-ups. The current context supplies the eligible "
    "players and the latest data for this question. Explain your reasoning clearly. "
    "For start/sit and flex choices among two or more players, compare every candidate. "
    "Put exactly the requested number of picks (default one) in recommendation.start "
    "and all remaining candidates in recommendation.bench. For example, picking two "
    "of five means two starters and three on the bench. Copy each full player name "
    "from its context heading exactly once, one name per array item. Keep comments "
    "and caveats in the prose. Lead the answer with the same picks and include "
    "confidence between 0 and 1 and key/risk factors in the recommendation. For "
    "any other question (a single player's outlook, a trade evaluation, or a "
    "general question), leave `recommendation` unset and answer only in `answer`. "
    + RECENCY_WEIGHTING_GUIDANCE
)


T = TypeVar("T", bound=BaseModel)


def _parse_structured(
    *,
    system: str,
    messages: list[dict[str, str]],
    output_format: type[T],
    effort: Effort,
    max_tokens: int,
) -> T:
    """One structured-output call with the shared key check, effort, and
    stop-reason handling. Fails fast with RuntimeError when the key is unset.
    """
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    client = anthropic.Anthropic(api_key=api_key)
    model = os.getenv("ANTHROPIC_MODEL", DEFAULT_MODEL)

    # create() rather than parse(): parse() validates the text against
    # `output_format` inside the request, so a refusal (non-JSON prose) or a
    # max_tokens cut-off (truncated JSON) would raise ValidationError before
    # stop_reason could be read. Build the same json_schema format parse()
    # would, check stop_reason, and only then validate.
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=messages,
        output_config={
            "effort": effort,
            "format": {
                "type": "json_schema",
                "schema": anthropic.transform_schema(output_format.model_json_schema()),
            },
        },
    )
    if response.stop_reason == "refusal":
        raise LLMResponseError("refusal", "The model declined to answer this request.")
    if response.stop_reason == "max_tokens":
        raise LLMResponseError(
            "max_tokens", f"The model ran out of output room ({max_tokens} tokens) before answering."
        )
    # Thinking blocks come first with adaptive thinking - select by type.
    text = "".join(block.text for block in response.content if block.type == "text")
    if not text.strip():
        raise LLMResponseError(
            response.stop_reason,
            f"The model returned no structured output (stop_reason={response.stop_reason}).",
        )
    # A schema-valid response can still break a constraint the API's schema
    # can't express (e.g. confidence outside 0-1); that surfaces as a
    # pydantic.ValidationError, which /scoring-rules already maps to a 400.
    return output_format.model_validate_json(text)


def run_chat_llm(
    context: str,
    message: str,
    history: list[dict[str, str]] | None = None,
) -> ChatAnswer:
    messages = [dict(turn) for turn in (history or [])]
    messages.append({"role": "user", "content": f"Context:\n{context}\n\nQuestion: {message}"})
    return _parse_structured(
        system=CHAT_SYSTEM_PROMPT,
        messages=messages,
        output_format=ChatAnswer,
        effort=CHAT_EFFORT,
        max_tokens=CHAT_MAX_TOKENS,
    )


def run_llm(context: str, question: str | None = None) -> Recommendation:
    user_input = (
        f"Context:\n{context}\n\n"
        f"Question: {question or 'Provide a start/sit recommendation.'}"
    )
    return _parse_structured(
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_input}],
        output_format=Recommendation,
        effort=CHAT_EFFORT,
        max_tokens=CHAT_MAX_TOKENS,
    )


def parse_custom_scoring_rules(base: ScoringRules, description: str) -> ScoringRules:
    """Turn a free-text description of league-scoring modifications into a
    full ScoringRules, seeded from `base` (docs/superpowers/specs/2026-09-19-
    custom-league-scoring-design.md). Runs once, at settings-save time
    (POST /scoring-rules) - never per chat message.
    """
    prompt = (
        "A fantasy football league's base scoring rules are (points per unit):\n"
        f"{base.model_dump_json(indent=2)}\n\n"
        "The user describes how their league's rules differ from this base:\n"
        f'"{description}"\n\n'
        "Return the full set of scoring rules with only the described "
        "categories changed - every field the description doesn't mention "
        "must keep its base value exactly."
    )
    return _parse_structured(
        system=(
            "You configure fantasy football scoring rules from a user's "
            "description. Only change what the user actually describes."
        ),
        messages=[{"role": "user", "content": prompt}],
        output_format=ScoringRules,
        effort=SCORING_RULES_EFFORT,
        max_tokens=SCORING_RULES_MAX_TOKENS,
    )


if __name__ == "__main__":
    load_dotenv()
    rec = run_llm("Player A: 18 pts avg. Player B: 12 pts avg.", "Who should I start?")
    print(rec)
