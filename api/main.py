"""FastAPI layer over the chat pipeline (README §14, chat design spec).

Run locally:
    uvicorn api.main:app --reload

The API owns no logic of its own: it validates input, calls `chat()`, and maps
pipeline errors onto status codes. Everything else - data access, context
assembly, the Anthropic key - stays server-side in the pipeline modules.
"""
from __future__ import annotations

import logging
import os
import time

from contextlib import asynccontextmanager
from typing import Annotated, Literal

import anthropic
import pydantic
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, StringConstraints
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

from llm.interface import ChatRecommendation, LLMResponseError, Recommendation, parse_custom_scoring_rules
from pipeline.chat_engine import chat
from pipeline.chat_players import MAX_CHAT_PLAYERS, NoPlayersFoundError
from pipeline.context_builder import PlayerNotFoundError
from pipeline.decision_engine import DataUnavailableError, DecisionError
from pipeline.entity_extraction import known_player_names
from pipeline.gcs_sync import sync_from_gcs
from pipeline.scoring import PRESET_HALF_PPR, PRESET_PPR, PRESET_STANDARD, ScoringRules

# The frontend is a separate origin in dev (Vite on 5173) and in prod (Cloudflare
# Pages), so the allowed origins have to be configurable per deployment.
DEFAULT_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"

# Every request that reaches chat() costs a paid LLM call whose price scales with
# the input. Cap the message, each history turn, each player name, and the number
# of mentions/history turns so a caller can't turn one request into a six-figure-
# token bill. Worst case (20 max-length assistant turns + a max-length message)
# is ~200k chars, roughly 50k input tokens - about 5 cents on Haiku 4.5.
#
# User text (the message and user history turns) gets room for a long, detailed
# question. Assistant turns are the model's own earlier answers echoed back by
# the frontend, which run to llm/interface.py's max_tokens=1024 (several
# thousand characters) - capping them at the user limit is what broke every
# follow-up message with a 422.
MAX_QUESTION_LENGTH = 4000
MAX_ASSISTANT_TURN_LENGTH = 10000
MAX_PLAYER_NAME_LENGTH = 100
MAX_MENTIONED_PLAYERS = MAX_CHAT_PLAYERS
MAX_HISTORY_TURNS = 20

DATA_UNAVAILABLE_DETAIL = "Player data is unavailable; try again later."

# CORS is not a defense against abuse - it only constrains browsers, and curl
# ignores it entirely. This caps how many paid LLM calls one caller can trigger
# per hour (README §14). In-process/per-instance counters, not shared across
# replicas - the Cloud Run service MUST be deployed with --max-instances=1 or
# a second instance resets this caller's quota to another 30/hour. See the
# "Deploy-time requirement" note under README §14's rate limiting section.
CHAT_RATE_LIMIT = "30/hour"

load_dotenv()

# Cloud Run ships anything written to stdout/stderr to Cloud Logging, so plain
# stdlib logging is enough - no client library needed. LOG_LEVEL overrides.
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("ffw.api")


def _client_ip(request: Request) -> str:
    """Key the rate limiter by the real caller, not Cloud Run's ingress proxy.

    Cloud Run terminates the connection and forwards to the container from an
    internal proxy address, so every request's raw socket peer
    (get_remote_address's source) would be identical - collapsing every real
    caller into one shared 30/hour bucket instead of 30/hour each.

    Cloud Run's GFE is a single trusted proxy hop directly in front of the
    container: like any reverse proxy, it appends the address it observed to
    the *end* of any X-Forwarded-For header already on the request, so the
    rightmost entry is the one GFE itself attests to. Everything to its left -
    including the entire header, if a caller sends one - is attacker-supplied
    input; trusting the leftmost entry would let a caller dodge the limit by
    sending a fresh fake value on every request. Local dev (nothing in front
    of uvicorn) never sets this header, so this falls back to the socket
    address there.
    """
    forwarded_for = request.headers.get("x-forwarded-for")
    if forwarded_for:
        return forwarded_for.split(",")[-1].strip()
    return get_remote_address(request)


limiter = Limiter(key_func=_client_ip)


def _docs_config() -> dict[str, str | None]:
    """Disable /docs, /redoc, /openapi.json in prod - they advertise the paid
    endpoint's schema. Cloud Run sets GCS_BUCKET; local dev leaves it unset.
    """
    if os.getenv("GCS_BUCKET"):
        return {"docs_url": None, "redoc_url": None, "openapi_url": None}
    return {}


def _maybe_sync_from_gcs() -> None:
    """Download processed data + the Chroma index before serving traffic.

    Cloud Run sets GCS_BUCKET; local dev leaves it unset, so this is a no-op
    and local dev keeps reading data/ and embeddings/ straight off disk.
    """
    bucket = os.getenv("GCS_BUCKET")
    if bucket:
        sync_from_gcs(bucket)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _maybe_sync_from_gcs()
    yield


app = FastAPI(
    title="Fantasy Football Wizard", version="0.1.0", lifespan=lifespan, **_docs_config()
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(SlowAPIMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.getenv("FRONTEND_ORIGINS", DEFAULT_ORIGINS).split(",")
        if origin.strip()
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """One line per request: method, path, status, latency."""
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("%s %s -> unhandled error", request.method, request.url.path)
        raise
    logger.info(
        "%s %s -> %d (%.0f ms)",
        request.method, request.url.path, response.status_code,
        (time.perf_counter() - start) * 1000,
    )
    return response


@app.exception_handler(RequestValidationError)
async def log_validation_error(request: Request, exc: RequestValidationError):
    """Log *which* field failed validation before returning FastAPI's usual 422.

    Only loc/type/msg are logged, never the offending input - request bodies
    carry user chat text and can be large.
    """
    logger.warning(
        "422 on %s %s: %s",
        request.method, request.url.path,
        [
            {"loc": err.get("loc"), "type": err.get("type"), "msg": err.get("msg")}
            for err in exc.errors()
        ],
    )
    return await request_validation_exception_handler(request, exc)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: Annotated[str, StringConstraints(max_length=MAX_ASSISTANT_TURN_LENGTH)]

    @pydantic.model_validator(mode="after")
    def _user_turns_use_the_question_limit(self) -> ChatTurn:
        # A user turn is something the caller typed, so it gets the same cap as
        # `message`; only assistant turns get the larger allowance.
        if self.role == "user" and len(self.content) > MAX_QUESTION_LENGTH:
            raise ValueError(
                f"user history turns must be at most {MAX_QUESTION_LENGTH} characters"
            )
        return self


_SCORING_PRESETS = {"ppr": PRESET_PPR, "half_ppr": PRESET_HALF_PPR, "standard": PRESET_STANDARD}


class ScoringRulesRequest(BaseModel):
    base: Literal["ppr", "half_ppr", "standard", "custom"]
    base_hint: Literal["ppr", "half_ppr", "standard"] = "ppr"
    custom_description: Annotated[str, StringConstraints(max_length=MAX_QUESTION_LENGTH)] | None = None


class ScoringRulesResponse(BaseModel):
    rules: ScoringRules


class ChatRequest(BaseModel):
    message: Annotated[str, StringConstraints(max_length=MAX_QUESTION_LENGTH)]
    mentioned_players: list[Annotated[str, StringConstraints(max_length=MAX_PLAYER_NAME_LENGTH)]] = (
        Field(default_factory=list, max_length=MAX_MENTIONED_PLAYERS)
    )
    season: int | None = Field(
        default=None, description="Defaults to the season the processed data targets"
    )
    week: int | None = Field(
        default=None, description="Defaults to the week the processed data describes"
    )
    history: list[ChatTurn] = Field(default_factory=list, max_length=MAX_HISTORY_TURNS)
    scoring_rules: ScoringRules | None = Field(
        default=None, description="Defaults to full PPR when omitted"
    )


class SourceItem(BaseModel):
    title: str
    link: str
    source: str
    published_at: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    players_discussed: list[str]
    recommendation: ChatRecommendation | Recommendation | None
    week: int
    # The assembled context travels with the answer so the UI can show what the
    # answer was actually based on (README §10's debug view).
    context: str


def _llm_response_http_error(exc: LLMResponseError, what: str) -> HTTPException:
    """Map a model response with no usable output onto a status code.

    A refusal comes from the model's safety classifiers judging the request,
    so it's the caller's input (400); running out of tokens or an empty
    response is a server-side problem the caller can't fix by rephrasing (502).
    """
    if exc.stop_reason == "refusal":
        logger.warning("%s refused by the model", what)
        return HTTPException(
            status_code=400, detail="The assistant couldn't answer that request - try rephrasing it."
        )
    logger.error("%s returned no usable output: %s", what, exc)
    return HTTPException(
        status_code=502, detail="The assistant didn't return a usable answer, try again shortly."
    )


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe - also what Cloud Run hits before serving traffic."""
    return {"status": "ok"}


@app.get("/players")
def players() -> list[str]:
    """Every player the processed data knows about, for the frontend's @-mention search."""
    try:
        return known_player_names()
    except FileNotFoundError as exc:
        # Missing local file (GCS sync failed, or hasn't run yet) - same outage
        # signal as DataUnavailableError, just from a different failure mode.
        raise HTTPException(status_code=503, detail=DATA_UNAVAILABLE_DETAIL) from exc


@app.post("/scoring-rules", response_model=ScoringRulesResponse)
@limiter.limit(CHAT_RATE_LIMIT)
def scoring_rules_endpoint(request: Request, rules_request: ScoringRulesRequest) -> ScoringRulesResponse:
    """Resolve a scoring tier to its weights - a preset directly, or a Custom
    description parsed once by the LLM. The frontend saves the *result* to
    localStorage and sends it with every /chat call, so this never runs per
    chat message (README §14 / custom-league-scoring design spec).
    """
    if rules_request.base != "custom":
        return ScoringRulesResponse(rules=_SCORING_PRESETS[rules_request.base])
    if not rules_request.custom_description:
        raise HTTPException(
            status_code=400, detail="custom_description is required when base is 'custom'."
        )
    try:
        rules = parse_custom_scoring_rules(
            _SCORING_PRESETS[rules_request.base_hint], rules_request.custom_description
        )
    except pydantic.ValidationError as exc:
        logger.warning("custom scoring parse produced invalid rules: %s", exc)
        # The LLM's output didn't validate as a ScoringRules (e.g. an out-of-range
        # weight) - the caller's description is the likely cause, not the server.
        raise HTTPException(
            status_code=400,
            detail="Could not parse your scoring description into valid rules - "
            "try being more specific.",
        ) from exc
    except LLMResponseError as exc:
        raise _llm_response_http_error(exc, "custom scoring parse") from exc
    except anthropic.APIError as exc:
        logger.error("custom scoring parse failed calling Anthropic: %r", exc)
        # Anthropic API timeout/outage/error - nothing the caller can fix by
        # retrying their input, so signal it as an upstream failure instead.
        raise HTTPException(
            status_code=502,
            detail="Scoring rule parsing is temporarily unavailable, try again shortly.",
        ) from exc
    return ScoringRulesResponse(rules=rules)


@app.post("/chat", response_model=ChatResponse)
@limiter.limit(CHAT_RATE_LIMIT)
def chat_endpoint(request: Request, chat_request: ChatRequest) -> ChatResponse:
    """Answer any fantasy-football question about the mentioned/named players.

    Takes the raw `Request` too (unused directly) because slowapi's `@limiter.limit`
    reads the caller's address off it - the parameter name `request` is what
    `get_remote_address` expects to find.
    """
    logger.info(
        "chat request: message_len=%d mentioned=%d week=%s season=%s "
        "history_turns=%d history_lens=%s custom_scoring=%s",
        len(chat_request.message), len(chat_request.mentioned_players),
        chat_request.week, chat_request.season, len(chat_request.history),
        [(turn.role, len(turn.content)) for turn in chat_request.history],
        chat_request.scoring_rules is not None,
    )
    try:
        result = chat(
            chat_request.message,
            mentioned_players=chat_request.mentioned_players,
            season=chat_request.season,
            week=chat_request.week,
            history=[turn.model_dump() for turn in chat_request.history],
            scoring_rules=chat_request.scoring_rules,
        )
    except NoPlayersFoundError as exc:
        logger.info("chat failed with NoPlayersFoundError: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PlayerNotFoundError as exc:
        logger.info("chat failed with PlayerNotFoundError: %s", exc)
        # Unknown player or a week the data doesn't cover: the caller's input is
        # wrong, not the server - 404 rather than a 500 stack trace.
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except DataUnavailableError as exc:
        logger.error("chat failed with DataUnavailableError: %s", exc)
        # The refresh job hasn't populated data/ - nothing the caller can fix, and
        # the underlying message names server paths, so don't echo it back.
        raise HTTPException(status_code=503, detail=DATA_UNAVAILABLE_DETAIL) from exc
    except FileNotFoundError as exc:
        logger.error("chat failed with FileNotFoundError: %s", exc)
        # Missing local file (GCS sync failed, or hasn't run yet) - same outage
        # signal as DataUnavailableError, just from a different failure mode.
        raise HTTPException(status_code=503, detail=DATA_UNAVAILABLE_DETAIL) from exc
    except DecisionError as exc:
        logger.warning("chat failed with DecisionError: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMResponseError as exc:
        raise _llm_response_http_error(exc, "chat") from exc
    except pydantic.ValidationError as exc:
        # The model's answer broke a constraint its schema couldn't express
        # (e.g. confidence outside 0-1) - a model-side failure, not the caller's.
        logger.error("chat model output failed validation: %s", exc)
        raise HTTPException(
            status_code=502, detail="The assistant didn't return a usable answer, try again shortly."
        ) from exc
    except anthropic.APIError as exc:
        logger.error("chat failed calling Anthropic: %r", exc)
        raise HTTPException(
            status_code=502, detail="The assistant is temporarily unavailable, try again shortly."
        ) from exc

    logger.info(
        "chat ok: players=%s week=%d sources=%d recommendation=%s answer_len=%d",
        result.players_discussed, result.week, len(result.sources),
        result.recommendation is not None, len(result.answer),
    )
    rec = result.recommendation
    # Preserve the original response shape for one-on-one comparisons.
    if rec is not None and len(rec.start) == len(rec.bench) == 1:
        rec = Recommendation(
            start=rec.start[0], bench=rec.bench[0],
            **rec.model_dump(exclude={"start", "bench"}),
        )
    return ChatResponse(
        answer=result.answer,
        sources=[
            SourceItem(title=s.title, link=s.link, source=s.source, published_at=s.published_at)
            for s in result.sources
        ],
        players_discussed=result.players_discussed,
        recommendation=rec,
        week=result.week,
        context=result.context,
    )
