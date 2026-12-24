"""Resolve chat references against the roster without changing news tagging."""
from __future__ import annotations

import re
from collections import defaultdict

from pipeline.entity_extraction import known_player_names

MAX_CHAT_PLAYERS = 10
_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}
_WORD = re.compile(r"\w+(?:[.'’]\w+)*")
_PUNCTUATION = str.maketrans("", "", ".'’")
_HISTORICAL_GROUP = re.compile(
    r"\b(?:(?:everyone|everybody|players|options|guys|those|ones) (?:we |you |I )?(?:previously )?"
    r"(?:discussed|mentioned|above|earlier)|(?:previous|earlier) (?:group|players|list))\b", re.I
)
_GROUP = re.compile(
    r"\b(?:everyone|everybody|all (?:of )?(?:them|the players|three|four|five|six|seven|eight|nine|ten|\d+))\b",
    re.I,
)
_HISTORY_REFERENCE = re.compile(r"\b(?:discussed|mentioned|above|earlier|previously)\b", re.I)
_FOLLOW_UP = re.compile(
    r"\b(?:he|his|him|they|their|them|those|these|both|either|which|who should|"
    r"rank|pick|start|sit|bench|flex|what about|how about)\b", re.I
)
_COMPARATOR = r"(?:over|or|vs\.?|versus|against|instead\s+of|rather\s+than)"
_PRONOUN_FIRST = re.compile(rf"\b(?:him|them)\s+{_COMPARATOR}(?=\s)", re.I)
_PRONOUN_LAST = re.compile(rf"\b{_COMPARATOR}\s+(?:him|them)\b", re.I)
_COMPARISON_START = re.compile(
    r"\b(?:start|play|pick|sit|bench|take|choose|prefer|compare)\b|(?<=\w\w)[.!?]\s+", re.I
)


def _references_group(text: str, *, has_names: bool) -> bool:
    """A quantifier can describe the current list or explicitly add a prior group."""
    if _HISTORICAL_GROUP.search(text):
        return True
    group = _GROUP.search(text)
    if not has_names:
        return bool(group or _HISTORY_REFERENCE.search(text))
    if not group:
        return False
    return bool(
        re.search(r"\b(?:plus|to|with|against|versus|vs|and)\s+$", text[:group.start()], re.I)
        or re.match(r"\s+(?:plus|and|against|versus|vs)\b", text[group.end():], re.I)
    )


# For lowercase surnames, require a lineup action or a comparison. General
# prepositions can introduce ordinary prose such as "out for long".
_NAME_CUES = {
    "start", "sit", "bench", "pick", "flex", "trade", "rank", "compare",
    "or", "vs", "versus", "over", "against",
}


class NoPlayersFoundError(ValueError):
    """The question needs a player name or clarification."""


def _normalize(word: str) -> str:
    return word.casefold().removesuffix("'s").removesuffix("’s").translate(_PUNCTUATION)


def _key(name: str) -> tuple[str, ...]:
    return tuple(map(_normalize, _WORD.findall(name)))


class PlayerNameIndex:
    """Map complete names and unambiguous short forms back to roster spelling."""

    def __init__(self, names: list[str]):
        self.full: dict[tuple[str, ...], set[str]] = defaultdict(set)
        self.aliases: dict[tuple[str, ...], set[str]] = defaultdict(set)
        self.surnames: dict[str, set[str]] = defaultdict(set)
        for name in names:
            parts = _key(name)
            if len(parts) < 2:
                continue
            self.full[parts].add(name)
            if parts[-1] in _SUFFIXES:
                parts = parts[:-1]
                self.aliases[parts].add(name)
            self.surnames[parts[-1]].add(name)
        self.max_words = max(map(len, self.full), default=0)

    def canonical_name(self, name: str) -> str:
        """Only accept a complete name here, never a substring or a list of names."""
        key = _key(name)
        choices = self.full.get(key) or self.aliases.get(key)
        return next(iter(choices)) if choices and len(choices) == 1 else name

    def _matches(self, text: str) -> list[set[str]]:
        raw = _WORD.findall(text)
        words = list(map(_normalize, raw))
        matches = []
        i = 0
        while i < len(words):
            # Consume the longest match so "Chase Brown" never adds Ja'Marr Chase.
            for end in range(min(len(words), i + self.max_words), i + 1, -1):
                key = tuple(words[i:end])
                choices = self.full.get(key) or self.aliases.get(key)
                if choices:
                    i = end
                    break
            else:
                word, original = words[i], raw[i]
                name_position = i == 0 or words[i - 1] in _NAME_CUES
                i += 1
                # Ordinary words in follow-ups can also be roster surnames.
                if word in {"all", "still"} or (
                    not name_position and not original[0].isupper()
                    and not original.endswith(("'s", "’s"))
                ):
                    continue
                choices = self.surnames.get(word)
                if not choices:
                    continue
            matches.append(choices)
        return matches

    def find(
        self, text: str, mentions: list[str], previous: set[str], *, historical: bool
    ) -> list[str]:
        # A full name may follow its shorthand ("If Moore plays, start DJ Moore?").
        matches = self._matches(text)
        current = set(mentions)
        for choices in matches:
            if len(choices) == 1:
                current.update(choices)

        found = []
        for choices in matches:
            if len(choices) > 1:
                choices = (current & choices) or (previous & choices) or choices
            if len(choices) == 1:
                found.extend(choices)
            elif not historical:
                examples = " or ".join(sorted(choices)[:2])
                raise NoPlayersFoundError(
                    f"Which player did you mean? Please use a full name, such as {examples}."
                )
        return found


def resolve_chat_players(
    message: str,
    mentioned_players: list[str],
    history: list[dict[str, str]] | None = None,
    known_names: list[str] | None = None,
) -> list[str]:
    """Prefer explicit names. Only user turns establish prior lineup candidates."""
    roster = PlayerNameIndex(known_names if known_names is not None else known_player_names())
    prior: dict[str, None] = {}
    last: list[str] = []

    def resolve_turn(text: str, mentions: list[str], *, historical: bool) -> list[str]:
        players = [roster.canonical_name(name) for name in mentions]
        players.extend(roster.find(text, players, set(prior), historical=historical))
        if _references_group(text, has_names=bool(players)):
            players.extend(prior)
        elif not players and _FOLLOW_UP.search(text):
            players.extend(last)
        elif reference := _PRONOUN_FIRST.search(text) or _PRONOUN_LAST.search(text):
            # Names inside "start Evans or Moore over him" are alternatives.
            # A player introduced before that comparison can be the referent.
            before = text[:reference.start()]
            if _PRONOUN_LAST.fullmatch(reference.group()):
                starts = list(_COMPARISON_START.finditer(before))
                before = before[:starts[-1].start()] if starts else ""
            if not roster.find(before, [], set(prior), historical=True):
                players.extend(last)
        return list(dict.fromkeys(players))

    for turn in history or []:
        if turn["role"] == "user":
            names = resolve_turn(turn["content"], [], historical=True)
            if names:
                last = names
                prior.update(dict.fromkeys(names))

    resolved = resolve_turn(message, mentioned_players, historical=False)
    if not resolved:
        raise NoPlayersFoundError("Who should I look up? Type a full player name or use @ to select one.")
    if len(resolved) > MAX_CHAT_PLAYERS:
        raise NoPlayersFoundError(f"Please narrow the list to {MAX_CHAT_PLAYERS} players or fewer.")
    return resolved
