"""Correct the spelling of names using the video's own description.

Speech recognisers spell names and product terms by ear ("Open BMB" for
OpenBMB, "Mini CPM" for MiniCPM). A video's description usually spells them
correctly. This module takes name-like terms from the description and
corrects transcript words that are the same term written differently.

It is deliberately conservative, and only three kinds of correction are made:

1. Same letters and digits, different form: "openbmb" -> "OpenBMB". Only for
   terms with an inner capital or a digit, so a capitalised ordinary word in
   the description ("Apple") never recapitalises one in the transcript. An
   all-capitals term (NVIDIA, or a shouted heading's "IN") corrects only a
   transcript word that is itself oddly mixed-case ("JEpA").
2. Two transcript words that join to an inner-capital term: "Open BMB" ->
   "OpenBMB".
3. A capitalised transcript word that is a close misspelling of a term
   (similarity >= 0.8, same first letter, five or more letters), when the
   word does not start a sentence, does not itself occur in the description,
   and is not the term with an ending added or removed ("Stack", "Stacks").

Terms come from the description's running text. Title Case lines (headings
and titles) contribute only their inner-capital and digit tokens.

Nothing else is touched. Every correction is reported with its time.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import Sequence

from kilix_transcribe_youtube.captions import TimedWord

MIN_FUZZY_LENGTH = 5
FUZZY_RATIO = 0.8
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[-.'][A-Za-z0-9]+)*")
# Links, handles and hashtags (#WorldModels is not how anyone says it).
_URLISH = re.compile(r"\S*(?:https?://|www\.|\.com\b|\.ai\b|\.io\b|@|#)\S*")
# Words a description capitalises without naming anything.
_COMMON = {
    "about", "access", "and", "are", "chapters", "check", "comment", "comments", "connect",
    "discord", "episode", "follow", "for", "from", "join", "learn", "like", "links", "listen",
    "more", "newsletter", "our", "out", "podcast", "read", "share", "sign", "subscribe",
    "the", "this", "timestamps", "video", "watch", "website", "what", "who", "why", "with",
    "you", "your", "how", "when", "where", "here", "there", "today", "also", "all", "free",
    "new", "get", "see", "find", "full", "part", "also", "thanks", "thank", "support",
}


@dataclass(frozen=True, slots=True)
class Correction:
    start_ms: int
    before: str
    after: str


def _key(word: str) -> str:
    return re.sub(r"[^a-z0-9]", "", word.lower())


def _special(term: str) -> bool:
    """A capital after the first letter of a part, or a digit: OpenBMB,
    MiniCPM5, LeCun, NVIDIA. Not Super-Agent."""
    return (any(ch.isdigit() for ch in term)
            or any(any(ch.isupper() for ch in part[1:]) for part in re.split(r"[-.']", term)))


def _all_capitals(term: str) -> bool:
    letters = [ch for ch in term if ch.isalpha()]
    return bool(letters) and all(ch.isupper() for ch in letters)


def _ordinary_case(word: str) -> bool:
    """lowercase or Titlecase, the way any word can be written."""
    letters = [ch for ch in word if ch.isalpha()]
    return bool(letters) and all(ch.islower() for ch in letters[1:])


def _title_case(tokens: list[str]) -> bool:
    words = [t for t in tokens if len(t) > 3]
    return len(words) >= 3 and sum(t[0].isupper() for t in words) >= 0.6 * len(words)


def terms(description: str) -> list[str]:
    """Name-like terms in *description*, in first-seen order.

    A term is a token with a capital or digit inside it, or a capitalised token
    that does not start a line or a sentence, minus common description words."""
    found: dict[str, str] = {}
    for line in description.splitlines():
        line = _URLISH.sub(" ", line)
        sentence_start = True
        heading = _title_case(_TOKEN.findall(line))
        for match in _TOKEN.finditer(line):
            token = match.group().strip(".'")
            before = line[:match.start()].rstrip()
            if before.endswith((".", "!", "?", ":", "|", "-", "–", "—", "•")) or not before:
                sentence_start = True
            starts = sentence_start
            sentence_start = False
            if len(token) < 2 or _key(token) in _COMMON:
                continue
            if _special(token) or (token[0].isupper() and not starts and not heading
                                   and len(token) >= 3):
                found.setdefault(_key(token), token)
    return list(found.values())


def _split(word: str) -> tuple[str, str, str]:
    """Leading punctuation, core, trailing punctuation."""
    match = re.fullmatch(r"([^A-Za-z0-9]*)(.*?)([^A-Za-z0-9]*)", word)
    assert match is not None
    return match.group(1), match.group(2), match.group(3)


def _possessive(core: str) -> tuple[str, str]:
    for suffix in ("'s", "’s"):
        if core.endswith(suffix):
            return core[:-len(suffix)], suffix
    return core, ""


def correct(words: Sequence[TimedWord], glossary: Sequence[str],
            description: str = "") -> tuple[list[TimedWord], list[Correction]]:
    by_key = {_key(term): term for term in glossary if _key(term)}
    special = {k: t for k, t in by_key.items() if _special(t)}
    fuzzy = {k: t for k, t in by_key.items()
             if len(k) >= MIN_FUZZY_LENGTH or (len(k) >= 4 and k in special)}
    described = {_key(token) for token in _TOKEN.findall(description)}
    out: list[TimedWord] = []
    fixes: list[Correction] = []
    i = 0
    while i < len(words):
        word = words[i]
        starts_sentence = i == 0 or words[i - 1].text.rstrip("\"')”’").endswith((".", "?", "!"))
        lead, core, trail = _split(word.text)
        stem, owner = _possessive(core)
        key = _key(stem)
        # 2. Two words that join to a term.
        if i + 1 < len(words):
            lead2, core2, trail2 = _split(words[i + 1].text)
            stem2, owner2 = _possessive(core2)
            joined = key + _key(stem2)
            if not trail and _key(stem2) and joined in special and len(joined) >= 4 \
                    and key not in by_key and _key(stem2) not in by_key:
                after = f"{lead}{by_key[joined]}{owner2}{trail2}"
                fixes.append(Correction(word.start_ms, f"{word.text} {words[i + 1].text}", after))
                out.append(TimedWord(word.start_ms, words[i + 1].end_ms, after))
                i += 2
                continue
        replacement = None
        # 1. Same letters, different form.
        if key in special and stem != special[key] and not (
                _all_capitals(special[key]) and _ordinary_case(stem)):
            replacement = special[key]
        # 3. A close misspelling of a term.
        elif (key and key not in by_key and key not in described and stem[:1].isupper()
              and len(key) >= MIN_FUZZY_LENGTH and not starts_sentence):
            best, best_ratio = None, 0.0
            for term_key, term in fuzzy.items():
                if term_key[0] != key[0] or term_key.startswith(key) or key.startswith(term_key):
                    continue
                ratio = difflib.SequenceMatcher(None, key, term_key).ratio()
                if ratio > best_ratio:
                    best, best_ratio = term, ratio
            if best is not None and best_ratio >= FUZZY_RATIO:
                replacement = best
        if replacement is not None:
            after = f"{lead}{replacement}{owner}{trail}"
            fixes.append(Correction(word.start_ms, word.text, after))
            out.append(TimedWord(word.start_ms, word.end_ms, after))
        else:
            out.append(word)
        i += 1
    return out, fixes
