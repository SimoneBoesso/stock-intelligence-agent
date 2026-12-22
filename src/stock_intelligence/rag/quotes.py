"""Checks that code can do on a claim drawn from a passage: is the quote there, are its numbers sourced?

This proves where a claim comes from, not that it reads the passage correctly.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

MIN_QUOTE_WORDS = 5
MAX_SENTENCE_WORDS = 90  # longer "sentences" are tables
MIN_QUOTE_MATCH = 0.75  # share of the words of an inexact quote that its sentence must contain, in order
_SENTENCE_END = re.compile(r"(?:[.;•▪◦]|(?<=[A-Za-z])\])\s+(?=[A-Z•▪◦–(\[])")


def sentences(text: str) -> list[tuple[int, int]]:
    """(start, end) of each sentence; the "[Under: ...]" headings are one of their own."""
    cuts = [0, *(m.end() for m in _SENTENCE_END.finditer(text)), len(text)]
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if a < b]


def plain(text: str) -> str:
    """Lower case, straight quotes and hyphens, single spaces: differences that are not a misquote."""
    for old, new in (("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"'), ("‑", "-"), ("–", "-"), ("—", "-")):
        text = text.replace(old, new)
    return re.sub(r"\s+", " ", text).strip().lower()


def numbers(text: str) -> set[str]:
    found = re.findall(r"\d[\d,]*(?:\.\d+)?", text)
    return {n.replace(",", "").rstrip(".") for n in found}


def differences(values: set[str]) -> set[str]:
    """Differences between the numbers of a quote ("$4.9 billion compared with $1.1 billion": 3.8)."""
    floats = [float(n) for n in values]
    return {f"{abs(a - b):.{d}f}" for a in floats for b in floats if a != b for d in (0, 1, 2)}


def known(number: str, sources: set[str]) -> bool:
    """Is ``number`` in the source, also written in another unit ($7.66 billion for 7,660 million)?"""
    if number in sources:
        return True
    decimals = len(number.partition(".")[2])
    return decimals > 0 and any(f"{float(s) / 1000:.{decimals}f}" == number for s in sources)


ELLIPSIS = re.compile(r"\.\.\.|…|\[\.\.\.\]")
MIN_FRAGMENT_WORDS = 3


def quoted(quote: str, passage: str) -> bool:
    """The quote is in the passage, word for word.

    An ellipsis marks words left out: then every fragment must be there, in order, and have at least
    ``MIN_FRAGMENT_WORDS`` words (no sentence made of loose words picked across the passage).
    """
    text = plain(passage)
    fragments = [plain(f).strip(" .;,\"'") for f in ELLIPSIS.split(quote)]
    fragments = [f for f in fragments if f]
    if len(fragments) == 1:
        return fragments[0] in text
    if not fragments or any(len(f.split()) < MIN_FRAGMENT_WORDS for f in fragments):
        return False
    position = 0
    for fragment in fragments:
        position = text.find(fragment, position)
        if position < 0:
            return False
        position += len(fragment)
    return True


def closest_sentence(quote: str, passage: str) -> str | None:
    """The sentence an inexact quote was taken from: the LLM sometimes skips a few words of it."""
    words = plain(quote).split()
    best, best_match = None, MIN_QUOTE_MATCH
    for start, end in sentences(passage):
        sentence = passage[start:end].strip()
        if len(sentence.split()) > MAX_SENTENCE_WORDS:
            continue
        blocks = SequenceMatcher(None, words, plain(sentence).split(), autojunk=False).get_matching_blocks()
        match = sum(b.size for b in blocks) / max(len(words), 1)
        if match >= best_match and numbers(quote) <= numbers(sentence):
            best, best_match = sentence, match
    return best


def find_quote(quote: str, passages: list[str], hint: int | None = None) -> tuple[int | None, str]:
    """Index of the passage holding ``quote`` and the quote to keep.

    The LLM sometimes cites the wrong passage, or skips words of the sentence: the passage is then
    looked up, and an inexact quote in the cited passage (``hint``) becomes the real sentence.
    """
    found = [i for i, text in enumerate(passages) if quoted(quote, text)]
    if found:
        return (hint if hint in found else found[0]), quote
    if hint is not None and 0 <= hint < len(passages):
        sentence = closest_sentence(quote, passages[hint])
        if sentence:
            return hint, sentence
    return None, quote


def check_claim(claim: str, quote: str, passage: str, extra_sources: str = "") -> str | None:
    """None if the claim can be traced to its passage, otherwise what is wrong.

    Numbers of the claim must come from the quote (not the whole passage: an amount elsewhere in
    it is usually about something else), from ``extra_sources``, or be a difference of two amounts
    of the quote.
    """
    if len(quote.split()) < MIN_QUOTE_WORDS:
        return "the quote is too short"
    if not quoted(quote, passage):
        return "the quote is not in the passage"
    in_quote = numbers(quote)
    sources = in_quote | numbers(extra_sources) | differences(in_quote)
    unknown = {n for n in numbers(claim) if not known(n, sources)}
    if unknown:
        return f"numbers not in the source: {', '.join(sorted(unknown))}"
    return None
