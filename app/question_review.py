"""Conservative checks for questions that look incomplete before retrieval."""

import re
from collections.abc import Iterable
from dataclasses import dataclass

from spellchecker import SpellChecker


@dataclass(frozen=True)
class QuestionReview:
    needs_confirmation: bool
    suggested_question: str | None = None
    reason: str = ""


_MISSING_INITIAL_PREFIXES = (
    (re.compile(r"^ì\s+sao\b", re.IGNORECASE), "Vì sao"),
    (re.compile(r"^ại\s+sao\b", re.IGNORECASE), "Tại sao"),
    (re.compile(r"^hư\s+thế\s+nào\b", re.IGNORECASE), "Như thế nào"),
    (re.compile(r"^ao\s+nhiêu\b", re.IGNORECASE), "Bao nhiêu"),
)
_DANGLING_ENDING = re.compile(
    r"\b(?:của|với|bằng|do|vì|là|gồm|bao gồm|dựa trên)\s*[?.!…]*$",
    re.IGNORECASE,
)
_ENGLISH_SPELLCHECKER = SpellChecker(distance=1)


def _edit_distance(left: str, right: str) -> int:
    """Damerau-Levenshtein distance for short query terms."""
    left = left.casefold()
    right = right.casefold()
    rows = len(left) + 1
    columns = len(right) + 1
    distance = [[0] * columns for _ in range(rows)]
    for row in range(rows):
        distance[row][0] = row
    for column in range(columns):
        distance[0][column] = column
    for row in range(1, rows):
        for column in range(1, columns):
            cost = 0 if left[row - 1] == right[column - 1] else 1
            distance[row][column] = min(
                distance[row - 1][column] + 1,
                distance[row][column - 1] + 1,
                distance[row - 1][column - 1] + cost,
            )
            if (
                row > 1
                and column > 1
                and left[row - 1] == right[column - 2]
                and left[row - 2] == right[column - 1]
            ):
                distance[row][column] = min(
                    distance[row][column],
                    distance[row - 2][column - 2] + 1,
                )
    return distance[-1][-1]


def _match_query_case(original: str, replacement: str) -> str:
    if original.isupper():
        return replacement.upper()
    if original.istitle():
        return replacement.capitalize()
    if original.islower():
        return replacement.lower()
    return replacement


def _document_spelling_suggestion(
    question: str,
    document_terms: Iterable[str] | None,
) -> str | None:
    if document_terms is None:
        return None
    terms_by_normalized: dict[str, set[str]] = {}
    for term in document_terms:
        if len(term) < 4 or not term.isalpha():
            continue
        terms_by_normalized.setdefault(term.casefold(), set()).add(term)

    replacements: list[tuple[int, int, str]] = []
    for match in re.finditer(r"\b\w{4,}\b", question, re.UNICODE):
        token = match.group()
        normalized = token.casefold()
        if (
            not token.isascii()
            or not token.isalpha()
            or normalized in terms_by_normalized
        ):
            continue
        # Do not "correct" a valid common word merely because a longer corpus
        # variant is present (for example Open -> Opens). Corpus matching is for
        # likely typos and domain terms, not inflection rewriting.
        if _ENGLISH_SPELLCHECKER.known([normalized]):
            continue
        closest = {
            candidate
            for candidate in terms_by_normalized
            if candidate.isascii()
            and abs(len(candidate) - len(normalized)) <= 1
            and _edit_distance(normalized, candidate) == 1
        }
        if len(normalized) >= 6:
            dictionary_candidates = _ENGLISH_SPELLCHECKER.candidates(normalized) or set()
            closest.update(
                candidate.casefold()
                for candidate in dictionary_candidates
                if candidate.isascii()
                and candidate.isalpha()
                and _edit_distance(normalized, candidate) == 1
            )
        if len(closest) != 1:
            continue
        selected = next(iter(closest))
        surface_forms = terms_by_normalized.get(selected, {selected})
        surface = min(surface_forms, key=lambda value: (value.isupper(), value))
        replacements.append(
            (match.start(), match.end(), _match_query_case(token, surface))
        )

    if not replacements:
        return None
    suggestion = question
    for start, end, replacement in reversed(replacements):
        suggestion = suggestion[:start] + replacement + suggestion[end:]
    return suggestion[:1].upper() + suggestion[1:]


def review_question(
    question: str,
    document_terms: Iterable[str] | None = None,
) -> QuestionReview:
    """Flag only high-confidence missing-text patterns; never silently rewrite."""
    cleaned = " ".join(question.strip().split())
    prefix_changed = False
    for pattern, replacement in _MISSING_INITIAL_PREFIXES:
        match = pattern.search(cleaned)
        if match:
            cleaned = replacement + cleaned[match.end() :]
            prefix_changed = True
            break

    corpus_suggestion = _document_spelling_suggestion(cleaned, document_terms)
    if corpus_suggestion or prefix_changed:
        return QuestionReview(
            needs_confirmation=True,
            suggested_question=corpus_suggestion or cleaned,
            reason="Một hoặc nhiều từ có vẻ bị gõ sai so với nội dung tài liệu.",
        )

    if _DANGLING_ENDING.search(cleaned):
        return QuestionReview(
            needs_confirmation=True,
            reason="Câu hỏi có vẻ kết thúc khi ý vẫn chưa đầy đủ.",
        )

    return QuestionReview(needs_confirmation=False)
