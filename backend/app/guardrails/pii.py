"""Detect personal data in a prompt, so it is only sent to models approved for it.

Detection returns the *kinds* found, never the values, so nothing sensitive is logged or echoed.
A false alarm only narrows the choice of model, but the patterns are kept strict so
ordinary numbers do not trigger it. Cards must pass the Luhn checksum.
"""

import re

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_PHONE = re.compile(r"\+?\d(?:[\s-]?\d)+")  # a whole run of digits, never a fragment
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_AADHAAR = re.compile(r"(?<!\d)(?<!\d\s)\d{4}\s\d{4}\s\d{4}(?!\s?\d)")
_PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")


def _luhn(digits: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2 == 1:
            value = value * 2 - 9 if value > 4 else value * 2
        total += value
    return total % 10 == 0


def _card_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    for match in _CARD.finditer(text):
        digits = re.sub(r"\D", "", match.group())
        if 13 <= len(digits) <= 19 and _luhn(digits):
            spans.append(match.span())
    return spans


def _mask(text: str, spans: list[tuple[int, int]]) -> str:
    """Blank out spans already identified, so one number is not reported as two kinds."""
    for start, end in spans:
        text = text[:start] + " " * (end - start) + text[end:]
    return text


def _has_phone(text: str) -> bool:
    return any(
        10 <= len(re.sub(r"\D", "", match.group())) <= 13 for match in _PHONE.finditer(text)
    )


def detect_pii(text: str) -> list[str]:
    """The kinds of personal data found in `text`, sorted. Empty when there is none."""
    found = set()
    if _EMAIL.search(text):
        found.add("email")
    if _PAN.search(text):
        found.add("pan")
    masked = _mask(text, [m.span() for m in _EMAIL.finditer(text)])
    cards = _card_spans(masked)  # first: a card number contains Aadhaar-shaped groups
    if cards:
        found.add("credit_card")
        masked = _mask(masked, cards)
    for kind, pattern in (("ssn", _SSN), ("aadhaar", _AADHAAR)):
        spans = [m.span() for m in pattern.finditer(masked)]
        if spans:
            found.add(kind)
            masked = _mask(masked, spans)
    if _has_phone(masked):
        found.add("phone")
    return sorted(found)