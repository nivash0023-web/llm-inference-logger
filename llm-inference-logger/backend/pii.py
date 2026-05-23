"""
Lightweight PII redaction — regex-based, runs in-process before logging.
Not a replacement for a proper DLP system but catches common patterns.
"""

import re
from typing import Tuple

# Patterns: (label, compiled_regex)
_PATTERNS = [
    ("EMAIL",   re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", re.I)),
    ("PHONE",   re.compile(r"(\+?\d[\s\-.]?){9,13}\d")),
    ("SSN",     re.compile(r"\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b")),
    ("CC",      re.compile(r"\b(?:\d[ \-]?){13,16}\b")),
    ("AADHAAR", re.compile(r"\b\d{4}[\s\-]?\d{4}[\s\-]?\d{4}\b")),  # India
    ("PAN",     re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")),           # India PAN card
    ("IP",      re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
]


def redact(text: str) -> Tuple[str, bool]:
    """
    Returns (redacted_text, pii_detected).
    Replaces matched spans with [REDACTED_<LABEL>].
    """
    detected = False
    for label, pattern in _PATTERNS:
        new_text, n = pattern.subn(f"[REDACTED_{label}]", text)
        if n:
            detected = True
            text = new_text
    return text, detected


def preview(text: str, max_chars: int = 200) -> str:
    """Return a redacted preview for storage."""
    redacted, _ = redact(text)
    if len(redacted) > max_chars:
        return redacted[:max_chars] + "…"
    return redacted
