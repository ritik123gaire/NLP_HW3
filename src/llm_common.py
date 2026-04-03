"""Shared prompt and parsing for zero-shot hate speech classification."""

from __future__ import annotations


def build_prompt(text: str) -> str:
    return (
        "You are a hate speech classifier for English social media posts.\n"
        "Decide if the text constitutes hate speech (attacks identity groups, "
        "dehumanization, slurs in context of hate, etc.).\n"
        "Output ONLY one token: HATE or NOT_HATE. Do not add punctuation or explanation.\n\n"
        f"Text:\n{text}\n\n"
        "Label:"
    )


def parse_label(raw: str) -> tuple[int | None, str]:
    """
    Map model output to 1=hate, 0=not hate, None=unparseable.
    Prefer NOT_HATE over HATE when both appear.
    """
    if raw is None:
        return None, ""
    u = raw.strip().upper().replace("\n", " ")
    compact = "".join(u.split())
    if "NOT_HATE" in compact or "NOTHATE" in compact:
        return 0, raw
    if "NOT HATE" in u:
        return 0, raw
    if "HATE" in u:
        return 1, raw
    return None, raw
