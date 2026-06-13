from __future__ import annotations

import re
from typing import Iterable


_STEREO_PATTERNS = [
    re.compile(r"\(?\s*(?:>|<)?\s*\d+(?:\.\d+)?\s*%\s*(?:ee|de)\s*\)?", re.IGNORECASE),
    re.compile(r"\(?\s*(?:ee|de)\s*[=:]?\s*(?:>|<)?\s*\d+(?:\.\d+)?\s*%\s*\)?", re.IGNORECASE),
    re.compile(r"\(?\s*(?:dr|er|rr)\s*[=:]?\s*(?:>|<)?\s*\d+(?:\.\d+)?\s*:\s*\d+(?:\.\d+)?\s*\)?", re.IGNORECASE),
    re.compile(r"\(?\s*(?:>|<)?\s*\d+(?:\.\d+)?\s*:\s*\d+(?:\.\d+)?\s*(?:dr|er|rr)\s*\)?", re.IGNORECASE),
    re.compile(r"\(?\s*(?:E|Z)\s*:\s*(?:E|Z)\s*[=:]?\s*\d+(?:\.\d+)?\s*:\s*\d+(?:\.\d+)?\s*\)?", re.IGNORECASE),
]


def split_yield_and_stereo(
    yield_str: str | None,
    stereo: str | None = None,
) -> tuple[str | None, str | None]:
    """Keep yield in yield_str and move ee/dr/er annotations into a dedicated stereo field."""
    stereo_parts: list[str] = []
    if stereo and stereo.strip():
        stereo_parts.append(stereo.strip())

    if not yield_str:
        return None, _join_unique(stereo_parts)

    working = yield_str.strip()
    if not working:
        return None, _join_unique(stereo_parts)

    for pattern in _STEREO_PATTERNS:
        matches = pattern.findall(working)
        if matches:
            stereo_parts.extend(_clean_token(match) for match in matches if _clean_token(match))
            working = pattern.sub(" ", working)

    working = re.sub(r"\(\s*\)", " ", working)
    working = re.sub(r"\s*[,;]+\s*", ", ", working)
    working = re.sub(r"\s{2,}", " ", working).strip(" ,;")
    return working or None, _join_unique(stereo_parts)


def collect_reaction_stereo(values: Iterable[str | None]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        token = _clean_token(value)
        if token and token not in seen:
            seen.add(token)
            result.append(token)
    return result


def _join_unique(values: Iterable[str | None]) -> str | None:
    unique = collect_reaction_stereo(values)
    if not unique:
        return None
    return "; ".join(unique)


def _clean_token(value: str | None) -> str | None:
    if not value:
        return None
    cleaned = re.sub(r"\s{2,}", " ", value.strip())
    cleaned = cleaned.strip("(),; ")
    return cleaned or None