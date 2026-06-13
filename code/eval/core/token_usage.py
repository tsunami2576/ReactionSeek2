from __future__ import annotations

from collections import Counter
from typing import Any


TOKEN_USAGE_KEYS: tuple[str, ...] = (
    "pages_considered",
    "pages_with_usage",
    "request_count",
    "cache_hits",
    "field_cache_hits",
    "input_tokens",
    "output_tokens",
)


def coerce_int(value: Any) -> int:
    try:
        return int(value) if value is not None else 0
    except Exception:
        return 0


def empty_token_usage(*, source: str) -> dict[str, Any]:
    return {
        "source": source,
        "available": False,
        "pages_considered": 0,
        "pages_with_usage": 0,
        "request_count": 0,
        "cache_hits": 0,
        "field_cache_hits": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
    }


def normalize_token_usage(usage: dict[str, Any] | None, *, source: str) -> dict[str, Any]:
    normalized = empty_token_usage(source=source)
    if not isinstance(usage, dict):
        return normalized
    normalized.update(
        {
            "source": usage.get("source", source),
            "available": bool(usage.get("available", False)),
            "pages_considered": coerce_int(usage.get("pages_considered")),
            "pages_with_usage": coerce_int(usage.get("pages_with_usage")),
            "request_count": coerce_int(usage.get("request_count")),
            "cache_hits": coerce_int(usage.get("cache_hits")),
            "field_cache_hits": coerce_int(usage.get("field_cache_hits")),
            "input_tokens": coerce_int(usage.get("input_tokens")),
            "output_tokens": coerce_int(usage.get("output_tokens")),
        }
    )
    normalized["total_tokens"] = normalized["input_tokens"] + normalized["output_tokens"]
    return normalized


def combine_token_usages(*usages: dict[str, Any]) -> dict[str, Any]:
    combined = empty_token_usage(source="combined")
    combined["available"] = any(bool(usage.get("available", False)) for usage in usages if isinstance(usage, dict))
    for usage in usages:
        if not isinstance(usage, dict):
            continue
        for key in TOKEN_USAGE_KEYS:
            combined[key] += coerce_int(usage.get(key))
    combined["total_tokens"] = combined["input_tokens"] + combined["output_tokens"]
    return combined


def accumulate_token_usage(target: Counter, usage: dict[str, Any]) -> None:
    for key in TOKEN_USAGE_KEYS:
        target[key] += coerce_int(usage.get(key))
    target["total_tokens"] = target["input_tokens"] + target["output_tokens"]
    if usage.get("available"):
        target["available_items"] += 1


def finalize_token_usage(counter: Counter, *, source: str) -> dict[str, Any]:
    finalized = empty_token_usage(source=source)
    finalized.update(
        {
            "available": int(counter.get("available_items", 0)) > 0,
            "pages_considered": int(counter.get("pages_considered", 0)),
            "pages_with_usage": int(counter.get("pages_with_usage", 0)),
            "request_count": int(counter.get("request_count", 0)),
            "cache_hits": int(counter.get("cache_hits", 0)),
            "field_cache_hits": int(counter.get("field_cache_hits", 0)),
            "input_tokens": int(counter.get("input_tokens", 0)),
            "output_tokens": int(counter.get("output_tokens", 0)),
        }
    )
    finalized["total_tokens"] = finalized["input_tokens"] + finalized["output_tokens"]
    return finalized