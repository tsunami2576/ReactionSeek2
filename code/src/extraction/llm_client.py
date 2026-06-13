"""统一 LLM 客户端抽象层

支持 OpenAI 兼容接口和 ZhipuAI (智谱) SDK，自动根据 base_url 选择后端。
当 base_url 包含 "bigmodel.cn" 时使用 ZhipuAI SDK，否则使用 OpenAI SDK。
"""
from __future__ import annotations

import json
import logging
import os
import random
import re
import socket
import time
from datetime import datetime, timezone
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Type

from pydantic import BaseModel

logger = logging.getLogger(__name__)

_ZHIPU_MARKER = "bigmodel.cn"


def _build_socket_keepalive_options() -> list[tuple[int, int, int]]:
    """Build cross-platform TCP keepalive options.

    This sends transport-level keepalive probes during long-idle requests
    to reduce chances of intermediary idle timeout drops.
    """
    opts: list[tuple[int, int, int]] = [
        (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),
    ]

    # Linux
    if hasattr(socket, "TCP_KEEPIDLE"):
        opts.append((socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 60))
    if hasattr(socket, "TCP_KEEPINTVL"):
        opts.append((socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 60))
    if hasattr(socket, "TCP_KEEPCNT"):
        opts.append((socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3))

    # macOS/BSD
    if hasattr(socket, "TCP_KEEPALIVE"):
        opts.append((socket.IPPROTO_TCP, socket.TCP_KEEPALIVE, 60))

    return opts


def _get_llm_audit_logger() -> logging.Logger:
    audit_logger = logging.getLogger("llm_call_audit")
    if audit_logger.handlers:
        return audit_logger

    log_dir = Path(__file__).resolve().parents[2] / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    handler = logging.FileHandler(log_dir / "llm_call_audit.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    audit_logger.addHandler(handler)
    audit_logger.setLevel(logging.INFO)
    audit_logger.propagate = False
    return audit_logger


def _emit_llm_audit(*, status: str, audit_context: Optional[Dict[str, Any]] = None, **fields: Any) -> None:
    payload: Dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "status": status,
    }
    if audit_context:
        payload.update(audit_context)
    payload.update(fields)
    try:
        _get_llm_audit_logger().info(json.dumps(payload, ensure_ascii=False, default=str))
    except Exception:
        logger.exception("Failed to emit llm audit log")


def _preview_text(value: Any, *, limit: int = 200) -> Optional[str]:
    if not isinstance(value, str):
        return None
    if len(value) <= limit:
        return value
    return value[:limit] + "..."


def _get_retry_settings() -> tuple[int, float, float, float]:
    try:
        from src.backend.config import settings

        return (
            max(0, int(settings.VLM_REQUEST_MAX_RETRIES)),
            max(0.0, float(settings.VLM_REQUEST_RETRY_BACKOFF_SECONDS)),
            max(0.0, float(settings.VLM_REQUEST_MAX_BACKOFF_SECONDS)),
            max(0.0, float(settings.VLM_REQUEST_RETRY_JITTER_SECONDS)),
        )
    except Exception:
        return (
            max(0, int(os.getenv("VLM_REQUEST_MAX_RETRIES", "5"))),
            max(0.0, float(os.getenv("VLM_REQUEST_RETRY_BACKOFF_SECONDS", "2.0"))),
            max(0.0, float(os.getenv("VLM_REQUEST_MAX_BACKOFF_SECONDS", "20.0"))),
            max(0.0, float(os.getenv("VLM_REQUEST_RETRY_JITTER_SECONDS", "0.5"))),
        )


def _compute_retry_delay(attempt: int, *, backoff_base: float, max_backoff: float, jitter: float) -> float:
    delay = backoff_base * (2**attempt)
    if max_backoff > 0:
        delay = min(delay, max_backoff)
    if jitter > 0:
        delay += random.uniform(0.0, jitter)
    return max(0.0, delay)


def _extract_text_from_delta_content(delta_content: Any) -> str:
    """Extract text from OpenAI streaming delta content.

    The SDK may expose delta content either as a string or as a list of
    content parts with a `text` field/attribute.
    """
    if isinstance(delta_content, str):
        return delta_content

    if isinstance(delta_content, list):
        chunks: list[str] = []
        for item in delta_content:
            if isinstance(item, str):
                chunks.append(item)
                continue
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    chunks.append(text)
                continue
            text = getattr(item, "text", None)
            if isinstance(text, str):
                chunks.append(text)
        return "".join(chunks)

    return ""


def _extract_structured_content(message_content: Any) -> str:
    """Extract the JSON-like fragment from structured message content."""
    stripped = _extract_text_from_delta_content(message_content).strip()
    if not stripped:
        return ""

    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.IGNORECASE | re.DOTALL)
    if fence_match:
        stripped = fence_match.group(1).strip()

    if stripped.startswith(("{", "[")):
        return stripped

    for opener, closer in (("{", "}"), ("[", "]")):
        start = stripped.find(opener)
        if start < 0:
            continue

        depth = 0
        in_string = False
        escaped = False
        for idx in range(start, len(stripped)):
            ch = stripped[idx]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue

            if ch == '"':
                in_string = True
                continue
            if ch == opener:
                depth += 1
                continue
            if ch == closer:
                depth -= 1
                if depth == 0:
                    return stripped[start : idx + 1]

    return stripped


def _load_repeated_root_bool_payload(text: str, schema_cls: Type[BaseModel]) -> bool:
    model_fields = getattr(schema_cls, "model_fields", {})
    root_field = model_fields.get("root") if isinstance(model_fields, dict) else None
    if root_field is None or getattr(root_field, "annotation", None) is not bool:
        raise ValueError("schema does not define a root bool field")

    values: list[bool] = []
    idx = 0
    text_len = len(text)
    while idx < text_len:
        while idx < text_len and (text[idx].isspace() or text[idx] == ','):
            idx += 1
        if idx >= text_len:
            break

        if text.startswith("true", idx):
            values.append(True)
            idx += 4
            continue

        if text.startswith("false", idx):
            values.append(False)
            idx += 5
            continue

        raise ValueError("encountered non-bool token in repeated root payload")

    if not values:
        raise ValueError("no bool values found in repeated root payload")

    first_value = values[0]
    if any(value != first_value for value in values[1:]):
        raise ValueError("conflicting bool values in repeated root payload")

    return first_value


def _coerce_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _stringify_kv_items(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, dict):
        return [f"{key}={val}" for key, val in value.items()]
    if isinstance(value, list):
        result = []
        for item in value:
            if isinstance(item, dict):
                result.extend(f"{key}={val}" for key, val in item.items())
            elif item is not None:
                result.append(str(item))
        return result
    return [str(value)]


def _normalize_reaction_conditions_payload(payload: Any) -> dict[str, Any]:
    if isinstance(payload, dict):
        normalized = dict(payload)
        solvents = normalized.get("solvents")
        other = normalized.get("other")
        if isinstance(solvents, str):
            normalized["solvents"] = [solvents]
        elif solvents is None:
            normalized["solvents"] = []
        if isinstance(other, str):
            normalized["other"] = [other]
        elif isinstance(other, dict):
            normalized["other"] = _stringify_kv_items(other)
        elif other is None:
            normalized["other"] = []
        return normalized

    if payload in (None, ""):
        return {"solvents": [], "other": []}
    return {"solvents": [], "other": [str(payload)]}


def _normalize_named_items(items: Any, *, label_key: str) -> list[dict[str, Any]]:
    normalized_items = []
    for item in _coerce_list(items):
        if item is None:
            continue
        if isinstance(item, dict):
            normalized_item = dict(item)
            if label_key not in normalized_item and "label" in normalized_item:
                normalized_item[label_key] = normalized_item.get("label")
            normalized_items.append(normalized_item)
            continue
        normalized_items.append({label_key: str(item)})
    return normalized_items


def _normalize_reaction_payload(payload: Any) -> Any:
    if not isinstance(payload, dict):
        return payload

    normalized = dict(payload)
    normalized["reactants"] = _normalize_named_items(normalized.get("reactants"), label_key="label")
    normalized["products"] = _normalize_named_items(normalized.get("products"), label_key="label")
    normalized["reagents"] = _normalize_named_items(normalized.get("reagents"), label_key="name")
    normalized["catalysts"] = _normalize_named_items(normalized.get("catalysts"), label_key="name")
    normalized["conditions"] = _normalize_reaction_conditions_payload(normalized.get("conditions"))
    return normalized


def _normalize_optimization_conditions_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {
            "reagents": [],
            "catalysts": [],
            "conditions": _normalize_reaction_conditions_payload(payload),
        }

    normalized = dict(payload)
    normalized["reagents"] = _normalize_named_items(normalized.get("reagents"), label_key="name")
    normalized["catalysts"] = _normalize_named_items(normalized.get("catalysts"), label_key="name")
    normalized["conditions"] = _normalize_reaction_conditions_payload(normalized.get("conditions"))
    return normalized


def _normalize_figure_reaction_payload(payload: Any, audit_context: Optional[Dict[str, Any]]) -> Any:
    if not isinstance(payload, dict):
        return payload

    normalized = dict(payload)
    figure_ref = (audit_context or {}).get("figure_ref")
    figure_category = (audit_context or {}).get("figure_category")
    if not figure_category:
        figure_categories = (audit_context or {}).get("figure_categories")
        if isinstance(figure_categories, list) and figure_categories:
            figure_category = figure_categories[0]
    if figure_ref and not normalized.get("figure_ref"):
        normalized["figure_ref"] = figure_ref
    if figure_category and not normalized.get("category"):
        normalized["category"] = figure_category

    if isinstance(normalized.get("optimization"), dict):
        optimization = dict(normalized["optimization"])
        optimization["template"] = _normalize_reaction_payload(optimization.get("template"))
        rows = []
        for row in _coerce_list(optimization.get("results")):
            if not isinstance(row, dict):
                continue
            normalized_row = dict(row)
            normalized_row["conditions"] = _normalize_optimization_conditions_payload(normalized_row.get("conditions"))
            normalized_row["other_results"] = _stringify_kv_items(normalized_row.get("other_results"))
            rows.append(normalized_row)
        optimization["results"] = rows
        normalized["optimization"] = optimization

    if isinstance(normalized.get("substrate_scope"), dict):
        substrate_scope = dict(normalized["substrate_scope"])
        substrate_scope["template"] = _normalize_reaction_payload(substrate_scope.get("template"))
        entries = []
        for entry in _coerce_list(substrate_scope.get("entries")):
            if not isinstance(entry, dict):
                continue
            normalized_entry = dict(entry)
            if normalized_entry.get("conditions_override") is not None:
                normalized_entry["conditions_override"] = _normalize_reaction_conditions_payload(
                    normalized_entry.get("conditions_override")
                )
            entries.append(normalized_entry)
        substrate_scope["entries"] = entries
        normalized["substrate_scope"] = substrate_scope

    isolated_reactions_payload = normalized.get("isolated_reactions")
    if isinstance(isolated_reactions_payload, list):
        isolated_reactions_payload = {"reactions": isolated_reactions_payload}

    if isinstance(isolated_reactions_payload, dict):
        isolated_reactions = dict(isolated_reactions_payload)
        isolated_reactions["reactions"] = [
            _normalize_reaction_payload(item)
            for item in _coerce_list(isolated_reactions.get("reactions"))
            if isinstance(item, dict)
        ]
        normalized["isolated_reactions"] = isolated_reactions

    if isinstance(normalized.get("total_synthesis"), dict):
        total_synthesis = dict(normalized["total_synthesis"])
        total_synthesis["steps"] = [
            _normalize_reaction_payload(item)
            for item in _coerce_list(total_synthesis.get("steps"))
            if isinstance(item, dict)
        ]
        normalized["total_synthesis"] = total_synthesis

    return normalized


def _normalize_structured_payload(
    payload: Any,
    schema_cls: Type[BaseModel],
    audit_context: Optional[Dict[str, Any]],
) -> Any:
    def _flatten_bbox_value(value: Any) -> Any:
        if (
            isinstance(value, list)
            and len(value) == 1
            and isinstance(value[0], list)
            and len(value[0]) >= 4
        ):
            return value[0]
        if (
            isinstance(value, list)
            and len(value) == 2
            and all(isinstance(item, list) and len(item) >= 2 for item in value)
        ):
            return [value[0][0], value[0][1], value[1][0], value[1][1]]
        return value

    def _normalize_bbox_fields(item: Any) -> Any:
        if not isinstance(item, dict):
            return item
        normalized_item = dict(item)
        for key in ("bbox", "caption_bbox", "figure_label_bbox"):
            if key in normalized_item:
                normalized_item[key] = _flatten_bbox_value(normalized_item.get(key))
        return normalized_item

    page_idx = (audit_context or {}).get("page_idx")
    phase = (audit_context or {}).get("phase")

    if isinstance(payload, list) and schema_cls.__name__ == "PageExtractionResult":
        # Some VLM gateways return the crop-step detection list directly instead of
        # the full PageExtractionResult object. In that step we only need the
        # detected labeled molecules, so wrap the list into the expected shape.
        if phase == "crop_phase":
            wrapped_items = []
            for item in payload:
                if not isinstance(item, dict):
                    continue
                wrapped_item = _normalize_bbox_fields(item)
                if isinstance(page_idx, int) and wrapped_item.get("page_idx") is None:
                    wrapped_item["page_idx"] = page_idx
                wrapped_items.append(wrapped_item)
            return {
                "page_idx": page_idx if isinstance(page_idx, int) else 0,
                "molecules": wrapped_items,
            }

        # Some providers also return the full-page figure detections as a raw list
        # instead of the PageExtractionResult wrapper during page phase 1.
        if phase == "phase1_images":
            wrapped_items = []
            for item in payload:
                if not isinstance(item, dict):
                    continue
                wrapped_item = _normalize_bbox_fields(item)
                if isinstance(page_idx, int) and wrapped_item.get("page_idx") is None:
                    wrapped_item["page_idx"] = page_idx
                wrapped_items.append(wrapped_item)
            return {
                "page_idx": page_idx if isinstance(page_idx, int) else 0,
                "figures": wrapped_items,
            }

    if not isinstance(payload, dict):
        return payload

    if schema_cls.__name__ != "PageExtractionResult" or not isinstance(page_idx, int):
        return payload

    normalized = dict(payload)
    normalized.setdefault("page_idx", page_idx)

    if (
        phase == "reaction_synthesis_phase"
        and not normalized.get("reactions")
        and any(
            normalized.get(key) is not None
            for key in ("substrate_scope", "optimization", "total_synthesis", "isolated_reactions")
        )
    ):
        return {
            "page_idx": page_idx,
            "reactions": [_normalize_figure_reaction_payload(normalized, audit_context)],
        }

    chemical_objects = normalized.pop("chemical_objects", None)
    if not normalized.get("molecules") and isinstance(chemical_objects, list):
        normalized["molecules"] = [
            _normalize_bbox_fields(item) for item in chemical_objects if isinstance(item, dict)
        ]

    chemical_elements = normalized.get("chemical_elements")
    if isinstance(chemical_elements, list):
        valid_elements = []
        fallback_molecules = []
        for item in chemical_elements:
            if not isinstance(item, dict):
                continue
            item = _normalize_bbox_fields(item)
            if item.get("element_id") and item.get("element_type"):
                valid_elements.append(item)
                continue
            if item.get("label") and item.get("bbox"):
                fallback_molecules.append(item)
        normalized["chemical_elements"] = valid_elements
        if fallback_molecules:
            molecules = normalized.get("molecules")
            if not isinstance(molecules, list):
                molecules = []
                normalized["molecules"] = molecules
            molecules.extend(fallback_molecules)

    figures = normalized.get("figures")
    if isinstance(figures, list):
        normalized["figures"] = [
            _normalize_bbox_fields(item) for item in figures
            if isinstance(item, dict) and item.get("bbox") and item.get("category")
        ]

    molecules = normalized.get("molecules")
    if isinstance(molecules, list):
        normalized["molecules"] = [
            _normalize_bbox_fields(item) for item in molecules if isinstance(item, dict)
        ]

    if isinstance(chemical_elements, list):
        normalized["chemical_elements"] = [
            _normalize_bbox_fields(item) for item in normalized.get("chemical_elements", []) if isinstance(item, dict)
        ]

    reactions = normalized.get("reactions")
    if isinstance(reactions, list):
        normalized["reactions"] = [
            _normalize_figure_reaction_payload(item, audit_context)
            for item in reactions
            if isinstance(item, dict)
        ]

    for key in ("figures", "molecules", "chemical_elements", "element_text_links", "extracted_texts"):
        items = normalized.get(key)
        if not isinstance(items, list):
            continue
        patched_items = []
        for item in items:
            if isinstance(item, dict) and item.get("page_idx") is None:
                patched_item = dict(item)
                patched_item["page_idx"] = page_idx
                patched_items.append(patched_item)
            else:
                patched_items.append(item)
        normalized[key] = patched_items

    return normalized


def _model_uses_max_completion_tokens(model: Optional[str]) -> bool:
    name = (model or "").strip().lower()
    return name.startswith(("gpt-5", "o1", "o3", "o4"))


def _model_prefers_nonstream_structured(model: Optional[str]) -> bool:
    # Debug/ops override: force structured streaming even for models we normally
    # pin to non-stream mode, controlled at runtime only.
    if os.getenv("LLM_FORCE_STREAM_STRUCTURED", "false").strip().lower() == "true":
        return False
    name = (model or "").strip().lower()
    return "claude" in name or "gemini-3.5-flash" in name


def _apply_token_limit(kwargs: Dict[str, Any], model: Optional[str], max_tokens: int) -> None:
    normalized_max_tokens = min(max_tokens, 65536)
    model_name = (model or "").strip().lower()
    if "claude" in model_name:
        # Keep Claude structured generations within a safer budget to avoid
        # runaway cost and long outputs that frequently destabilize parsing.
        claude_cap = max(1024, int(os.getenv("LLM_CLAUDE_MAX_TOKENS", "24000")))
        normalized_max_tokens = min(normalized_max_tokens, claude_cap)
    if _model_uses_max_completion_tokens(model):
        kwargs["max_completion_tokens"] = normalized_max_tokens
    else:
        kwargs["max_tokens"] = normalized_max_tokens


def _is_retryable_structured_error(exc: Exception) -> bool:
    s = str(exc).lower()
    non_retryable_markers = (
        "unsupported_parameter",
        "unsupported parameter",
        "invalid_parameter_error",
        "range of max_tokens should be",
        "invalid_request_error",
        "invalid request error",
        "max_completion_tokens",
        "response_format",
        "json_schema",
        "not supported with this model",
    )
    if any(m in s for m in non_retryable_markers):
        return False

    markers = (
        "empty content",
        "timed out",
        "timeout",
        "readtimeout",
        "connecttimeout",
        "request timeout",
        "connection error",
        "connection reset",
        "connection aborted",
        "server disconnected",
        "remoteprotocolerror",
        "bad gateway",
        "gateway timeout",
        "internal server error",
        "service unavailable",
        "temporarily unavailable",
        "overloaded",
        "cpu overloaded",
        "rate limit",
        "too many requests",
        "429",
        "500",
        "502",
        "503",
        "504",
        "524",
        "529",
        "expecting property name enclosed in double quotes",
        "unterminated string",
        "jsondecodeerror",
        "expecting value",
        "extra data",
        "invalid json",
        # NOTE: truncated/length errors are NOT retried - the model ran out of
        # output tokens and retrying with the same max_tokens will just truncate
        # again, burning tokens pointlessly. Caller should increase max_tokens.
    )
    return any(m in s for m in markers)


def _is_zhipu(base_url: Optional[str]) -> bool:
    return bool(base_url and _ZHIPU_MARKER in base_url)


def _normalize_openai_base_url(base_url: Optional[str]) -> Optional[str]:
    """归一化 OpenAI 兼容 base_url。

    兼容用户误填完整路径（.../chat/completions）或缺失协议头。
    """
    if not base_url:
        return base_url

    url = base_url.strip()
    if not url:
        return None

    if not url.startswith("http://") and not url.startswith("https://"):
        url = f"https://{url}"

    suffix = "/chat/completions"
    if url.rstrip("/").endswith(suffix):
        url = url.rstrip("/")[: -len(suffix)]

    return url


def _clean_schema_node(node: Any) -> Any:
    """Recursively remove schema fields that commonly break strict gateway adapters."""
    if isinstance(node, dict):
        cleaned: dict[str, Any] = {}
        for k, v in node.items():
            if k in {"title", "default", "examples", "$schema", "$id", "additionalProperties"}:
                continue
            cleaned[k] = _clean_schema_node(v)
        return cleaned

    if isinstance(node, list):
        return [_clean_schema_node(v) for v in node]

    return node


def _inline_schema_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Inline local #/$defs refs to avoid $ref/$defs incompatibility on some gateways."""
    defs = schema.get("$defs", {}) if isinstance(schema.get("$defs"), dict) else {}

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                key = ref.split("/")[-1]
                target = defs.get(key)
                if isinstance(target, dict):
                    merged = dict(target)
                    for k, v in node.items():
                        if k != "$ref":
                            merged[k] = v
                    return resolve(merged)
            return {k: resolve(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [resolve(v) for v in node]
        return node

    inlined = resolve(schema)
    if isinstance(inlined, dict):
        inlined.pop("$defs", None)
    return inlined


def _ensure_all_required(node: Any) -> Any:
    """Recursively ensure every object node lists ALL its properties in 'required'.

    Pydantic fields with default values are excluded from 'required', but for
    structured-output LLM calls every field must be required so the model never
    silently omits them (e.g. products, reactants).
    """
    if isinstance(node, dict):
        node = {k: _ensure_all_required(v) for k, v in node.items()}
        if node.get("type") == "object" and "properties" in node:
            node["required"] = list(node["properties"].keys())
        return node
    if isinstance(node, list):
        return [_ensure_all_required(v) for v in node]
    return node


def _build_strict_json_schema(schema_cls: Type[BaseModel]) -> dict[str, Any]:
    """Build gateway-friendly strict schema from a Pydantic model class."""
    raw_schema = schema_cls.model_json_schema()
    inlined = _inline_schema_refs(raw_schema)
    cleaned = _clean_schema_node(inlined)
    return _ensure_all_required(cleaned)


@dataclass
class LLMResponse:
    """统一的 LLM 响应"""
    content: Optional[str] = None
    parsed: Optional[Any] = None   # Pydantic model instance (structured output)
    refusal: Optional[str] = None
    # --- 可观测性元数据 ---
    wall_time_ms: Optional[int] = None          # 端到端调用耗时 (毫秒)
    input_tokens: Optional[int] = None          # 输入 token 数
    output_tokens: Optional[int] = None         # 输出 token 数
    thinking_content: Optional[str] = None      # 思考模型的推理过程
    error_message: Optional[str] = None         # provider 异常原文（用于故障排查）


class LLMClient:
    """统一 LLM 客户端

    用法::

        client = LLMClient(base_url="...", api_key="...", model="glm-4-plus")
        # 普通对话
        resp = client.chat(messages, temperature=0.2)
        # 结构化输出 (Pydantic)
        resp = client.chat_structured(messages, schema_cls=MyModel)
    """

    def __init__(self, base_url: Optional[str], api_key: Optional[str], model: Optional[str] = None):
        self.base_url = _normalize_openai_base_url(base_url)
        self.api_key = api_key
        self.model = model
        self.request_timeout = 600
        self._is_zhipu = _is_zhipu(self.base_url)
        self._client = self._create_client()

    def _create_client(self):
        if self._is_zhipu:
            from zhipuai import ZhipuAI
            import httpx
            timeout = httpx.Timeout(self.request_timeout, connect=30.0)
            transport = httpx.HTTPTransport(socket_options=_build_socket_keepalive_options())
            http_client = httpx.Client(timeout=timeout, transport=transport)
            return ZhipuAI(api_key=self.api_key, timeout=timeout, http_client=http_client)
        else:
            from openai import OpenAI
            import httpx
            transport = httpx.HTTPTransport(socket_options=_build_socket_keepalive_options())
            http_client = httpx.Client(timeout=httpx.Timeout(self.request_timeout, connect=30.0), transport=transport)
            try:
                return (
                    OpenAI(base_url=self.base_url, api_key=self.api_key, max_retries=0, http_client=http_client)
                    if self.base_url
                    else OpenAI(api_key=self.api_key, max_retries=0, http_client=http_client)
                )
            except ImportError as e:
                if "socksio" not in str(e).lower():
                    raise
                logger.warning(
                    "Detected SOCKS proxy env but socksio is unavailable; retry OpenAI client with trust_env=False"
                )
                fallback_transport = httpx.HTTPTransport(socket_options=_build_socket_keepalive_options())
                http_client = httpx.Client(
                    timeout=httpx.Timeout(self.request_timeout, connect=30.0),
                    transport=fallback_transport,
                    trust_env=False,
                )
                return (
                    OpenAI(base_url=self.base_url, api_key=self.api_key, http_client=http_client, max_retries=0)
                    if self.base_url
                    else OpenAI(api_key=self.api_key, http_client=http_client, max_retries=0)
                )

    # ------------------------------------------------------------------
    # 响应元数据提取
    # ------------------------------------------------------------------
    @staticmethod
    def _extract_metadata(resp, elapsed_ms: int) -> dict:
        """从 OpenAI 兼容响应中提取可观测性元数据。"""
        meta: dict = {"wall_time_ms": elapsed_ms}
        usage = getattr(resp, "usage", None)
        if usage:
            meta["input_tokens"] = getattr(usage, "prompt_tokens", None)
            meta["output_tokens"] = getattr(usage, "completion_tokens", None)
        # 思考模型：检查 message 中的 reasoning_content / thinking
        if resp.choices:
            msg = resp.choices[0].message
            thinking = (
                getattr(msg, "reasoning_content", None)
                or getattr(msg, "thinking", None)
            )
            if thinking:
                meta["thinking_content"] = thinking
        return meta

    # ------------------------------------------------------------------
    # 普通对话 (json_object 模式)
    # ------------------------------------------------------------------
    def chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 4000,
        json_mode: bool = False,
    ) -> LLMResponse:
        """普通对话调用，可选 json_object 模式。"""
        mdl = model or self.model
        kwargs: Dict[str, Any] = dict(
            model=mdl,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=self.request_timeout,
        )
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        t0 = time.monotonic()
        resp = self._client.chat.completions.create(**kwargs)
        elapsed_ms = int((time.monotonic() - t0) * 1000)

        msg = resp.choices[0].message
        meta = self._extract_metadata(resp, elapsed_ms)
        return LLMResponse(content=getattr(msg, "content", None), **meta)

    # ------------------------------------------------------------------
    # 结构化输出 (Pydantic schema)
    # ------------------------------------------------------------------
    def chat_structured(
        self,
        messages: List[Dict[str, Any]],
        *,
        schema_cls: Type[BaseModel],
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 4000,
        force_thinking: bool = False,
        stream: bool = False,
        audit_context: Optional[Dict[str, Any]] = None,
    ) -> LLMResponse:
        """结构化输出：严格使用 json_schema(strict=true) + Pydantic 强校验。"""
        mdl = model or self.model
        return self._structured_openai(
            messages,
            schema_cls=schema_cls,
            model=mdl,
            temperature=temperature,
            max_tokens=max_tokens,
            force_thinking=force_thinking,
            stream=stream,
            audit_context=audit_context,
        )

    # ---------- OpenAI 实现 ----------
    def _structured_openai(self, messages, *, schema_cls, model, temperature, max_tokens, force_thinking=False, stream=False, audit_context=None) -> LLMResponse:
        if self._is_zhipu:
            msg = (
                "Strict structured output in this client requires OpenAI-compatible json_schema response_format. "
                "Current provider is configured as ZhipuAI SDK path."
            )
            logger.error(msg)
            return LLMResponse(content=None, parsed=None, error_message=msg)

        schema_payload = {
            "name": schema_cls.__name__,
            "strict": True,
            "schema": _build_strict_json_schema(schema_cls),
        }

        def _try_json_object_fallback() -> Optional[LLMResponse]:
            schema_text = json.dumps(schema_payload["schema"], ensure_ascii=False, separators=(",", ":"))
            fallback_messages = [
                {
                    "role": "system",
                    "content": (
                        "Return exactly one JSON object matching the following JSON Schema. "
                        "Do not include markdown fences or any explanatory text.\n"
                        f"JSON Schema: {schema_text}"
                    ),
                },
                *messages,
            ]
            t0_fallback = time.monotonic()
            request_kwargs = {
                "model": model,
                "messages": fallback_messages,
                "response_format": {"type": "json_object"},
                "temperature": temperature,
                "timeout": self.request_timeout,
            }
            _apply_token_limit(request_kwargs, model, max_tokens)
            resp = self._client.chat.completions.create(**request_kwargs)
            elapsed_ms = int((time.monotonic() - t0_fallback) * 1000)
            msg = resp.choices[0].message
            refusal = getattr(msg, "refusal", None)
            content = _extract_structured_content(getattr(msg, "content", None))
            meta = self._extract_metadata(resp, elapsed_ms)

            if refusal or not content:
                return None

            payload = json.loads(content)
            parsed = schema_cls.model_validate(
                _normalize_structured_payload(payload, schema_cls, audit_context)
            )
            _emit_llm_audit(
                status="json_object_fallback_success",
                audit_context=audit_context,
                model=model,
                base_url=self.base_url,
                request_timeout=self.request_timeout,
                max_tokens=max_tokens,
                wall_time_ms=meta.get("wall_time_ms"),
                input_tokens=meta.get("input_tokens"),
                output_tokens=meta.get("output_tokens"),
                content_chars=len(content or ""),
            )
            return LLMResponse(
                content=content,
                parsed=parsed,
                refusal=refusal,
                **meta,
            )

        retry_max, retry_backoff, retry_max_backoff, retry_jitter = _get_retry_settings()
        last_error: Exception | None = None

        effective_stream = stream and not _model_prefers_nonstream_structured(model)

        for attempt in range(retry_max + 1):
            try:
                t0 = time.monotonic()
                if effective_stream:
                    request_kwargs = {
                        "model": model,
                        "messages": messages,
                        "response_format": {"type": "json_schema", "json_schema": schema_payload},
                        "temperature": temperature,
                        "timeout": self.request_timeout,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    }
                    _apply_token_limit(request_kwargs, model, max_tokens)
                    stream_resp = self._client.chat.completions.create(
                        **request_kwargs,
                    )

                    content_parts: list[str] = []
                    refusal_parts: list[str] = []
                    thinking_parts: list[str] = []
                    usage = None
                    hit_length_finish = False

                    try:
                        for chunk in stream_resp:
                            chunk_usage = getattr(chunk, "usage", None)
                            if chunk_usage is not None:
                                usage = chunk_usage

                            choices = getattr(chunk, "choices", None) or []
                            if not choices:
                                continue

                            finish_reason = getattr(choices[0], "finish_reason", None)
                            if finish_reason == "length":
                                hit_length_finish = True

                            delta = getattr(choices[0], "delta", None)
                            if delta is None:
                                continue

                            delta_content = _extract_text_from_delta_content(getattr(delta, "content", None))
                            if delta_content:
                                content_parts.append(delta_content)

                            delta_refusal = getattr(delta, "refusal", None)
                            if isinstance(delta_refusal, str) and delta_refusal:
                                refusal_parts.append(delta_refusal)

                            delta_reasoning = getattr(delta, "reasoning_content", None) or getattr(delta, "thinking", None)
                            if isinstance(delta_reasoning, str) and delta_reasoning:
                                thinking_parts.append(delta_reasoning)
                    finally:
                        close_fn = getattr(stream_resp, "close", None)
                        if callable(close_fn):
                            close_fn()

                    elapsed_ms = int((time.monotonic() - t0) * 1000)
                    content = _extract_structured_content("".join(content_parts))
                    refusal = "".join(refusal_parts).strip() or None

                    meta = {
                        "wall_time_ms": elapsed_ms,
                        "input_tokens": getattr(usage, "prompt_tokens", None) if usage is not None else None,
                        "output_tokens": getattr(usage, "completion_tokens", None) if usage is not None else None,
                        "thinking_content": "".join(thinking_parts) if thinking_parts else None,
                    }
                else:
                    request_kwargs = {
                        "model": model,
                        "messages": messages,
                        "response_format": {"type": "json_schema", "json_schema": schema_payload},
                        "temperature": temperature,
                        "timeout": self.request_timeout,
                    }
                    _apply_token_limit(request_kwargs, model, max_tokens)
                    resp = self._client.chat.completions.create(**request_kwargs)
                    elapsed_ms = int((time.monotonic() - t0) * 1000)
                    msg = resp.choices[0].message
                    refusal = getattr(msg, "refusal", None)
                    parsed_payload = getattr(msg, "parsed", None)
                    content = _extract_structured_content(getattr(msg, "content", None))
                    meta = self._extract_metadata(resp, elapsed_ms)

                    if parsed_payload is not None:
                        try:
                            normalized_payload = _normalize_structured_payload(parsed_payload, schema_cls, audit_context)
                            parsed = normalized_payload if isinstance(normalized_payload, schema_cls) else schema_cls.model_validate(normalized_payload)
                            _emit_llm_audit(
                                status="success",
                                audit_context=audit_context,
                                model=model,
                                base_url=self.base_url,
                                attempt=attempt + 1,
                                max_attempts=retry_max + 1,
                                request_timeout=self.request_timeout,
                                max_tokens=max_tokens,
                                wall_time_ms=meta.get("wall_time_ms"),
                                input_tokens=meta.get("input_tokens"),
                                output_tokens=meta.get("output_tokens"),
                                content_chars=len(content or ""),
                            )
                            return LLMResponse(
                                content=content,
                                parsed=parsed,
                                refusal=refusal,
                                **meta,
                            )
                        except Exception:
                            pass

                if refusal:
                    _emit_llm_audit(
                        status="refusal",
                        audit_context=audit_context,
                        model=model,
                        base_url=self.base_url,
                        attempt=attempt + 1,
                        max_attempts=retry_max + 1,
                        request_timeout=self.request_timeout,
                        max_tokens=max_tokens,
                        wall_time_ms=meta.get("wall_time_ms"),
                        input_tokens=meta.get("input_tokens"),
                        output_tokens=meta.get("output_tokens"),
                        content_chars=len(content or ""),
                        refusal=refusal,
                    )
                    return LLMResponse(
                        content=content,
                        parsed=None,
                        refusal=refusal,
                        **meta,
                    )

                if not content:
                    if not effective_stream:
                        try:
                            fallback_resp = _try_json_object_fallback()
                        except Exception as fallback_exc:
                            logger.info("OpenAI structured json_object fallback failed: %s", fallback_exc)
                        else:
                            if fallback_resp is not None:
                                return fallback_resp

                    exc = ValueError("Structured response returned empty content.")
                    _emit_llm_audit(
                        status="empty_content",
                        audit_context=audit_context,
                        model=model,
                        base_url=self.base_url,
                        attempt=attempt + 1,
                        max_attempts=retry_max + 1,
                        request_timeout=self.request_timeout,
                        max_tokens=max_tokens,
                        wall_time_ms=meta.get("wall_time_ms"),
                        input_tokens=meta.get("input_tokens"),
                        output_tokens=meta.get("output_tokens"),
                        content_chars=0,
                        content_preview=_preview_text(content),
                        error_message=str(exc),
                    )
                    setattr(exc, "_llm_audit_emitted", True)
                    raise exc

                try:
                    payload = json.loads(content)
                except json.JSONDecodeError as exc:
                    try:
                        payload = _load_repeated_root_bool_payload(content, schema_cls)
                    except Exception:
                        raise exc

                try:
                    parsed = schema_cls.model_validate(
                        _normalize_structured_payload(payload, schema_cls, audit_context)
                    )
                except Exception as exc:
                    if not effective_stream:
                        _emit_llm_audit(
                            status="parse_error",
                            audit_context=audit_context,
                            model=model,
                            base_url=self.base_url,
                            attempt=attempt + 1,
                            max_attempts=retry_max + 1,
                            request_timeout=self.request_timeout,
                            max_tokens=max_tokens,
                            wall_time_ms=meta.get("wall_time_ms"),
                            input_tokens=meta.get("input_tokens"),
                            output_tokens=meta.get("output_tokens"),
                            content_chars=len(content or ""),
                            content_preview=_preview_text(content),
                            error_message=str(exc),
                        )
                        setattr(exc, "_llm_audit_emitted", True)
                        raise

                    if hit_length_finish:
                        exc = ValueError("truncated structured JSON (finish_reason=length)")
                        _emit_llm_audit(
                            status="parse_error",
                            audit_context=audit_context,
                            model=model,
                            base_url=self.base_url,
                            attempt=attempt + 1,
                            max_attempts=retry_max + 1,
                            request_timeout=self.request_timeout,
                            max_tokens=max_tokens,
                            wall_time_ms=meta.get("wall_time_ms"),
                            input_tokens=meta.get("input_tokens"),
                            output_tokens=meta.get("output_tokens"),
                            content_chars=len(content or ""),
                            content_preview=_preview_text(content),
                            error_message=str(exc),
                        )
                        setattr(exc, "_llm_audit_emitted", True)
                        raise exc

                    # In pure-stream mode, do not issue a non-stream fallback request.
                    # Let outer retry policy handle this parse failure.
                    _emit_llm_audit(
                        status="parse_error",
                        audit_context=audit_context,
                        model=model,
                        base_url=self.base_url,
                        attempt=attempt + 1,
                        max_attempts=retry_max + 1,
                        request_timeout=self.request_timeout,
                        max_tokens=max_tokens,
                        wall_time_ms=meta.get("wall_time_ms"),
                        input_tokens=meta.get("input_tokens"),
                        output_tokens=meta.get("output_tokens"),
                        content_chars=len(content or ""),
                        content_preview=_preview_text(content),
                        error_message=str(exc),
                    )
                    setattr(exc, "_llm_audit_emitted", True)
                    raise
                _emit_llm_audit(
                    status="success",
                    audit_context=audit_context,
                    model=model,
                    base_url=self.base_url,
                    attempt=attempt + 1,
                    max_attempts=retry_max + 1,
                    request_timeout=self.request_timeout,
                    max_tokens=max_tokens,
                    wall_time_ms=meta.get("wall_time_ms"),
                    input_tokens=meta.get("input_tokens"),
                    output_tokens=meta.get("output_tokens"),
                    content_chars=len(content or ""),
                )
                return LLMResponse(
                    content=content,
                    parsed=parsed,
                    refusal=refusal,
                    **meta,
                )
            except Exception as e:
                last_error = e
                if not getattr(e, "_llm_audit_emitted", False):
                    _emit_llm_audit(
                        status="request_error",
                        audit_context=audit_context,
                        model=model,
                        base_url=self.base_url,
                        attempt=attempt + 1,
                        max_attempts=retry_max + 1,
                        request_timeout=self.request_timeout,
                        max_tokens=max_tokens,
                        content_preview=_preview_text(locals().get("content")),
                        error_message=str(e),
                    )
                if attempt < retry_max and _is_retryable_structured_error(e):
                    wait_s = _compute_retry_delay(
                        attempt,
                        backoff_base=retry_backoff,
                        max_backoff=retry_max_backoff,
                        jitter=retry_jitter,
                    )
                    logger.info(
                        "OpenAI structured json_schema retryable failure (attempt %d/%d): %s; retry in %.1fs",
                        attempt + 1,
                        retry_max + 1,
                        e,
                        wait_s,
                    )
                    if wait_s > 0:
                        time.sleep(wait_s)
                    continue

                logger.warning("OpenAI structured json_schema failed: %s", e)
                break

        return LLMResponse(content=None, parsed=None, error_message=str(last_error) if last_error else "unknown_error")


def create_llm_client(
    base_url: Optional[str],
    api_key: Optional[str],
    model: Optional[str] = None,
) -> LLMClient:
    """工厂函数：创建 LLMClient 实例。"""
    return LLMClient(base_url=base_url, api_key=api_key, model=model)
