from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re
from typing import Any

from pydantic import RootModel

from eval.core.token_usage import coerce_int
from src.extraction.llm_client import create_llm_client
from src.shared.utils import load_env

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "deepseek-v4-flash"
_DEFAULT_BASE_URL = "https://api.openai.com/v1"
_FALLBACK_MODELS = ["deepseek-v4-pro"]
_ARBiter_NOISE_MARKERS = (
	"unassigned_junk",
	"ocr:",
	"please recheck the image again",
	"no label detected",
	"failed to detect",
	"possible spurious detection",
	"complex/garbled mixture",
)


class _BoolDecisionSchema(RootModel[bool]):
	pass


def _resolve_eval_llm_config(
	*,
	base_url: str | None,
	api_key: str | None,
	model: str | None,
) -> tuple[str | None, str | None, str]:
	"""Resolve LLM config for eval arbiter.

	Priority: explicit params > EVAL_LLM_* > LLM_* > DEBUG_LLM_* > defaults.
	Default target is a generic OpenAI-compatible endpoint.
	"""
	resolved_model = (
		model
		or os.getenv("EVAL_LLM_MODEL")
		or os.getenv("LLM_MODEL_NAME")
		or os.getenv("LLM_MODEL")
		or os.getenv("DEBUG_LLM_MODEL_NAME")
		or _DEFAULT_MODEL
	)
	resolved_base_url = (
		base_url
		or os.getenv("EVAL_LLM_BASE_URL")
		or os.getenv("LLM_BASE_URL")
		or os.getenv("DEBUG_LLM_BASE_URL")
		or _DEFAULT_BASE_URL
	)
	resolved_api_key = (
		api_key
		or os.getenv("EVAL_LLM_API_KEY")
	)
	return resolved_base_url, resolved_api_key, resolved_model


def _norm(s: str) -> str:
	return str(s or "").strip().lower()


def _extract_bool_decision(value: Any) -> bool | None:
	raw = str(value or "").strip().lower()
	if not raw:
		return None
	if raw in ("true", "false"):
		return raw == "true"
	return None


def _looks_like_arbiter_noise(value: Any) -> bool:
	text = str(value or "").strip()
	if not text:
		return False
	normalized = _norm(text)
	if len(normalized) > 120:
		return True
	if "\n" in text and len(normalized) > 80:
		return True
	if normalized.count(",") >= 4 and len(normalized) > 80:
		return True
	return any(marker in normalized for marker in _ARBiter_NOISE_MARKERS)


def _summarize_for_log(value: Any, *, limit: int = 96) -> str:
	text = str(value or "").strip().replace("\n", "\\n")
	if len(text) <= limit:
		return text
	return text[: limit - 3] + "..."


# ---------------------------------------------------------------------------
# Set-based equivalence cache  (union-find / equivalence classes)
# ---------------------------------------------------------------------------

class EquivalenceCache:
	"""Maintains equivalence *classes* (sets) instead of individual pairs.

	Storage layout (JSON)::

		{
		  "entity_sets": { "<role>": [ ["a","b","c"], ["d","e"] ] },
		  "entity_neg":  { "<role>": [ ["a","d"], ... ] },
		  "field_sets":  { "<field_path>": [ ["45%","45"], ... ] },
		  "field_neg":   { "<field_path>": [ ["52% yield","66%"], ... ] }
		}

	Positive lookups:  O(|sets|) scan → same-set membership.
	Negative lookups:  frozen-set pair index.
	When a new equivalence is found, the two containing sets are merged
	(or a new two-element set is created).
	"""

	def __init__(self, path: Path | str):
		self.path = Path(path)
		self.path.parent.mkdir(parents=True, exist_ok=True)
		self._data = self._load()
		self._dirty = False

	# ---- persistence ----

	def _load(self) -> dict[str, Any]:
		if not self.path.exists():
			return {"entity_sets": {}, "entity_neg": {}, "field_sets": {}, "field_neg": {}}
		try:
			raw = json.loads(self.path.read_text(encoding="utf-8"))
			if not isinstance(raw, dict):
				return {"entity_sets": {}, "entity_neg": {}, "field_sets": {}, "field_neg": {}}
			# Convert nested lists into list-of-set for in-memory use later
			for key in ("entity_sets", "entity_neg", "field_sets", "field_neg"):
				raw.setdefault(key, {})
			return raw
		except Exception:
			return {"entity_sets": {}, "entity_neg": {}, "field_sets": {}, "field_neg": {}}

	def flush(self) -> None:
		"""Write back to disk if dirty."""
		if not self._dirty:
			return
		self.path.write_text(json.dumps(self._data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
		self._dirty = False

	# ---- entity equivalence (role-scoped) ----

	def _entity_sets(self, role: str) -> list[list[str]]:
		return self._data["entity_sets"].setdefault(role, [])

	def _entity_neg(self, role: str) -> list[list[str]]:
		return self._data["entity_neg"].setdefault(role, [])

	def get(self, left: str, right: str, role: str) -> bool | None:
		a, b = _norm(left), _norm(right)
		if a == b:
			return True
		# Check positive: same equivalence set?
		for eq_set in self._entity_sets(role):
			if a in eq_set and b in eq_set:
				return True
		# Transitive: if a is in set_x and b is in set_y and they overlap → already same set
		# Check negative:
		pair = tuple(sorted([a, b]))
		for neg in self._entity_neg(role):
			if tuple(sorted(neg)) == pair:
				return False
		return None  # unknown

	def record_equivalent(self, left: str, right: str, role: str) -> None:
		a, b = _norm(left), _norm(right)
		sets = self._entity_sets(role)
		idx_a = idx_b = -1
		for i, eq_set in enumerate(sets):
			if a in eq_set:
				idx_a = i
			if b in eq_set:
				idx_b = i
		if idx_a >= 0 and idx_a == idx_b:
			return  # already same set
		if idx_a >= 0 and idx_b >= 0:
			# merge two sets
			merged = sorted(set(sets[idx_a]) | set(sets[idx_b]))
			for idx in sorted([idx_a, idx_b], reverse=True):
				sets.pop(idx)
			sets.append(merged)
		elif idx_a >= 0:
			if b not in sets[idx_a]:
				sets[idx_a].append(b)
				sets[idx_a].sort()
		elif idx_b >= 0:
			if a not in sets[idx_b]:
				sets[idx_b].append(a)
				sets[idx_b].sort()
		else:
			sets.append(sorted([a, b]))
		self._dirty = True

	def record_not_equivalent(self, left: str, right: str, role: str) -> None:
		a, b = _norm(left), _norm(right)
		pair = sorted([a, b])
		neg = self._entity_neg(role)
		for existing in neg:
			if sorted(existing) == pair:
				return
		neg.append(pair)
		self._dirty = True

	# ---- field equivalence (field_path-scoped) ----

	def _field_sets(self, field_path: str) -> list[list[str]]:
		key = _norm(field_path) or "field"
		return self._data["field_sets"].setdefault(key, [])

	def _field_neg(self, field_path: str) -> list[list[str]]:
		key = _norm(field_path) or "field"
		return self._data["field_neg"].setdefault(key, [])

	def get_field(self, gt_value: str, pred_value: str, field_path: str) -> bool | None:
		a, b = _norm(gt_value), _norm(pred_value)
		if a == b:
			return True
		for eq_set in self._field_sets(field_path):
			if a in eq_set and b in eq_set:
				return True
		pair = tuple(sorted([a, b]))
		for neg in self._field_neg(field_path):
			if tuple(sorted(neg)) == pair:
				return False
		return None

	def record_field_equivalent(self, gt_value: str, pred_value: str, field_path: str) -> None:
		a, b = _norm(gt_value), _norm(pred_value)
		sets = self._field_sets(field_path)
		idx_a = idx_b = -1
		for i, eq_set in enumerate(sets):
			if a in eq_set:
				idx_a = i
			if b in eq_set:
				idx_b = i
		if idx_a >= 0 and idx_a == idx_b:
			return
		if idx_a >= 0 and idx_b >= 0:
			merged = sorted(set(sets[idx_a]) | set(sets[idx_b]))
			for idx in sorted([idx_a, idx_b], reverse=True):
				sets.pop(idx)
			sets.append(merged)
		elif idx_a >= 0:
			if b not in sets[idx_a]:
				sets[idx_a].append(b)
				sets[idx_a].sort()
		elif idx_b >= 0:
			if a not in sets[idx_b]:
				sets[idx_b].append(a)
				sets[idx_b].sort()
		else:
			sets.append(sorted([a, b]))
		self._dirty = True

	def record_field_not_equivalent(self, gt_value: str, pred_value: str, field_path: str) -> None:
		a, b = _norm(gt_value), _norm(pred_value)
		pair = sorted([a, b])
		neg = self._field_neg(field_path)
		for existing in neg:
			if sorted(existing) == pair:
				return
		neg.append(pair)
		self._dirty = True


class LLMEquivalenceArbiter:
	def __init__(
		self,
		*,
		enabled: bool,
		cache_path: Path,
		model: str = _DEFAULT_MODEL,
		base_url: str | None = None,
		api_key: str | None = None,
	):
		self.cache = EquivalenceCache(cache_path)
		self.model = model
		self.enabled = enabled
		self.client = None
		self.base_url: str | None = None
		self._resolved_api_key: str | None = None
		self._usage = {
			"request_count": 0,
			"cache_hits": 0,
			"field_cache_hits": 0,
			"input_tokens": 0,
			"output_tokens": 0,
		}

		if not enabled:
			return

		load_env()
		resolved_base_url, resolved_api_key, resolved_model = _resolve_eval_llm_config(
			base_url=base_url,
			api_key=api_key,
			model=model,
		)
		self.model = resolved_model
		self.base_url = resolved_base_url
		self._resolved_api_key = resolved_api_key
		if not resolved_base_url or not resolved_api_key:
			self.enabled = False
			return

		self.client = create_llm_client(resolved_base_url, resolved_api_key, self.model)
		timeout_text = os.getenv("EVAL_LLM_REQUEST_TIMEOUT_SECONDS", "").strip()
		if timeout_text:
			try:
				timeout_seconds = max(1, int(float(timeout_text)))
				if hasattr(self.client, "request_timeout"):
					self.client.request_timeout = timeout_seconds
			except ValueError:
				logger.warning("Ignoring invalid EVAL_LLM_REQUEST_TIMEOUT_SECONDS=%r", timeout_text)

	def _record_usage(self, resp: Any) -> None:
		self._usage["request_count"] += 1
		self._usage["input_tokens"] += coerce_int(getattr(resp, "input_tokens", None))
		self._usage["output_tokens"] += coerce_int(getattr(resp, "output_tokens", None))

	def usage_summary(self) -> dict[str, Any]:
		input_tokens = coerce_int(self._usage.get("input_tokens"))
		output_tokens = coerce_int(self._usage.get("output_tokens"))
		return {
			"enabled": bool(self.enabled),
			"model": self.model,
			"base_url": self.base_url,
			"request_count": coerce_int(self._usage.get("request_count")),
			"cache_hits": coerce_int(self._usage.get("cache_hits")),
			"field_cache_hits": coerce_int(self._usage.get("field_cache_hits")),
			"input_tokens": input_tokens,
			"output_tokens": output_tokens,
			"total_tokens": input_tokens + output_tokens,
		}

	def _call_llm_bool(
		self,
		messages: list[dict],
		*,
		model: str | None = None,
		log_context: dict[str, Any] | None = None,
	) -> bool | None:
		"""Call LLM with automatic fallback.

		Prefer structured enum output so the model can only choose between
		`true` and `false`. Fall back to plain chat only when structured output
		is unavailable on the current gateway/model.
		"""
		primary_model = model or self.model
		disable_model_fallback = os.getenv("EVAL_LLM_DISABLE_MODEL_FALLBACK", "").strip().lower() in {
			"1",
			"true",
			"yes",
		}
		disable_plain_fallback = os.getenv("EVAL_LLM_DISABLE_PLAIN_FALLBACK", "").strip().lower() in {
			"1",
			"true",
			"yes",
		}
		models_to_try = [primary_model]
		if not disable_model_fallback:
			models_to_try.extend(m for m in _FALLBACK_MODELS if m != primary_model)
		for mdl in models_to_try:
			client = self.client if mdl == self.model else create_llm_client(self.base_url, self._resolved_api_key, mdl)
			try:
				resp = client.chat_structured(
					messages=messages,
					schema_cls=_BoolDecisionSchema,
					model=mdl,
					temperature=0.0,
					max_tokens=32,
				)
				self._record_usage(resp)
				parsed = getattr(resp, "parsed", None)
				if isinstance(parsed, _BoolDecisionSchema):
					return bool(parsed.root)
				if isinstance(parsed, bool):
					return parsed
				decision = _extract_bool_decision(getattr(resp, "content", None))
				if decision is not None:
					return decision
			except Exception as exc:
				logger.warning("LLM arbiter structured call failed (model=%s): %s", mdl, exc)

			if disable_plain_fallback:
				continue

			try:
				resp = client.chat(
					messages=messages,
					model=mdl,
					temperature=0.0,
					max_tokens=8,
				)
				self._record_usage(resp)
				raw = (resp.content or "").strip()
				decision = _extract_bool_decision(raw)
				if decision is not None:
					return decision
				context_str = ""
				if log_context:
					context_str = (
						f", role={log_context.get('role')}, field_path={log_context.get('field_path')}, "
						f"left={log_context.get('left')!r}, right={log_context.get('right')!r}"
					)
				logger.warning("LLM arbiter returned unexpected value: %r (model=%s%s)", raw.lower(), mdl, context_str)
			except Exception as exc:
				logger.warning("LLM arbiter plain call failed (model=%s): %s", mdl, exc)
				continue
		return None

	def flush_cache(self) -> None:
		self.cache.flush()

	def are_equivalent(self, left: str, right: str, *, role: str) -> bool:
		if _norm(left) == _norm(right):
			return True

		cached = self.cache.get(left, right, role)
		if cached is not None:
			self._usage["cache_hits"] += 1
			return cached

		if _looks_like_arbiter_noise(left) or _looks_like_arbiter_noise(right):
			logger.debug(
				"Skipping noisy arbiter entity pair (role=%s, left=%r, right=%r)",
				role,
				_summarize_for_log(left),
				_summarize_for_log(right),
			)
			return False

		if not self.enabled or self.client is None:
			return False

		prompt = (
			"You are judging whether two values refer to the same chemical entity "
			"(abbreviation, name, synonym, formula, or known shorthand) in the "
			f"role of {role}. "
			"Be conservative but allow common abbreviations. "
			"If uncertain, answer false. "
			"Reply with exactly one word: true or false"
		)
		user_msg = f'A: "{left}"\nB: "{right}"\nSame entity? Reply true or false'

		result = self._call_llm_bool([
			{"role": "system", "content": prompt},
			{"role": "user", "content": user_msg},
		], log_context={
			"role": role,
			"field_path": None,
			"left": _summarize_for_log(left),
			"right": _summarize_for_log(right),
		})

		if result is None:
			return False

		if result:
			self.cache.record_equivalent(left, right, role)
		else:
			self.cache.record_not_equivalent(left, right, role)
		self.cache.flush()
		return result

	def are_field_equivalent(self, gt_value: str, pred_value: str, *, field_path: str) -> bool:
		gt_norm = _norm(gt_value)
		pred_norm = _norm(pred_value)
		if not gt_norm or not pred_norm:
			return False
		if gt_norm == pred_norm:
			return True

		cached = self.cache.get_field(gt_value, pred_value, field_path)
		if cached is not None:
			self._usage["field_cache_hits"] += 1
			return cached

		if _looks_like_arbiter_noise(gt_value) or _looks_like_arbiter_noise(pred_value):
			logger.debug(
				"Skipping noisy arbiter field pair (field_path=%s, gt=%r, pred=%r)",
				field_path,
				_summarize_for_log(gt_value),
				_summarize_for_log(pred_value),
			)
			return False

		if not self.enabled or self.client is None:
			return False

		prompt = (
			"You are judging whether a predicted value matches a ground truth value "
			f"for the field '{field_path}' in chemical reaction extraction. "
			"The predicted value matches if it covers or expresses the same meaning "
			"(abbreviations, synonyms, normalized units, solvent aliases, textual variants, "
			"or chemically identical shorthand are acceptable). "
			"Do not require identical formatting. "
			"If uncertain, answer false. "
			"Reply with exactly one word: true or false"
		)
		user_msg = f'Ground truth: "{gt_value}"\nPredicted: "{pred_value}"\nMatch? Reply true or false'

		result = self._call_llm_bool([
			{"role": "system", "content": prompt},
			{"role": "user", "content": user_msg},
		], log_context={
			"role": None,
			"field_path": field_path,
			"left": _summarize_for_log(gt_value),
			"right": _summarize_for_log(pred_value),
		})

		if result is None:
			return False

		if result:
			self.cache.record_field_equivalent(gt_value, pred_value, field_path)
		else:
			self.cache.record_field_not_equivalent(gt_value, pred_value, field_path)
		self.cache.flush()
		return result
