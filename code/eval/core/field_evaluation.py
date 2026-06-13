from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from scipy.optimize import linear_sum_assignment

from eval.core.common import SMILES_KEYS, as_list
from src.extraction.smiles_sanitizer import sanitize_smiles


ROLES: tuple[str, ...] = ("reactants", "products", "reagents", "catalysts")

IGNORED_TOP_LEVEL_FIELDS: set[str] = {
    "id",
    "reaction_id",
    "reaction_type",
    "source",
    "legacy_fields",
    "procedure",
    "source_reaction_id",
    "source_image",
    "source_type",
    "page_idx",
    "entry_idx",
    "step_idx",
    "warnings",
    "is_complete",
    "reaction_smiles",
    "scope_mode",
    "label_hints",
    "entry_id",
    "_page_idx",
    "_source_reaction_id",
    "_source_image",
    "_entry_idx",
    "_step_idx",
    "_image_type",
}

IGNORED_ENTITY_FIELDS: set[str] = {
    "id",
    "type",
    "role",
    "entity_role",
    "molecule_id",
    "confidence",
    "svg",
    "invalid",
    "isInvalid",
    "smiles_raw",
    "label_norm",
    "text_norm",
    "substituent",
}

_MORGAN_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_CANON_CACHE: dict[str, str] = {}
_FP_CACHE: dict[str, Any] = {}

_PERCENT_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*%")
_BARE_NUMBER_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*$")
_TEMPERATURE_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*°?\s*c")
_TEMPERATURE_RANGE_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*[-~]\s*(-?\d+(?:\.\d+)?)\s*°?\s*c")
_TIME_PATTERNS: tuple[tuple[re.Pattern[str], float], ...] = (
    (re.compile(r"(-?\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hour|hours)\b"), 1.0),
    (re.compile(r"(-?\d+(?:\.\d+)?)\s*(?:min|mins|minute|minutes)\b"), 1.0 / 60.0),
    (re.compile(r"(-?\d+(?:\.\d+)?)\s*(?:d|day|days)\b"), 24.0),
)

YIELD_TOLERANCE = 2.0
EE_TOLERANCE = 2.0
TEMP_TOLERANCE_C = 5.0
TIME_TOLERANCE_H = 0.5

SOLVENT_ALIASES = {
    "chcl3": "chcl3",
    "chloroform": "chcl3",
    "cdcl3": "cdcl3",
    "dcm": "dcm",
    "ch2cl2": "dcm",
    "dichloromethane": "dcm",
    "methylene chloride": "dcm",
    "etoac": "etoac",
    "ethyl acetate": "etoac",
    "meoh": "meoh",
    "methanol": "meoh",
    "etoh": "etoh",
    "ethanol": "etoh",
    "thf": "thf",
    "tetrahydrofuran": "thf",
    "dmf": "dmf",
    "dma": "dma",
    "dmso": "dmso",
    "mecn": "mecn",
    "acetonitrile": "mecn",
    "toluene": "toluene",
    "hexane": "hexane",
    "petroleum ether": "pet_ether",
    "ether": "ether",
    "diethyl ether": "ether",
    "dioxane": "dioxane",
    "1,4-dioxane": "dioxane",
    "water": "water",
    "h2o": "water",
    "acetone": "acetone",
}


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _normalize_text(value: Any) -> str:
    text = _clean_text(value).lower()
    text = text.replace("−", "-")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _compact_text(value: Any) -> str:
    text = _normalize_text(value)
    return re.sub(r"[\s,;()\[\]]+", "", text)


def _pick_smiles(item: dict[str, Any]) -> str:
    for key in SMILES_KEYS:
        value = _clean_text(item.get(key))
        if value:
            return sanitize_smiles(value) or ""
    return ""


def _canonical_smiles(smiles: str) -> str:
    if not smiles:
        return ""
    if smiles in _CANON_CACHE:
        return _CANON_CACHE[smiles]
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        _CANON_CACHE[smiles] = ""
        return ""
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    _CANON_CACHE[smiles] = canonical
    return canonical


def _fingerprint(smiles: str) -> Any | None:
    canonical = _canonical_smiles(smiles)
    if not canonical:
        return None
    if canonical in _FP_CACHE:
        return _FP_CACHE[canonical]
    mol = Chem.MolFromSmiles(canonical)
    if mol is None:
        _FP_CACHE[canonical] = None
        return None
    fp = _MORGAN_GENERATOR.GetFingerprint(mol)
    _FP_CACHE[canonical] = fp
    return fp


def _molecular_similarity(smiles_a: str, smiles_b: str) -> float:
    fp_a = _fingerprint(smiles_a)
    fp_b = _fingerprint(smiles_b)
    if fp_a is None or fp_b is None:
        return 0.0
    return float(DataStructs.TanimotoSimilarity(fp_a, fp_b))


def _parse_percent(value: Any) -> float | None:
    text = _clean_text(value)
    if not text:
        return None
    match = _PERCENT_RE.search(text)
    return float(match.group(1)) if match else None


def _parse_bare_number(value: Any) -> float | None:
    """Parse a plain number without % sign (e.g. '45' for yield comparison)."""
    text = _clean_text(value)
    if not text:
        return None
    match = _BARE_NUMBER_RE.match(text)
    return float(match.group(1)) if match else None


def _parse_temperature_celsius(value: Any) -> float | None:
    text = _normalize_text(value)
    if not text:
        return None
    if text in {"rt", "room temperature", "ambient", "ambient temperature"}:
        return 25.0
    range_match = _TEMPERATURE_RANGE_RE.search(text)
    if range_match:
        return (float(range_match.group(1)) + float(range_match.group(2))) / 2.0
    match = _TEMPERATURE_RE.search(text)
    return float(match.group(1)) if match else None


def _parse_time_hours(value: Any) -> float | None:
    text = _normalize_text(value)
    if not text:
        return None
    if "overnight" in text:
        return 16.0
    for pattern, scale in _TIME_PATTERNS:
        match = pattern.search(text)
        if match:
            return float(match.group(1)) * scale
    return None


def _extract_solvent_tokens(value: Any) -> set[str]:
    text = _normalize_text(value)
    if not text:
        return set()
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens: set[str] = set()
    for alias, canonical in sorted(SOLVENT_ALIASES.items(), key=lambda item: len(item[0]), reverse=True):
        pattern = rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])"
        if re.search(pattern, text):
            tokens.add(canonical)
    if tokens:
        return tokens
    for part in re.split(r"\s*/\s*|\s*\+\s*|\s+and\s+", text):
        part = part.strip(" ,;.")
        if part:
            tokens.add(part)
    return tokens


def _is_scalar_list(values: list[Any]) -> bool:
    return all(not isinstance(value, (dict, list)) for value in values)


def _metric_entry() -> Counter:
    return Counter({"gt_total": 0, "pred_total": 0, "tp": 0})


def _record_presence(metric_counters: dict[str, Counter], field_path: str, *, side: str, count: int = 1) -> None:
    if count <= 0:
        return
    entry = metric_counters.setdefault(field_path, _metric_entry())
    key = "gt_total" if side == "gt" else "pred_total"
    entry[key] += count


def _record_match(metric_counters: dict[str, Counter], field_path: str, method: str) -> None:
    entry = metric_counters.setdefault(field_path, _metric_entry())
    entry["tp"] += 1
    entry[f"method::{method}"] += 1


def _precision_recall_f1(tp: float, pred_total: float, gt_total: float) -> dict[str, float]:
    precision = tp / pred_total if pred_total else 0.0
    recall = tp / gt_total if gt_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def _field_hint(field_path: str) -> str:
    return field_path.lower()


def _compare_scalar_values(
    gt_value: Any,
    pred_value: Any,
    *,
    field_path: str,
    arbiter: Any | None,
) -> dict[str, Any]:
    gt_text = _clean_text(gt_value)
    pred_text = _clean_text(pred_value)
    gt_present = bool(gt_text)
    pred_present = bool(pred_text)
    if not gt_present or not pred_present:
        return {"gt_present": gt_present, "pred_present": pred_present, "matched": False, "method": None}

    gt_norm = _normalize_text(gt_text)
    pred_norm = _normalize_text(pred_text)
    if gt_norm == pred_norm:
        return {"gt_present": True, "pred_present": True, "matched": True, "method": "exact"}

    gt_compact = _compact_text(gt_text)
    pred_compact = _compact_text(pred_text)
    if gt_compact and gt_compact == pred_compact:
        return {"gt_present": True, "pred_present": True, "matched": True, "method": "normalized"}

    if gt_compact and gt_compact in pred_compact:
        return {"gt_present": True, "pred_present": True, "matched": True, "method": "contains"}

    hint = _field_hint(field_path)

    if "temperature" in hint:
        gt_temp = _parse_temperature_celsius(gt_text)
        pred_temp = _parse_temperature_celsius(pred_text)
        if gt_temp is not None and pred_temp is not None and abs(gt_temp - pred_temp) <= TEMP_TOLERANCE_C:
            return {"gt_present": True, "pred_present": True, "matched": True, "method": "temperature_tolerance"}

    if hint.endswith("time") or "time_" in hint or ".time" in hint:
        gt_time = _parse_time_hours(gt_text)
        pred_time = _parse_time_hours(pred_text)
        if gt_time is not None and pred_time is not None and abs(gt_time - pred_time) <= TIME_TOLERANCE_H:
            return {"gt_present": True, "pred_present": True, "matched": True, "method": "time_tolerance"}

    if "yield" in hint:
        gt_percent = _parse_percent(gt_text) or _parse_bare_number(gt_text)
        pred_percent = _parse_percent(pred_text) or _parse_bare_number(pred_text)
        if gt_percent is not None and pred_percent is not None and abs(gt_percent - pred_percent) <= YIELD_TOLERANCE:
            return {"gt_present": True, "pred_present": True, "matched": True, "method": "yield_tolerance"}

    if "stereo" in hint or hint.endswith("ee") or "other_results" in hint:
        gt_percent = _parse_percent(gt_text) or _parse_bare_number(gt_text)
        pred_percent = _parse_percent(pred_text) or _parse_bare_number(pred_text)
        if gt_percent is not None and pred_percent is not None and abs(gt_percent - pred_percent) <= EE_TOLERANCE:
            return {"gt_present": True, "pred_present": True, "matched": True, "method": "stereo_tolerance"}

    if "solvent" in hint:
        gt_tokens = _extract_solvent_tokens(gt_text)
        pred_tokens = _extract_solvent_tokens(pred_text)
        if gt_tokens and pred_tokens and gt_tokens & pred_tokens:
            return {"gt_present": True, "pred_present": True, "matched": True, "method": "solvent_token"}

    if arbiter is not None:
        equivalent = arbiter.are_field_equivalent(
            gt_text,
            pred_text,
            field_path=field_path,
        )
        if equivalent:
            return {"gt_present": True, "pred_present": True, "matched": True, "method": "llm"}

    return {"gt_present": True, "pred_present": True, "matched": False, "method": None}


def _compare_scalar_lists(
    gt_values: list[Any],
    pred_values: list[Any],
    *,
    field_path: str,
    metric_counters: dict[str, Counter],
    arbiter: Any | None,
) -> None:
    gt_strings = [_clean_text(value) for value in gt_values if _clean_text(value)]
    pred_strings = [_clean_text(value) for value in pred_values if _clean_text(value)]
    _record_presence(metric_counters, field_path, side="gt", count=len(gt_strings))
    _record_presence(metric_counters, field_path, side="pred", count=len(pred_strings))

    if not gt_strings or not pred_strings:
        return

    score_matrix = np.zeros((len(gt_strings), len(pred_strings)))
    details: dict[tuple[int, int], dict[str, Any]] = {}
    for gt_index, gt_value in enumerate(gt_strings):
        for pred_index, pred_value in enumerate(pred_strings):
            result = _compare_scalar_values(
                gt_value,
                pred_value,
                field_path=field_path,
                arbiter=arbiter,
            )
            details[(gt_index, pred_index)] = result
            score_matrix[gt_index, pred_index] = 1.0 if result["matched"] else 0.0

    row_indices, col_indices = linear_sum_assignment(-score_matrix)
    for gt_index, pred_index in zip(row_indices.tolist(), col_indices.tolist()):
        if score_matrix[gt_index, pred_index] <= 0:
            continue
        result = details[(gt_index, pred_index)]
        _record_match(metric_counters, field_path, result["method"] or "unknown")


def _record_scalar_field(
    metric_counters: dict[str, Counter],
    field_path: str,
    gt_value: Any,
    pred_value: Any,
    *,
    arbiter: Any | None,
) -> None:
    result = _compare_scalar_values(gt_value, pred_value, field_path=field_path, arbiter=arbiter)
    if result["gt_present"]:
        _record_presence(metric_counters, field_path, side="gt")
    if result["pred_present"]:
        _record_presence(metric_counters, field_path, side="pred")
    if result["matched"]:
        _record_match(metric_counters, field_path, result["method"] or "unknown")


def _record_unmatched_simple_fields(
    metric_counters: dict[str, Counter],
    base_path: str,
    payload: dict[str, Any],
    *,
    side: str,
    ignore_fields: set[str],
) -> None:
    for key, value in payload.items():
        if key in ignore_fields or key in SMILES_KEYS:
            continue
        field_path = f"{base_path}.{key}"
        if isinstance(value, dict):
            _record_unmatched_simple_fields(metric_counters, field_path, value, side=side, ignore_fields=set())
            continue
        if isinstance(value, list):
            if _is_scalar_list(value):
                cleaned = [_clean_text(item) for item in value if _clean_text(item)]
                _record_presence(metric_counters, field_path, side=side, count=len(cleaned))
            continue
        if _clean_text(value):
            _record_presence(metric_counters, field_path, side=side)


def _record_matched_simple_fields(
    metric_counters: dict[str, Counter],
    base_path: str,
    gt_payload: dict[str, Any],
    pred_payload: dict[str, Any],
    *,
    arbiter: Any | None,
    ignore_fields: set[str],
) -> None:
    all_keys = set(gt_payload.keys()) | set(pred_payload.keys())
    for key in all_keys:
        if key in ignore_fields or key in SMILES_KEYS:
            continue
        gt_value = gt_payload.get(key)
        pred_value = pred_payload.get(key)
        field_path = f"{base_path}.{key}"
        if isinstance(gt_value, dict) or isinstance(pred_value, dict):
            _record_matched_simple_fields(
                metric_counters,
                field_path,
                _as_dict(gt_value),
                _as_dict(pred_value),
                arbiter=arbiter,
                ignore_fields=set(),
            )
            continue
        if isinstance(gt_value, list) or isinstance(pred_value, list):
            gt_list = as_list(gt_value)
            pred_list = as_list(pred_value)
            if _is_scalar_list(gt_list) and _is_scalar_list(pred_list):
                _compare_scalar_lists(
                    gt_list,
                    pred_list,
                    field_path=field_path,
                    metric_counters=metric_counters,
                    arbiter=arbiter,
                )
            continue
        _record_scalar_field(
            metric_counters,
            field_path,
            gt_value,
            pred_value,
            arbiter=arbiter,
        )


def _entity_identity_score(
    gt_item: dict[str, Any],
    pred_item: dict[str, Any],
    *,
    role: str,
    arbiter: Any | None,
    mol_threshold: float,
) -> float:
    def _text_candidates(item: dict[str, Any]) -> list[str]:
        candidates: list[str] = []
        for key in ("name", "label"):
            value = _clean_text(item.get(key))
            if value:
                candidates.append(value)
        # NOTE: SMILES intentionally excluded from text candidates.
        # SMILES comparison is handled separately via molecular similarity.
        # Payload fields (yield, stereo, amount, etc.) are compared at
        # the field level, NOT used for entity identity matching.
        seen: set[str] = set()
        unique: list[str] = []
        for candidate in candidates:
            norm = _normalize_text(candidate)
            if norm and norm not in seen:
                seen.add(norm)
                unique.append(candidate)
        return unique

    gt_smiles = _pick_smiles(gt_item)
    pred_smiles = _pick_smiles(pred_item)
    if gt_smiles and pred_smiles:
        gt_canonical = _canonical_smiles(gt_smiles)
        pred_canonical = _canonical_smiles(pred_smiles)
        if gt_canonical and gt_canonical == pred_canonical:
            return 1.0
        similarity = _molecular_similarity(gt_smiles, pred_smiles)
        if similarity >= mol_threshold:
            return similarity
        # Both have SMILES but molecules don't match → definitively different.
        # Do NOT fall through to text/label comparison.
        return 0.0

    # At least one entity lacks SMILES → try text-based matching.
    gt_texts = _text_candidates(gt_item)
    pred_texts = _text_candidates(pred_item)

    if arbiter is not None:
        for left_value in gt_texts:
            for right_value in pred_texts:
                try:
                    if arbiter.are_equivalent(left_value, right_value, role=role):
                        return 1.0
                except Exception:
                    continue

    for left_value in gt_texts:
        for right_value in pred_texts:
            result = _compare_scalar_values(
                left_value,
                right_value,
                field_path=f"{role}.identity",
                arbiter=None,
            )
            if result["matched"]:
                return 1.0

    return 0.0


def _align_role_entities(
    gt_items: list[dict[str, Any]],
    pred_items: list[dict[str, Any]],
    *,
    role: str,
    arbiter: Any | None,
    mol_threshold: float,
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    if not gt_items or not pred_items:
        return [], list(range(len(gt_items))), list(range(len(pred_items)))

    score_matrix = np.zeros((len(gt_items), len(pred_items)))
    for gt_index, gt_item in enumerate(gt_items):
        for pred_index, pred_item in enumerate(pred_items):
            score_matrix[gt_index, pred_index] = _entity_identity_score(
                gt_item,
                pred_item,
                role=role,
                arbiter=arbiter,
                mol_threshold=mol_threshold,
            )

    row_indices, col_indices = linear_sum_assignment(-score_matrix)
    matched_pairs: list[tuple[int, int, float]] = []
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    for gt_index, pred_index in zip(row_indices.tolist(), col_indices.tolist()):
        score = float(score_matrix[gt_index, pred_index])
        if score < mol_threshold:
            continue
        matched_pairs.append((gt_index, pred_index, score))
        matched_gt.add(gt_index)
        matched_pred.add(pred_index)

    unmatched_gt = [index for index in range(len(gt_items)) if index not in matched_gt]
    unmatched_pred = [index for index in range(len(pred_items)) if index not in matched_pred]
    return matched_pairs, unmatched_gt, unmatched_pred


def _finalize_counter(counter: Counter) -> dict[str, Any]:
    result = {
        "gt_total": int(counter.get("gt_total", 0)),
        "pred_total": int(counter.get("pred_total", 0)),
        "tp": int(counter.get("tp", 0)),
    }
    result.update(_precision_recall_f1(result["tp"], result["pred_total"], result["gt_total"]))
    methods = {
        key.split("::", 1)[1]: int(value)
        for key, value in counter.items()
        if key.startswith("method::")
    }
    if methods:
        result["match_methods"] = methods
    return result


def compute_field_level_metrics(
    gt_reactions: list[dict[str, Any]],
    pred_reactions: list[dict[str, Any]],
    matched_reaction_pairs: list[tuple[int, int, float]],
    *,
    arbiter: Any | None,
    mol_threshold: float,
) -> dict[str, Any]:
    field_counters: dict[str, Counter] = defaultdict(_metric_entry)
    role_counters: dict[str, Counter] = {role: Counter({"gt_total": 0, "pred_total": 0, "tp": 0}) for role in ROLES}

    matched_gt_indices = {gt_index for gt_index, _, _ in matched_reaction_pairs}
    matched_pred_indices = {pred_index for _, pred_index, _ in matched_reaction_pairs}

    for gt_index, pred_index, _ in matched_reaction_pairs:
        gt_reaction = gt_reactions[gt_index]
        pred_reaction = pred_reactions[pred_index]

        _record_matched_simple_fields(
            field_counters,
            "conditions",
            _as_dict(gt_reaction.get("conditions")),
            _as_dict(pred_reaction.get("conditions")),
            arbiter=arbiter,
            ignore_fields=set(),
        )

        gt_extras = {key: value for key, value in gt_reaction.items() if key not in ROLES and key != "conditions" and key not in IGNORED_TOP_LEVEL_FIELDS}
        pred_extras = {key: value for key, value in pred_reaction.items() if key not in ROLES and key != "conditions" and key not in IGNORED_TOP_LEVEL_FIELDS}
        _record_matched_simple_fields(
            field_counters,
            "reaction",
            gt_extras,
            pred_extras,
            arbiter=arbiter,
            ignore_fields=set(),
        )

        for role in ROLES:
            gt_items = [_as_dict(item) for item in as_list(gt_reaction.get(role)) if _as_dict(item)]
            pred_items = [_as_dict(item) for item in as_list(pred_reaction.get(role)) if _as_dict(item)]
            role_counters[role]["gt_total"] += len(gt_items)
            role_counters[role]["pred_total"] += len(pred_items)

            entity_pairs, unmatched_gt, unmatched_pred = _align_role_entities(
                gt_items,
                pred_items,
                role=role,
                arbiter=arbiter,
                mol_threshold=mol_threshold,
            )
            role_counters[role]["tp"] += len(entity_pairs)

            for gt_item_index, pred_item_index, _ in entity_pairs:
                _record_matched_simple_fields(
                    field_counters,
                    role,
                    gt_items[gt_item_index],
                    pred_items[pred_item_index],
                    arbiter=arbiter,
                    ignore_fields=IGNORED_ENTITY_FIELDS,
                )

            for gt_item_index in unmatched_gt:
                _record_unmatched_simple_fields(
                    field_counters,
                    role,
                    gt_items[gt_item_index],
                    side="gt",
                    ignore_fields=IGNORED_ENTITY_FIELDS,
                )

            for pred_item_index in unmatched_pred:
                _record_unmatched_simple_fields(
                    field_counters,
                    role,
                    pred_items[pred_item_index],
                    side="pred",
                    ignore_fields=IGNORED_ENTITY_FIELDS,
                )

    for gt_index, gt_reaction in enumerate(gt_reactions):
        if gt_index in matched_gt_indices:
            continue
        _record_unmatched_simple_fields(
            field_counters,
            "conditions",
            _as_dict(gt_reaction.get("conditions")),
            side="gt",
            ignore_fields=set(),
        )
        gt_extras = {key: value for key, value in gt_reaction.items() if key not in ROLES and key != "conditions" and key not in IGNORED_TOP_LEVEL_FIELDS}
        _record_unmatched_simple_fields(
            field_counters,
            "reaction",
            gt_extras,
            side="gt",
            ignore_fields=set(),
        )
        for role in ROLES:
            gt_items = [_as_dict(item) for item in as_list(gt_reaction.get(role)) if _as_dict(item)]
            role_counters[role]["gt_total"] += len(gt_items)
            for item in gt_items:
                _record_unmatched_simple_fields(
                    field_counters,
                    role,
                    item,
                    side="gt",
                    ignore_fields=IGNORED_ENTITY_FIELDS,
                )

    for pred_index, pred_reaction in enumerate(pred_reactions):
        if pred_index in matched_pred_indices:
            continue
        _record_unmatched_simple_fields(
            field_counters,
            "conditions",
            _as_dict(pred_reaction.get("conditions")),
            side="pred",
            ignore_fields=set(),
        )
        pred_extras = {key: value for key, value in pred_reaction.items() if key not in ROLES and key != "conditions" and key not in IGNORED_TOP_LEVEL_FIELDS}
        _record_unmatched_simple_fields(
            field_counters,
            "reaction",
            pred_extras,
            side="pred",
            ignore_fields=set(),
        )
        for role in ROLES:
            pred_items = [_as_dict(item) for item in as_list(pred_reaction.get(role)) if _as_dict(item)]
            role_counters[role]["pred_total"] += len(pred_items)
            for item in pred_items:
                _record_unmatched_simple_fields(
                    field_counters,
                    role,
                    item,
                    side="pred",
                    ignore_fields=IGNORED_ENTITY_FIELDS,
                )

    return {
        "role_entity_metrics": {
            role: {
                **{
                    "gt_total": int(counter.get("gt_total", 0)),
                    "pred_total": int(counter.get("pred_total", 0)),
                    "tp": int(counter.get("tp", 0)),
                },
                **_precision_recall_f1(
                    float(counter.get("tp", 0)),
                    float(counter.get("pred_total", 0)),
                    float(counter.get("gt_total", 0)),
                ),
            }
            for role, counter in role_counters.items()
        },
        "field_level_metrics": {
            field_path: _finalize_counter(counter)
            for field_path, counter in sorted(field_counters.items())
            if counter.get("gt_total", 0) or counter.get("pred_total", 0)
        },
    }