from __future__ import annotations

from typing import Any


SMILES_KEYS: tuple[str, ...] = (
    "smiles",
    "SMILES",
    "canonical_smiles",
    "canon_smiles",
    "smi",
    "structure_smiles",
)


def as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def extract_reaction_records(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        reactions = payload.get("reactions")
        if isinstance(reactions, list):
            return [reaction for reaction in reactions if isinstance(reaction, dict)]
        if any(
            key in payload
            for key in {"reaction_id", "reactants", "products", "reagents", "catalysts", "conditions"}
        ):
            return [payload]
    if isinstance(payload, list):
        return [reaction for reaction in payload if isinstance(reaction, dict)]
    return []