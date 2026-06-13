from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit import DataStructs
from rdkit import RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem import rdMolDescriptors
from scipy.optimize import linear_sum_assignment

RDLogger.DisableLog("rdApp.*")


def _norm(s: Any) -> str:
    if s is None:
        return ""
    return str(s).strip().lower()


def _as_entity(e: Any) -> dict[str, Any]:
    if isinstance(e, dict):
        return {
            "smiles": str(e.get("smiles") or "").strip(),
            "name": str(e.get("name") or "").strip(),
            "label": str(e.get("label") or "").strip(),
            "payload": e.get("payload") or {},
            "entity_role": str(e.get("entity_role") or "").strip(),
        }

    text = str(e or "").strip()
    if not text:
        return {"smiles": "", "name": "", "label": "", "payload": {}, "entity_role": ""}

    mol = Chem.MolFromSmiles(text)
    if mol is not None:
        return {"smiles": text, "name": "", "label": "", "payload": {}, "entity_role": ""}

    return {"smiles": "", "name": text, "label": text, "payload": {}, "entity_role": ""}


class ReactionSoftScorer:
    def __init__(
        self,
        mol_threshold: float = 0.3,
        w_prod: float = 0.4,
        w_react: float = 0.4,
        w_reag: float = 0.2,
        field_weight: float = 0.3,
        name_threshold: float = 0.9,
        llm_arbiter: Any = None,
        field_scorer: Any = None,
        mol_similarity_method: str = "morgan",
    ):
        if mol_similarity_method not in {"morgan", "atompair"}:
            raise ValueError(f"Unsupported mol_similarity_method: {mol_similarity_method}")
        if not 0.0 <= field_weight <= 1.0:
            raise ValueError(f"field_weight must be in [0, 1], got {field_weight}")

        self.mol_threshold = mol_threshold
        self.w_prod = w_prod
        self.w_react = w_react
        self.w_reag = w_reag
        self.field_weight = field_weight
        self.name_threshold = name_threshold
        self.llm_arbiter = llm_arbiter
        self.field_scorer = field_scorer
        self.mol_similarity_method = mol_similarity_method

        self._mol_cache: dict[str, Any] = {}
        self._morgan_cache: dict[str, Any] = {}
        self._atompair_cache: dict[str, Any] = {}

    def _mol(self, smiles: str):
        if not smiles:
            return None
        if smiles in self._mol_cache:
            return self._mol_cache[smiles]
        try:
            mol = Chem.MolFromSmiles(smiles)
        except Exception:
            mol = None
        self._mol_cache[smiles] = mol
        return mol

    def _morgan_fp(self, smiles: str):
        if smiles in self._morgan_cache:
            return self._morgan_cache[smiles]
        mol = self._mol(smiles)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048) if mol is not None else None
        self._morgan_cache[smiles] = fp
        return fp

    def _atompair_fp(self, smiles: str):
        if smiles in self._atompair_cache:
            return self._atompair_cache[smiles]
        mol = self._mol(smiles)
        fp = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(mol, nBits=2048) if mol is not None else None
        self._atompair_cache[smiles] = fp
        return fp

    def molecular_similarity(self, smiles_a: str, smiles_b: str) -> float:
        if self.mol_similarity_method == "morgan":
            fp_a = self._morgan_fp(smiles_a)
            fp_b = self._morgan_fp(smiles_b)
        else:
            fp_a = self._atompair_fp(smiles_a)
            fp_b = self._atompair_fp(smiles_b)

        if fp_a is None or fp_b is None:
            return 0.0

        sim = float(DataStructs.TanimotoSimilarity(fp_a, fp_b))

        return sim if sim >= self.mol_threshold else 0.0

    def _can_use_llm(self, left: dict[str, Any], right: dict[str, Any], *, role: str) -> bool:
        return self.llm_arbiter is not None

    def _entity_text(self, ent: dict[str, Any]) -> str:
        if _norm(ent.get("name")):
            return str(ent.get("name"))
        return str(ent.get("label") or "")

    def _name_or_payload_similarity(self, left: dict[str, Any], right: dict[str, Any], *, role: str) -> float:
        a = _norm(self._entity_text(left))
        b = _norm(self._entity_text(right))
        if not a or not b:
            return 0.0
        if a == b:
            return 1.0

        if self._can_use_llm(left, right, role=role):
            try:
                eq = self.llm_arbiter.are_equivalent(a, b, role=role)
                return 1.0 if eq else 0.0
            except Exception:
                return 0.0

        ratio = SequenceMatcher(None, a, b).ratio()
        if ratio >= self.name_threshold:
            return float(ratio)

        return 0.0

    def entity_similarity(self, e1: Any, e2: Any, *, role: str) -> float:
        left = _as_entity(e1)
        right = _as_entity(e2)

        left_smiles = left["smiles"]
        right_smiles = right["smiles"]

        if left_smiles and right_smiles:
            return self.molecular_similarity(left_smiles, right_smiles)

        # Cross-modality: one has SMILES, other doesn't → no comparison.
        if left_smiles or right_smiles:
            return 0.0

        # Name/label comparison path.
        left_text = _norm(self._entity_text(left))
        right_text = _norm(self._entity_text(right))
        if left_text and right_text:
            return self._name_or_payload_similarity(left, right, role=role)

        return 0.0

    def score_role_set(self, gt_list: list[Any], pred_list: list[Any], *, role: str) -> float:
        if not gt_list and not pred_list:
            return 1.0
        if not gt_list or not pred_list:
            return 0.0

        cost_matrix = np.zeros((len(gt_list), len(pred_list)))
        for i, e1 in enumerate(gt_list):
            for j, e2 in enumerate(pred_list):
                cost_matrix[i, j] = self.entity_similarity(e1, e2, role=role)

        row_ind, col_ind = linear_sum_assignment(-cost_matrix)
        stp = float(cost_matrix[row_ind, col_ind].sum())
        max_len = max(len(gt_list), len(pred_list))
        return stp / max_len if max_len > 0 else 0.0

    def score_reaction(self, gt_rxn: dict[str, list[Any]], pred_rxn: dict[str, list[Any]]) -> float:
        prod_score = self.score_role_set(gt_rxn.get("products", []), pred_rxn.get("products", []), role="products")
        react_score = self.score_role_set(gt_rxn.get("reactants", []), pred_rxn.get("reactants", []), role="reactants")
        reag_score = self.score_role_set(gt_rxn.get("reagents", []), pred_rxn.get("reagents", []), role="reagents")
        role_score = self.w_prod * prod_score + self.w_react * react_score + self.w_reag * reag_score

        if self.field_scorer is None or self.field_weight == 0.0:
            return role_score

        field_score = self.field_scorer(gt_rxn, pred_rxn)
        if field_score is None:
            return role_score

        return (1.0 - self.field_weight) * role_score + self.field_weight * field_score

    def match_document_reactions(
        self,
        gt_reactions: list[dict[str, list[Any]]],
        pred_reactions: list[dict[str, list[Any]]],
        reaction_threshold: float = 0.45,
    ) -> tuple[float, float, float, list[tuple[int, int, float]]]:
        if not gt_reactions and not pred_reactions:
            return 1.0, 1.0, 1.0, []
        if not gt_reactions or not pred_reactions:
            return 0.0, 0.0, 0.0, []

        cost_matrix = np.zeros((len(gt_reactions), len(pred_reactions)))
        for i, gt_r in enumerate(gt_reactions):
            for j, pred_r in enumerate(pred_reactions):
                cost_matrix[i, j] = self.score_reaction(gt_r, pred_r)

        row_ind, col_ind = linear_sum_assignment(-cost_matrix)

        stp = 0.0
        matched_pairs: list[tuple[int, int, float]] = []
        for r, c in zip(row_ind, col_ind):
            score = float(cost_matrix[r, c])
            if score >= reaction_threshold:
                stp += score
                matched_pairs.append((int(r), int(c), score))

        soft_precision = stp / len(pred_reactions) if pred_reactions else 0.0
        soft_recall = stp / len(gt_reactions) if gt_reactions else 0.0
        soft_f1 = (
            2 * (soft_precision * soft_recall) / (soft_precision + soft_recall)
            if (soft_precision + soft_recall) > 0
            else 0.0
        )
        return soft_precision, soft_recall, soft_f1, matched_pairs
