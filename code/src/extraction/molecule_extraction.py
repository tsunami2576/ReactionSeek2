"""分子提取模块：SMILES 规范化"""
from __future__ import annotations

from typing import Optional

from rdkit import Chem, RDLogger


def canonicalize_smiles(smiles: str) -> Optional[str]:
    """RDKit 规范化 SMILES，过滤噪声片段"""
    RDLogger.logger().setLevel(RDLogger.CRITICAL)
    mol = Chem.MolFromSmiles(smiles)
    RDLogger.logger().setLevel(RDLogger.ERROR)
    if mol is None:
        return None
    # 过滤噪声：原子数 < 3 或分子量 < 30 视为无意义片段
    heavy = mol.GetNumHeavyAtoms()
    if heavy < 3:
        return None
    from rdkit.Chem import Descriptors
    if Descriptors.MolWt(mol) < 30.0:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
