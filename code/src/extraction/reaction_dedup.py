"""反应去重与合并模块

负责识别和合并重复的反应记录。

去重策略：
1. 精确匹配：相同的反应物和产物 SMILES
2. 模糊匹配：相同的标签组合（当 SMILES 不完整时）
3. 保留策略：保留信息最完整的版本，合并来源信息
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .schema import NormalizedReaction, NormalizedReactionGroup


@dataclass
class DeduplicationStats:
    """去重统计"""
    total_input: int = 0
    unique_reactions: int = 0
    duplicates_merged: int = 0
    merge_groups: int = 0  # 有多个来源的反应数


def compute_reaction_signature(
    rxn: NormalizedReaction,
    use_smiles: bool = True,
    use_labels: bool = True,
) -> str:
    """计算反应签名用于去重
    
    签名策略：
    1. 优先使用规范化 SMILES（精确）
    2. 如果 SMILES 不完整，使用标签（模糊）
    3. 忽略条件差异（同一反应不同条件视为同一反应）
    
    Args:
        rxn: 标准化反应
        use_smiles: 是否使用 SMILES
        use_labels: 是否使用标签
        
    Returns:
        签名字符串
    """
    parts = []
    
    # 反应物
    reactant_ids = []
    for r in sorted(rxn.reactants, key=lambda x: x.molecule.label):
        if use_smiles and r.molecule.smiles:
            reactant_ids.append(f"S:{r.molecule.smiles}")
        elif use_labels and r.molecule.label:
            reactant_ids.append(f"L:{r.molecule.label}")
    parts.append("R[" + ",".join(reactant_ids) + "]")
    
    # 产物
    product_ids = []
    for p in sorted(rxn.products, key=lambda x: x.molecule.label):
        if use_smiles and p.molecule.smiles:
            product_ids.append(f"S:{p.molecule.smiles}")
        elif use_labels and p.molecule.label:
            product_ids.append(f"L:{p.molecule.label}")
    parts.append("P[" + ",".join(product_ids) + "]")

    variant_payload = _variant_identity_payload(rxn)
    if variant_payload is not None:
        parts.append("V[" + json.dumps(variant_payload, sort_keys=True, ensure_ascii=True) + "]")
    
    signature = "|".join(parts)
    
    # 使用 MD5 缩短签名
    return hashlib.md5(signature.encode()).hexdigest()


def _variant_identity_payload(rxn: NormalizedReaction) -> Optional[Dict[str, Any]]:
    """Return non-core fields that should keep parallel experiments separate."""
    src_type = (rxn.source_type or "").strip().lower()
    if not any(token in src_type for token in ("optimization", "substrate_scope")):
        return None

    payload = {
        "temperature_celsius": rxn.conditions.temperature_celsius,
        "temperature_str": rxn.conditions.temperature_str,
        "time_hours": rxn.conditions.time_hours,
        "time_str": rxn.conditions.time_str,
        "solvents": list(rxn.conditions.solvents or []),
        "other": list(rxn.conditions.other or []),
        "catalysts": [
            {
                "label": c.molecule.label,
                "smiles": c.molecule.smiles,
                "amount": c.amount,
            }
            for c in sorted(rxn.catalysts, key=lambda x: (x.molecule.label or "", x.amount or ""))
        ],
        "reagents": [
            {
                "label": r.molecule.label,
                "name": r.molecule.name,
                "smiles": r.molecule.smiles,
                "amount": r.amount,
            }
            for r in sorted(rxn.reagents, key=lambda x: (x.molecule.label or "", x.molecule.name or "", x.amount or ""))
        ],
        "products": [
            {
                "smiles": p.molecule.smiles,
                "yield_value": p.yield_value,
                "yield_str": p.yield_str,
                "stereochemistry": p.stereochemistry,
            }
            for p in sorted(rxn.products, key=lambda x: (x.molecule.smiles or "", x.molecule.label or ""))
        ],
        "stereo": list(rxn.stereo or []),
    }

    return payload


def compute_reaction_signature_strict(rxn: NormalizedReaction) -> Optional[str]:
    """计算严格的反应签名（仅使用 SMILES）
    
    只有当所有反应物和产物都有 SMILES 时才返回签名
    """
    if not rxn.is_complete:
        return None
    
    # 排序的反应物 SMILES
    reactant_smiles = sorted([r.molecule.smiles for r in rxn.reactants if r.molecule.smiles])
    if len(reactant_smiles) != len(rxn.reactants):
        return None
    
    # 排序的产物 SMILES
    product_smiles = sorted([p.molecule.smiles for p in rxn.products if p.molecule.smiles])
    if len(product_smiles) != len(rxn.products):
        return None
    
    signature = f"R[{','.join(reactant_smiles)}]|P[{','.join(product_smiles)}]"
    return hashlib.md5(signature.encode()).hexdigest()


def merge_reactions(
    reactions: List[NormalizedReaction],
) -> NormalizedReaction:
    """合并多个相同的反应记录
    
    策略：
    1. 选择信息最完整的作为基础
    2. 合并所有来源信息
    3. 保留最高的产率值
    4. 合并警告信息
    """
    if not reactions:
        raise ValueError("Cannot merge empty reaction list")
    
    if len(reactions) == 1:
        return reactions[0]
    
    # 按完整度和信息量排序，选择最佳基础
    def score_reaction(r: NormalizedReaction) -> Tuple[int, int, int]:
        completeness = 1 if r.is_complete else 0
        smiles_count = sum(1 for x in r.reactants if x.molecule.smiles) + \
                       sum(1 for x in r.products if x.molecule.smiles)
        info_count = len(r.reagents) + len(r.catalysts) + \
                     (1 if r.conditions.temperature_celsius else 0) + \
                     (1 if r.conditions.time_hours else 0)
        return (completeness, smiles_count, info_count)
    
    sorted_reactions = sorted(reactions, key=score_reaction, reverse=True)
    base = sorted_reactions[0].model_copy(deep=True)
    
    # 收集所有来源
    all_sources: List[Dict[str, Any]] = []
    all_warnings: Set[str] = set()
    max_yield: Optional[float] = None
    
    for rxn in reactions:
        source_info = {
            "source_image": rxn.source_image,
            "source_type": rxn.source_type,
            "page_idx": rxn.page_idx,
            "entry_idx": rxn.entry_idx,
            "step_idx": rxn.step_idx,
        }
        # 去重
        if source_info not in all_sources:
            all_sources.append(source_info)
        
        # 收集警告
        all_warnings.update(rxn.warnings)
        
        # 追踪最高产率
        for p in rxn.products:
            if p.yield_value is not None:
                if max_yield is None or p.yield_value > max_yield:
                    max_yield = p.yield_value
    
    # 更新基础反应
    base.warnings = list(all_warnings)
    if len(all_sources) > 1:
        base.warnings.append(f"merged_from_{len(all_sources)}_sources")
    
    # 如果基础反应的产率为空但有其他来源的产率，填充
    if max_yield is not None:
        for p in base.products:
            if p.yield_value is None:
                p.yield_value = max_yield
    
    return base


class ReactionDeduplicator:
    """反应去重器"""
    
    def __init__(self, strict_mode: bool = False):
        """
        Args:
            strict_mode: 严格模式下只使用 SMILES 去重，
                        非严格模式下也使用标签去重
        """
        self.strict_mode = strict_mode
        self.stats = DeduplicationStats()
    
    def deduplicate(
        self,
        reactions: List[NormalizedReaction],
    ) -> List[NormalizedReaction]:
        """去重反应列表
        
        Args:
            reactions: 输入反应列表
            
        Returns:
            去重后的反应列表
        """
        self.stats = DeduplicationStats(total_input=len(reactions))
        
        if not reactions:
            return []
        
        # 按签名分组
        groups: Dict[str, List[NormalizedReaction]] = defaultdict(list)
        no_signature: List[NormalizedReaction] = []
        
        for rxn in reactions:
            if self.strict_mode:
                sig = compute_reaction_signature_strict(rxn)
            else:
                sig = compute_reaction_signature(rxn)
            
            if sig:
                groups[sig].append(rxn)
            else:
                # 无法计算签名的保留
                no_signature.append(rxn)
        
        # 合并每个组
        results: List[NormalizedReaction] = []
        
        for sig, group in groups.items():
            if len(group) == 1:
                results.append(group[0])
            else:
                merged = merge_reactions(group)
                results.append(merged)
                self.stats.duplicates_merged += len(group) - 1
                self.stats.merge_groups += 1
        
        # 添加无签名的反应
        results.extend(no_signature)
        
        self.stats.unique_reactions = len(results)
        
        return results
    
    def deduplicate_groups(
        self,
        groups: List[NormalizedReactionGroup],
    ) -> List[NormalizedReactionGroup]:
        """去重多个反应组
        
        策略：
        1. 组内去重
        2. 跨组去重（可选）
        """
        results = []
        
        for group in groups:
            deduped_reactions = self.deduplicate(group.reactions)
            new_group = group.model_copy(deep=True)
            new_group.reactions = deduped_reactions
            new_group.total_count = len(deduped_reactions)
            new_group.complete_count = sum(1 for r in deduped_reactions if r.is_complete)
            results.append(new_group)
        
        return results


# ============================================================================
# 便捷函数
# ============================================================================

def deduplicate_reactions(
    reactions: List[NormalizedReaction],
    strict: bool = False,
) -> Tuple[List[NormalizedReaction], DeduplicationStats]:
    """便捷函数：去重反应列表
    
    Args:
        reactions: 输入反应列表
        strict: 是否使用严格模式
        
    Returns:
        (去重后的列表, 统计信息)
    """
    deduplicator = ReactionDeduplicator(strict_mode=strict)
    results = deduplicator.deduplicate(reactions)
    return results, deduplicator.stats


def find_duplicate_groups(
    reactions: List[NormalizedReaction],
) -> List[List[NormalizedReaction]]:
    """查找重复的反应组（不合并，仅返回分组）
    
    用于人工审核重复情况
    """
    groups: Dict[str, List[NormalizedReaction]] = defaultdict(list)
    
    for rxn in reactions:
        sig = compute_reaction_signature(rxn)
        groups[sig].append(rxn)
    
    # 只返回有重复的组
    return [group for group in groups.values() if len(group) > 1]
