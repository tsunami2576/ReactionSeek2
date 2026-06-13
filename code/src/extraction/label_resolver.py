"""Label → SMILES 解析器模块

负责将反应中的分子标签 (如 '1a', '3ag') 解析为 SMILES 字符串。

解析来源优先级：
1. 分子库中的显式标签映射 (molecules 表的 occurrences.label)
2. 分子库中的名称匹配 (molecules 表的 name 字段)
3. 基于页面上下文的模糊匹配
4. 标记为未解析，留待人工补充
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .schema import ResolvedMolecule
from src.shared.utils import name_to_smiles_via_cactus


@dataclass
class LabelResolverStats:
    """解析统计"""
    total_labels: int = 0
    resolved_by_label: int = 0
    resolved_by_name: int = 0
    resolved_by_context: int = 0
    unresolved: int = 0
    

@dataclass
class MoleculeRecord:
    """分子记录（从数据库或 JSONL 加载）"""
    molecule_id: str
    smiles: str
    name: Optional[str] = None
    labels: List[str] = field(default_factory=list)  # 所有已知标签
    page_indices: List[int] = field(default_factory=list)  # 出现的页面
    image_ids: List[str] = field(default_factory=list)  # 关联的图像


class LabelResolver:
    """标签解析器
    
    使用方法:
    1. 初始化并加载分子数据: resolver = LabelResolver(); resolver.load_molecules(...)
    2. 设置页面上下文: resolver.set_context(page_idx=3, image_id="xxx")
    3. 解析标签: result = resolver.resolve("3a")
    """
    
    def __init__(self):
        # 标签 -> 分子记录 (精确匹配)
        self._label_map: Dict[str, List[MoleculeRecord]] = {}
        # 名称 -> 分子记录 (精确匹配)
        self._name_map: Dict[str, MoleculeRecord] = {}
        # 所有分子记录
        self._all_molecules: List[MoleculeRecord] = []
        self._name_smiles_cache: Dict[str, Optional[str]] = {}
        self._enable_external_name_resolve = os.getenv("ENABLE_EXTERNAL_NAME_RESOLVE", "false").lower() == "true"
        # 当前上下文
        self._current_page_idx: Optional[int] = None
        self._current_image_id: Optional[str] = None
        # 统计
        self.stats = LabelResolverStats()
    
    def load_molecules(self, molecules: List[Dict[str, Any]]) -> None:
        """加载分子数据
        
        Args:
            molecules: 分子记录列表，每条包含:
                - molecule_id: 分子 ID
                - smiles / canonical_smiles: SMILES
                - name / names: 化学名称
                - occurrences / source: 来源信息列表
        """
        self._label_map.clear()
        self._name_map.clear()
        self._all_molecules.clear()
        
        for mol in molecules:
            mol_id = mol.get("molecule_id") or mol.get("id") or ""
            smiles = mol.get("canonical_smiles") or mol.get("smiles") or ""
            if not smiles:
                continue
            
            # 提取名称
            names = mol.get("names") or []
            if isinstance(mol.get("name"), str) and mol.get("name"):
                names = [mol.get("name")] + names
            
            # 提取标签和来源信息
            labels: List[str] = []
            page_indices: List[int] = []
            image_ids: List[str] = []
            
            occurrences = mol.get("occurrences") or mol.get("source") or []
            if isinstance(occurrences, list):
                for occ in occurrences:
                    if not isinstance(occ, dict):
                        continue
                    # 尝试多个可能的标签字段
                    for lbl_key in ("label", "mol_label", "structure_label", "compound_label"):
                        lbl = occ.get(lbl_key)
                        if isinstance(lbl, str) and lbl.strip():
                            labels.append(lbl.strip())
                    # 页面索引
                    pidx = occ.get("page_idx")
                    if pidx is not None:
                        page_indices.append(int(pidx))
                    # 图像 ID
                    img_id = occ.get("image_id") or occ.get("parent_image")
                    if isinstance(img_id, str) and img_id:
                        image_ids.append(img_id)
            
            record = MoleculeRecord(
                molecule_id=mol_id,
                smiles=smiles,
                name=names[0] if names else None,
                labels=list(set(labels)),  # 去重
                page_indices=list(set(page_indices)),
                image_ids=list(set(image_ids)),
            )
            self._all_molecules.append(record)
            
            # 建立索引
            for lbl in record.labels:
                lbl_lower = lbl.lower()
                self._label_map.setdefault(lbl_lower, []).append(record)
            
            for name in names:
                name_lower = name.lower().strip()
                if name_lower and name_lower not in self._name_map:
                    self._name_map[name_lower] = record
    
    def set_context(
        self, 
        page_idx: Optional[int] = None, 
        image_id: Optional[str] = None
    ) -> None:
        """设置当前上下文，用于上下文相关的解析"""
        self._current_page_idx = page_idx
        self._current_image_id = image_id
    
    def resolve(self, label: str) -> ResolvedMolecule:
        """解析单个标签
        
        Args:
            label: 分子标签 (如 '1a', '3ag', 'benzaldehyde')
            
        Returns:
            ResolvedMolecule 对象，smiles 可能为 None
        """
        self.stats.total_labels += 1
        label_clean = label.strip()
        label_lower = label_clean.lower()
        
        # 1. 精确标签匹配
        if label_lower in self._label_map:
            rec = self._pick_best_record_by_context(self._label_map[label_lower])
            self.stats.resolved_by_label += 1
            return ResolvedMolecule(
                label=label_clean,
                smiles=rec.smiles,
                name=rec.name,
                molecule_id=rec.molecule_id,
                confidence=1.0,
            )
        
        # 2. 名称匹配
        if label_lower in self._name_map:
            rec = self._name_map[label_lower]
            self.stats.resolved_by_name += 1
            return ResolvedMolecule(
                label=label_clean,
                smiles=rec.smiles,
                name=rec.name,
                molecule_id=rec.molecule_id,
                confidence=0.9,
            )
        
        # 3. 上下文匹配 (同页面/同图像的分子)
        if self._current_page_idx is not None or self._current_image_id is not None:
            context_match = self._resolve_by_context(label_clean)
            if context_match:
                self.stats.resolved_by_context += 1
                return context_match

        # 4. External name resolver fallback (best-effort)
        if self._enable_external_name_resolve and self._looks_like_concrete_name(label_clean):
            ext_smiles = self._resolve_name_via_external(label_clean)
            if ext_smiles:
                self.stats.resolved_by_name += 1
                return ResolvedMolecule(
                    label=label_clean,
                    smiles=ext_smiles,
                    name=label_clean,
                    molecule_id=None,
                    confidence=0.35,
                )
        
        # 5. 未解析
        self.stats.unresolved += 1
        return ResolvedMolecule(
            label=label_clean,
            smiles=None,
            name=None,
            molecule_id=None,
            confidence=0.0,
        )

    def _resolve_name_via_external(self, label: str) -> Optional[str]:
        key = label.lower().strip()
        if key in self._name_smiles_cache:
            return self._name_smiles_cache[key]
        smiles = name_to_smiles_via_cactus(label, timeout=4.0)
        self._name_smiles_cache[key] = smiles
        return smiles

    def _looks_like_concrete_name(self, label: str) -> bool:
        s = label.strip()
        if not s or len(s) > 120:
            return False
        # Reject common generic placeholders from paper schemes.
        bad_patterns = [
            r"\bAr\b",
            r"\bR\d*\b",
            r"\bX\b",
            r"\(hetero\)",
            r"\bsubstrate\b",
            r"\bproduct\b",
            r"\bor\b",
        ]
        lowered = s.lower()
        if any(re.search(p, lowered, flags=re.IGNORECASE) for p in bad_patterns):
            return False
        # Must contain alphabetic chars and avoid pure IDs like 1a/3ag.
        if not re.search(r"[a-zA-Z]", s):
            return False
        if parse_label_pattern(s) is not None:
            return False
        return True
    
    def _resolve_by_context(self, label: str) -> Optional[ResolvedMolecule]:
        """基于上下文的模糊匹配
        
        策略:
        1. 查找同页面/同图像的分子
        2. 如果只有一个分子，且标签模式匹配，则关联
        """
        # 查找上下文相关的分子
        candidates: List[MoleculeRecord] = []
        
        for rec in self._all_molecules:
            in_context = False
            if self._current_page_idx is not None and self._current_page_idx in rec.page_indices:
                in_context = True
            if self._current_image_id is not None and self._current_image_id in rec.image_ids:
                in_context = True
            if in_context:
                candidates.append(rec)
        
        if not candidates:
            return None
        
        # 如果只有一个候选且没有标签，可能就是它
        if len(candidates) == 1 and not candidates[0].labels:
            rec = candidates[0]
            return ResolvedMolecule(
                label=label,
                smiles=rec.smiles,
                name=rec.name,
                molecule_id=rec.molecule_id,
                confidence=0.5,  # 低置信度
            )
        
        # TODO: 更复杂的匹配逻辑
        return None

    def _pick_best_record_by_context(self, candidates: List[MoleculeRecord]) -> MoleculeRecord:
        if len(candidates) == 1:
            return candidates[0]

        page_hits = []
        if self._current_page_idx is not None:
            page_hits = [r for r in candidates if self._current_page_idx in r.page_indices]

        image_hits = []
        if self._current_image_id is not None:
            image_hits = [r for r in candidates if self._current_image_id in r.image_ids]

        if page_hits and image_hits:
            image_ids = {id(r) for r in image_hits}
            both_hits = [r for r in page_hits if id(r) in image_ids]
            if both_hits:
                return both_hits[0]

        if image_hits:
            return image_hits[0]
        if page_hits:
            return page_hits[0]
        return candidates[0]
    
    def resolve_batch(self, labels: List[str]) -> Dict[str, ResolvedMolecule]:
        """批量解析标签"""
        return {lbl: self.resolve(lbl) for lbl in labels}
    
    def get_unresolved_labels(self) -> Set[str]:
        """获取所有未解析的标签（需要先调用 resolve）"""
        # 这里只是返回统计，实际未解析标签需要调用方记录
        return set()


# ============================================================================
# 标签模式分析工具
# ============================================================================

# 常见标签模式的正则表达式
LABEL_PATTERNS = {
    # 数字+字母: 1a, 2b, 3ag
    "number_letter": re.compile(r"^(\d+)([a-z]+)$", re.IGNORECASE),
    # 纯数字: 1, 2, 3
    "number_only": re.compile(r"^(\d+)$"),
    # R基团: R1, R2
    "r_group": re.compile(r"^R(\d+)$", re.IGNORECASE),
    # 带撇号: 3a', 3a''
    "with_prime": re.compile(r"^(\d+[a-z]*)('*)$", re.IGNORECASE),
}


def parse_label_pattern(label: str) -> Optional[Dict[str, Any]]:
    """解析标签模式
    
    Returns:
        {
            "pattern": "number_letter",
            "number": 3,
            "suffix": "ag",
            "suffix_parts": ["a", "g"]  # 对于多字母后缀
        }
    """
    label = label.strip()
    
    # 数字+字母模式
    m = LABEL_PATTERNS["number_letter"].match(label)
    if m:
        num_str, suffix = m.groups()
        return {
            "pattern": "number_letter",
            "number": int(num_str),
            "suffix": suffix.lower(),
            "suffix_parts": list(suffix.lower()),
        }
    
    # 纯数字模式
    m = LABEL_PATTERNS["number_only"].match(label)
    if m:
        return {
            "pattern": "number_only",
            "number": int(m.group(1)),
            "suffix": None,
            "suffix_parts": [],
        }
    
    # R基团模式
    m = LABEL_PATTERNS["r_group"].match(label)
    if m:
        return {
            "pattern": "r_group",
            "number": int(m.group(1)),
            "suffix": None,
            "suffix_parts": [],
        }
    
    return None


def infer_reactant_labels_from_product(
    product_label: str,
    template_reactant_labels: List[str],
) -> Optional[List[str]]:
    """从产物标签推断反应物标签
    
    基于常见的命名规律:
    - 产物 3a 通常来自 1a (单一变体)
    - 产物 3ag 通常来自 1a + 2g (双变体组合)
    
    Args:
        product_label: 产物标签 (如 "3ag")
        template_reactant_labels: 模板中的反应物标签 (如 ["1", "2"])
        
    Returns:
        推断的反应物标签列表，如 ["1a", "2g"]
    """
    prod_parsed = parse_label_pattern(product_label)
    if not prod_parsed:
        return None
    
    if prod_parsed["pattern"] != "number_letter":
        return None
    
    suffix_parts = prod_parsed["suffix_parts"]
    if not suffix_parts:
        return None
    
    # 解析模板反应物标签
    template_nums = []
    for lbl in template_reactant_labels:
        parsed = parse_label_pattern(lbl)
        if parsed and parsed["number"] is not None:
            template_nums.append((lbl, parsed["number"]))
    
    if not template_nums:
        return None
    
    # 策略1: 单字母后缀 -> 匹配第一个反应物
    if len(suffix_parts) == 1:
        if len(template_nums) >= 1:
            first_num = template_nums[0][1]
            return [f"{first_num}{suffix_parts[0]}"]
    
    # 策略2: 双字母后缀 -> 匹配两个反应物
    if len(suffix_parts) == 2 and len(template_nums) >= 2:
        first_num = template_nums[0][1]
        second_num = template_nums[1][1]
        return [f"{first_num}{suffix_parts[0]}", f"{second_num}{suffix_parts[1]}"]
    
    # 策略3: 多字母后缀 -> 尝试分配给多个反应物
    if len(suffix_parts) >= 2 and len(template_nums) >= 2:
        # 假设前半分配给第一个反应物，后半分配给第二个
        mid = len(suffix_parts) // 2
        first_suffix = "".join(suffix_parts[:mid]) or suffix_parts[0]
        second_suffix = "".join(suffix_parts[mid:])
        first_num = template_nums[0][1]
        second_num = template_nums[1][1]
        return [f"{first_num}{first_suffix}", f"{second_num}{second_suffix}"]
    
    return None


def infer_product_label_from_reactants(
    reactant_labels: List[str],
    template_product_label: str,
) -> Optional[str]:
    """从反应物标签推断产物标签
    
    Args:
        reactant_labels: 反应物标签列表 (如 ["1a", "2g"])
        template_product_label: 模板产物标签 (如 "3")
        
    Returns:
        推断的产物标签，如 "3ag"
    """
    prod_parsed = parse_label_pattern(template_product_label)
    if not prod_parsed:
        return None
    
    base_num = prod_parsed["number"]
    if base_num is None:
        return None
    
    # 收集所有反应物的后缀
    suffixes = []
    for lbl in reactant_labels:
        parsed = parse_label_pattern(lbl)
        if parsed and parsed["suffix"]:
            suffixes.append(parsed["suffix"])
    
    if not suffixes:
        return None
    
    # 组合后缀
    combined_suffix = "".join(suffixes)
    return f"{base_num}{combined_suffix}"
