"""底物拓展变体推理算法

负责从 SubstrateScopeIntermediate 推理完整的反应信息。

核心挑战：
1. 模式A (产物变体型): 给出产物 3a, 3b... 需要推理底物 1a+2?, 1b+2?
2. 模式B (底物变体型): 给出底物 1a, 1b... 需要推理产物 3a, 3b?
3. 模式C (混合变体型): 同时给出两者，需要建立对应关系

标签命名规律：
- 单字母后缀: 3a, 3b, 3c → 通常单一底物变化
- 双字母后缀: 3ag, 3bh → 通常两个底物同时变化 (1a+2g, 1b+2h)
- 多字母后缀: 3aab → 更复杂的组合模式
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.prompts.task_labels import SUBSTRATE_SCOPE
from src.extraction.smiles_sanitizer import sanitize_smiles
from src.extraction.stereo_utils import collect_reaction_stereo, split_yield_and_stereo

from .label_resolver import (
    LabelResolver,
    parse_label_pattern,
    infer_reactant_labels_from_product,
    infer_product_label_from_reactants,
)
from .schema import (
    Reaction,
    Reactant,
    Product,
    ScopeEntry,
    ScopeVariant,
    SubstrateScopeIntermediate,
    NormalizedReaction,
    NormalizedReactant,
    NormalizedProduct,
    NormalizedConditions,
    ResolvedMolecule,
)


@dataclass
class VariantInferenceResult:
    """变体推理结果"""
    # 推理出的反应物标签
    inferred_reactant_labels: List[str] = field(default_factory=list)
    # 推理出的产物标签
    inferred_product_labels: List[str] = field(default_factory=list)
    # 推理方法
    inference_method: str = "none"
    # 置信度 (0-1)
    confidence: float = 0.0
    # 警告信息
    warnings: List[str] = field(default_factory=list)


@dataclass
class ScopeExpansionStats:
    """底物拓展展开统计"""
    total_entries: int = 0
    successfully_inferred: int = 0
    partially_inferred: int = 0
    failed_inference: int = 0
    warnings: List[str] = field(default_factory=list)


def _extract_base_number(label: Optional[str]) -> Optional[str]:
    """提取标签的数字基础部分: '2a' → '2', '3ag' → '3', '1aa' → '1'.

    Returns None for unparseable labels or None input.
    """
    if not label:
        return None
    m = re.match(r"(\d+)", label.strip())
    return m.group(1) if m else None


def _has_repeated_placeholder_ids(smiles: Optional[str]) -> bool:
    if not smiles:
        return False
    placeholder_ids = re.findall(r"\[\*:(\d+)\]", smiles)
    return len(placeholder_ids) != len(set(placeholder_ids))


class SubstrateScopeExpander:
    """底物拓展展开器
    
    将 SubstrateScopeIntermediate 展开为完整的 NormalizedReaction 列表
    """
    
    def __init__(self, label_resolver: Optional[LabelResolver] = None):
        self.resolver = label_resolver or LabelResolver()
        self.stats = ScopeExpansionStats()
    
    def expand(
        self,
        intermediate: SubstrateScopeIntermediate | Dict[str, Any],
        source_image: Optional[str] = None,
        page_idx: Optional[int] = None,
        source_reaction_id: Optional[str] = None,
    ) -> List[NormalizedReaction]:
        """展开底物拓展中间表示为标准化反应列表
        
        Args:
            intermediate: VLM 提取的中间表示（可以是 dict 或 Pydantic 模型）
            source_image: 来源图像 ID/路径
            page_idx: 页面索引
            source_reaction_id: 来源反应 ID
            
        Returns:
            标准化反应列表
        """
        # 如果是 dict，转换为 Pydantic 模型
        if isinstance(intermediate, dict):
            intermediate = SubstrateScopeIntermediate.model_validate(intermediate)
        
        self.stats = ScopeExpansionStats(total_entries=len(intermediate.entries))
        self._source_reaction_id = source_reaction_id  # Store for use in _expand_single_entry
        
        # 设置解析器上下文
        if page_idx is not None or source_image is not None:
            self.resolver.set_context(page_idx=page_idx, image_id=source_image)
        
        # 分析模板
        template = intermediate.template
        template_info = self._analyze_template(template)
        
        # 构建标签提示映射
        label_hints = self._build_label_hints_map(intermediate.label_hints)
        
        results: List[NormalizedReaction] = []
        
        for entry_idx, entry in enumerate(intermediate.entries):
            rxn = self._expand_single_entry(
                entry=entry,
                template=template,
                template_info=template_info,
                scope_mode=intermediate.scope_mode,
                label_hints=label_hints,
                entry_idx=entry_idx,
                source_image=source_image,
                page_idx=page_idx,
            )
            if rxn:
                results.append(rxn)
        
        return results
    
    def _analyze_template(self, template: Reaction) -> Dict[str, Any]:
        """分析反应模板，提取结构信息"""
        info = {
            "reactant_labels": [r.label for r in template.reactants],
            "product_labels": [p.label for p in template.products],
            "num_reactants": len(template.reactants),
            "num_products": len(template.products),
        }
        
        # 解析标签模式
        reactant_patterns = []
        for lbl in info["reactant_labels"]:
            parsed = parse_label_pattern(lbl)
            reactant_patterns.append(parsed)
        info["reactant_patterns"] = reactant_patterns
        
        product_patterns = []
        for lbl in info["product_labels"]:
            parsed = parse_label_pattern(lbl)
            product_patterns.append(parsed)
        info["product_patterns"] = product_patterns
        
        return info
    
    def _build_label_hints_map(self, hints: List[Any]) -> Dict[str, str]:
        """构建标签提示映射，支持 List[str] 格式 'key=value' 和旧 KeyValuePair 格式"""
        hint_map = {}
        for h in hints:
            if isinstance(h, str):
                # New format: "3ag=from 1a+2g"
                if '=' in h:
                    k, _, v = h.partition('=')
                    k = k.strip()
                    if k:
                        hint_map[k.lower()] = v.strip()
            elif hasattr(h, "key") and hasattr(h, "value"):
                # Legacy KeyValuePair object
                hint_map[h.key.lower()] = h.value
            elif isinstance(h, dict):
                k = h.get("key", "")
                v = h.get("value", "")
                if k:
                    hint_map[k.lower()] = v
        return hint_map
    
    def _expand_single_entry(
        self,
        entry: ScopeEntry,
        template: Reaction,
        template_info: Dict[str, Any],
        scope_mode: str,
        label_hints: Dict[str, str],
        entry_idx: int,
        source_image: Optional[str],
        page_idx: Optional[int],
    ) -> Optional[NormalizedReaction]:
        """展开单个条目为标准化反应"""
        warnings: List[str] = []
        
        # 根据模式推理变体
        inference = self._infer_variants(
            entry=entry,
            template_info=template_info,
            scope_mode=scope_mode,
            label_hints=label_hints,
        )
        warnings.extend(inference.warnings)
        
        # 更新统计
        if inference.confidence >= 0.8:
            self.stats.successfully_inferred += 1
        elif inference.confidence >= 0.5:
            self.stats.partially_inferred += 1
        else:
            self.stats.failed_inference += 1

        back_inferred_reactant_smiles: Optional[List[str]] = None
        for pv in entry.product_variants or []:
            back_inferred_reactant_smiles = self._back_infer_reactant_smiles(template, pv.smiles)
            if back_inferred_reactant_smiles:
                break
        
        # 构建标准化反应物
        reactants: List[NormalizedReactant] = []
        template_amounts_by_base: Dict[str, str] = {}
        for tmpl_r in template.reactants:
            base = _extract_base_number(tmpl_r.label)
            amount = tmpl_r.amount if hasattr(tmpl_r, "amount") else None
            if base and amount:
                template_amounts_by_base[base] = amount

        def _template_amount_for_label(label: Optional[str]) -> Optional[str]:
            base = _extract_base_number(label)
            if not base:
                return None
            return template_amounts_by_base.get(base)

        if entry.reactant_variants:
            # 优先使用 step2 直接产出的 smiles
            for idx, rv in enumerate(entry.reactant_variants):
                smi = sanitize_smiles(rv.smiles) if rv.smiles else None
                if not smi and back_inferred_reactant_smiles and idx < len(back_inferred_reactant_smiles):
                    smi = back_inferred_reactant_smiles[idx]
                resolved = (
                    ResolvedMolecule(label=rv.label, smiles=smi, confidence=1.0)
                    if smi
                    else self.resolver.resolve(rv.label)
                )
                reactants.append(NormalizedReactant(
                    molecule=resolved,
                    amount=_template_amount_for_label(rv.label),
                    role="reactant",
                ))
            # ---- 补充模板中的固定反应物 ----
            # 如果 entry 只提供了部分变体反应物，模板中未被变体覆盖的"固定"反应物
            # (如丁二烯、固定底物 2a 等) 也需要加入
            variant_bases = {_extract_base_number(rv.label) for rv in entry.reactant_variants if rv.label}
            for tmpl_idx, tmpl_r in enumerate(template.reactants):
                tmpl_base = _extract_base_number(tmpl_r.label)
                if tmpl_base and tmpl_base not in variant_bases:
                    smi = None
                    if back_inferred_reactant_smiles and tmpl_idx < len(back_inferred_reactant_smiles):
                        smi = back_inferred_reactant_smiles[tmpl_idx]
                    if not smi:
                        smi = sanitize_smiles(tmpl_r.smiles) if tmpl_r.smiles else None
                    resolved = (
                        ResolvedMolecule(label=tmpl_r.label, smiles=smi, confidence=1.0)
                        if smi
                        else self.resolver.resolve(tmpl_r.label)
                    )
                    reactants.append(NormalizedReactant(
                        molecule=resolved,
                        amount=tmpl_r.amount if hasattr(tmpl_r, "amount") else None,
                        role="reactant",
                    ))
        elif inference.inferred_reactant_labels:
            # 构建模板反应物的 base_number→SMILES 映射，用于 fallback
            _tmpl_smiles_by_base: Dict[str, str] = {}
            for tmpl_r in template.reactants:
                b = _extract_base_number(tmpl_r.label)
                if b and tmpl_r.smiles:
                    _tmpl_smiles_by_base[b] = tmpl_r.smiles
            for idx, lbl in enumerate(inference.inferred_reactant_labels):
                resolved = self.resolver.resolve(lbl)
                inferred_smi = None
                if back_inferred_reactant_smiles and idx < len(back_inferred_reactant_smiles):
                    inferred_smi = back_inferred_reactant_smiles[idx]
                if inferred_smi:
                    resolved = ResolvedMolecule(
                        label=lbl,
                        smiles=inferred_smi,
                        confidence=0.8,
                    )
                # 如果 resolver 解析不出 SMILES，尝试使用同 base_number 的模板 SMILES
                elif not resolved.smiles:
                    base = _extract_base_number(lbl)
                    tmpl_smi = _tmpl_smiles_by_base.get(base) if base else None
                    if tmpl_smi:
                        resolved = ResolvedMolecule(
                            label=lbl,
                            smiles=sanitize_smiles(tmpl_smi),
                            confidence=0.6,
                        )
                reactants.append(NormalizedReactant(
                    molecule=resolved,
                    amount=_template_amount_for_label(lbl),
                    role="reactant",
                ))
            # ---- 补充模板中未被推理覆盖的固定反应物 ----
            inferred_bases = {_extract_base_number(lbl) for lbl in inference.inferred_reactant_labels}
            for tmpl_idx, tmpl_r in enumerate(template.reactants):
                tmpl_base = _extract_base_number(tmpl_r.label)
                if tmpl_base and tmpl_base not in inferred_bases:
                    smi = None
                    if back_inferred_reactant_smiles and tmpl_idx < len(back_inferred_reactant_smiles):
                        smi = back_inferred_reactant_smiles[tmpl_idx]
                    if not smi:
                        smi = sanitize_smiles(tmpl_r.smiles) if tmpl_r.smiles else None
                    resolved = (
                        ResolvedMolecule(label=tmpl_r.label, smiles=smi, confidence=1.0)
                        if smi
                        else self.resolver.resolve(tmpl_r.label)
                    )
                    reactants.append(NormalizedReactant(
                        molecule=resolved,
                        amount=tmpl_r.amount if hasattr(tmpl_r, "amount") else None,
                        role="reactant",
                    ))
        else:
            # Fallback: 使用模板反应物 (优先使用模板自带的 SMILES)
            if scope_mode == "product_variants":
                warnings.append(f"entry_{entry_idx}: using template reactant labels (no inference)")
            for tmpl_idx, tmpl_r in enumerate(template.reactants):
                smi = None
                if back_inferred_reactant_smiles and tmpl_idx < len(back_inferred_reactant_smiles):
                    smi = back_inferred_reactant_smiles[tmpl_idx]
                if not smi:
                    smi = sanitize_smiles(tmpl_r.smiles) if tmpl_r.smiles else None
                resolved = (
                    ResolvedMolecule(label=tmpl_r.label, smiles=smi, confidence=1.0)
                    if smi
                    else self.resolver.resolve(tmpl_r.label)
                )
                reactants.append(NormalizedReactant(
                    molecule=resolved,
                    amount=tmpl_r.amount if hasattr(tmpl_r, "amount") else None,
                    role="reactant",
                ))
        
        # 构建标准化产物
        products: List[NormalizedProduct] = []
        
        if entry.product_variants:
            for pv in entry.product_variants:
                # 优先使用 step2 直接产出的 smiles (经 sanitize 处理)
                smi = sanitize_smiles(pv.smiles) if pv.smiles else None
                resolved = (
                    ResolvedMolecule(label=pv.label, smiles=smi, confidence=1.0)
                    if smi
                    else self.resolver.resolve(pv.label)
                )
                yield_text, stereo = split_yield_and_stereo(pv.yield_str, pv.stereo)
                yield_value, yield_str = self._parse_yield(yield_text)
                products.append(NormalizedProduct(
                    molecule=resolved,
                    yield_value=yield_value,
                    yield_str=yield_str,
                    stereochemistry=stereo,
                ))
        elif inference.inferred_product_labels:
            for lbl in inference.inferred_product_labels:
                resolved = self.resolver.resolve(lbl)
                products.append(NormalizedProduct(
                    molecule=resolved,
                    yield_value=None,
                    yield_str=None,
                    stereochemistry=None,
                ))
        else:
            for lbl in template_info["product_labels"]:
                resolved = self.resolver.resolve(lbl)
                products.append(NormalizedProduct(
                    molecule=resolved,
                    yield_value=None,
                    yield_str=None,
                    stereochemistry=None,
                ))
        
        # 构建反应条件
        conditions = self._build_conditions(template, entry.conditions_override)
        
        # 构建试剂和催化剂
        reagents = self._build_reagents(template)
        catalysts = self._build_catalysts(template)
        
        # 检查完整性
        is_complete = all(r.molecule.smiles for r in reactants) and all(p.molecule.smiles for p in products)
        
        if not is_complete:
            unresolved = []
            for r in reactants:
                if not r.molecule.smiles:
                    unresolved.append(r.molecule.label)
            for p in products:
                if not p.molecule.smiles:
                    unresolved.append(p.molecule.label)
            warnings.append(f"unresolved_labels: {', '.join(unresolved)}")
        
        # 生成唯一反应 ID (包含 source_reaction_id 前缀)
        src_prefix = ""
        src_reaction_id = getattr(self, '_source_reaction_id', None)
        if src_reaction_id:
            src_prefix = src_reaction_id[:8] + "-"
        reaction_id = f"rxn-{src_prefix}scope-{entry_idx:04d}"
        
        return NormalizedReaction(
            reaction_id=reaction_id,
            source_reaction_id=getattr(self, '_source_reaction_id', None),
            reactants=reactants,
            products=products,
            reagents=reagents,
            catalysts=catalysts,
            conditions=conditions,
            stereo=collect_reaction_stereo(product.stereochemistry for product in products),
            reaction_smiles=None,  # 后续生成
            source_image=source_image,
            source_type=SUBSTRATE_SCOPE,
            page_idx=page_idx,
            entry_idx=entry_idx,
            is_complete=is_complete,
            warnings=warnings,
        )
    
    def _infer_variants(
        self,
        entry: ScopeEntry,
        template_info: Dict[str, Any],
        scope_mode: str,
        label_hints: Dict[str, str],
    ) -> VariantInferenceResult:
        """推理变体标签"""
        result = VariantInferenceResult()
        
        # 模式A: 产物变体型 → 从产物推理反应物
        if scope_mode == "product_variants" and entry.product_variants:
            collected: List[str] = []
            inferred_from_hint = False
            seen: set[str] = set()

            for pv in entry.product_variants:
                product_label = (pv.label or "").strip()
                if not product_label:
                    continue

                # 1. 先检查标签提示
                hint = label_hints.get(product_label.lower())
                if hint:
                    inferred = self._parse_hint(hint, template_info)
                    if inferred:
                        inferred_from_hint = True
                        for lbl in inferred:
                            low = lbl.lower()
                            if low not in seen:
                                seen.add(low)
                                collected.append(lbl)
                        continue

                # 2. 基于命名规律推理
                inferred = infer_reactant_labels_from_product(
                    product_label,
                    template_info["reactant_labels"],
                )
                if inferred:
                    for lbl in inferred:
                        low = lbl.lower()
                        if low not in seen:
                            seen.add(low)
                            collected.append(lbl)
                else:
                    result.warnings.append(f"cannot infer reactants for product {product_label}")

            if collected:
                result.inferred_reactant_labels = collected
                result.inference_method = "label_hint" if inferred_from_hint else "naming_convention"
                result.confidence = 0.9 if inferred_from_hint else 0.7
                return result
        
        # 模式B: 底物变体型 → 从反应物推理产物
        elif scope_mode == "reactant_variants" and entry.reactant_variants:
            reactant_labels = [rv.label for rv in entry.reactant_variants]
            
            if reactant_labels and template_info["product_labels"]:
                template_product = template_info["product_labels"][0]
                inferred = infer_product_label_from_reactants(reactant_labels, template_product)
                
                if inferred:
                    result.inferred_product_labels = [inferred]
                    result.inference_method = "naming_convention"
                    result.confidence = 0.7
                    return result
                
                result.warnings.append(f"cannot infer product for reactants {reactant_labels}")
        
        # 模式C: 混合变体型 → 无需推理
        elif scope_mode == "both_variants":
            result.inference_method = "explicit"
            result.confidence = 1.0
            return result
        
        result.inference_method = "none"
        result.confidence = 0.0
        return result
    
    def _parse_hint(self, hint: str, template_info: Dict[str, Any]) -> Optional[List[str]]:
        """解析标签提示
        
        提示格式示例:
        - "from 1a + 2g"
        - "1a, 2g"
        - "1a+2g"
        """
        # 提取所有类似标签的模式
        pattern = r"\b(\d+[a-z]+)\b"
        matches = re.findall(pattern, hint, re.IGNORECASE)
        
        if matches:
            return [m.lower() for m in matches]
        return None

    def _back_infer_reactant_smiles(
        self,
        template: Reaction,
        product_smiles: Optional[str],
    ) -> Optional[List[str]]:
        if not product_smiles:
            return None

        reactant_templates = [sanitize_smiles(r.smiles) for r in template.reactants if getattr(r, "smiles", None)]
        product_templates = [sanitize_smiles(p.smiles) for p in template.products if getattr(p, "smiles", None)]
        if len(reactant_templates) != len(template.reactants) or not product_templates:
            return None

        if any(_has_repeated_placeholder_ids(smi) for smi in [*reactant_templates, *product_templates]):
            return None

        try:
            from rdkit import Chem
            from rdkit.Chem import rdChemReactions
        except Exception:
            return None

        product_mol = Chem.MolFromSmiles(product_smiles)
        if product_mol is None:
            return None

        reaction_smarts = f"{'.'.join(product_templates)}>>{'.'.join(reactant_templates)}"
        try:
            reaction = rdChemReactions.ReactionFromSmarts(reaction_smarts)
            outcomes = reaction.RunReactants((product_mol,))
        except Exception:
            return None

        if not outcomes:
            return None

        inferred_smiles: List[str] = []
        for mol in outcomes[0]:
            try:
                smi = Chem.MolToSmiles(mol, canonical=True)
            except Exception:
                return None
            clean = sanitize_smiles(smi)
            if not clean or "[*:" in clean:
                return None
            inferred_smiles.append(clean)

        if len(inferred_smiles) != len(template.reactants):
            return None
        return inferred_smiles
    
    def _parse_yield(self, yield_str: Optional[str]) -> Tuple[Optional[float], Optional[str]]:
        """解析产率字符串
        
        Returns:
            (数值产率 0-100, 原始字符串)
        """
        if not yield_str:
            return None, None
        
        yield_str = yield_str.strip()
        lower = yield_str.lower()
        
        special_values = {
            "trace": 1.0, "n.r.": 0.0, "nr": 0.0, "no reaction": 0.0,
            "n.d.": None, "nd": None, "-": None,
            "quant": 99.0, "quant.": 99.0, "quantitative": 99.0,
            "decomp": None, "complex mixture": None,
        }
        
        if lower in special_values:
            return special_values[lower], yield_str
        
        match = re.search(r"([<>]?\s*)?(\d+(?:\.\d+)?)", yield_str)
        if match:
            return float(match.group(2)), yield_str
        
        return None, yield_str
    
    def _build_conditions(
        self, 
        template: Reaction, 
        override: Optional[Any]
    ) -> NormalizedConditions:
        """构建标准化反应条件"""
        base = copy.deepcopy(template.conditions)
        if isinstance(base, list) and base:
            base = base[0]
        
        if not isinstance(base, dict) and hasattr(base, "model_dump"):
            base = base.model_dump()
        elif not isinstance(base, dict):
            base = {}
        
        # 应用覆盖
        if override:
            if hasattr(override, "model_dump"):
                override = override.model_dump()
            if isinstance(override, dict):
                for k, v in override.items():
                    if v in (None, "", []):
                        continue
                    if k == "other" and isinstance(v, list):
                        existing = base.get("other") if isinstance(base.get("other"), list) else []
                        base["other"] = [*existing, *[item for item in v if item not in existing]]
                        continue
                    base[k] = v
        
        # 解析温度
        temp_celsius, temp_str = self._parse_temperature(base.get("temperature"))
        
        # 解析时间
        time_hours, time_str = self._parse_time(base.get("time"))
        
        return NormalizedConditions(
            temperature_celsius=temp_celsius,
            temperature_str=temp_str,
            time_hours=time_hours,
            time_str=time_str,
            solvents=base.get("solvents", []),
            other=base.get("other", []),
        )
    
    def _parse_temperature(self, temp_str: Optional[str]) -> Tuple[Optional[float], Optional[str]]:
        """解析温度字符串"""
        if not temp_str:
            return None, None
        
        temp_str = temp_str.strip()
        
        # 特殊值
        if temp_str.lower() in ("rt", "room temperature", "r.t."):
            return 25.0, temp_str
        if temp_str.lower() in ("reflux", "rfx"):
            return None, temp_str  # 回流温度取决于溶剂
        
        # 提取数字
        match = re.search(r"(-?\d+(?:\.\d+)?)", temp_str)
        if match:
            value = float(match.group(1))
            return value, temp_str
        
        return None, temp_str
    
    def _parse_time(self, time_str: Optional[str]) -> Tuple[Optional[float], Optional[str]]:
        """解析时间字符串"""
        if not time_str:
            return None, None
        
        time_str = time_str.strip()
        lower = time_str.lower()
        
        if lower in ("overnight", "o/n"):
            return 12.0, time_str
        
        match = re.search(r"(\d+(?:\.\d+)?)\s*(h|hr|hrs|hours?|min|minutes?|d|days?)?", time_str, re.IGNORECASE)
        if match:
            value = float(match.group(1))
            unit = (match.group(2) or "h").lower()
            
            if unit.startswith("min"):
                value = value / 60
            elif unit.startswith("d"):
                value = value * 24
            
            return value, time_str
        
        return None, time_str
    
    def _build_reagents(self, template: Reaction) -> List[NormalizedReactant]:
        """从模板构建试剂列表"""
        reagents = []
        for r in template.reagents:
            name = r.name if hasattr(r, "name") else str(r)
            reagents.append(NormalizedReactant(
                molecule=ResolvedMolecule(
                    label=name,
                    smiles=None,  # 试剂通常不需要 SMILES
                    name=name,
                ),
                amount=r.amount if hasattr(r, "amount") else None,
                role="reagent",
            ))
        return reagents
    
    def _build_catalysts(self, template: Reaction) -> List[NormalizedReactant]:
        """从模板构建催化剂列表"""
        catalysts = []
        for c in template.catalysts:
            label = c.label if hasattr(c, "label") else str(c)
            name = c.name if hasattr(c, "name") else label
            if (not label) and name:
                label = name
            smiles = c.smiles if hasattr(c, "smiles") else None
            catalysts.append(NormalizedReactant(
                molecule=ResolvedMolecule(
                    label=label,
                    smiles=smiles,
                    name=name,
                ),
                amount=c.amount if hasattr(c, "amount") else None,
                role="catalyst",
            ))
        return catalysts


# ============================================================================
# 便捷函数
# ============================================================================

def expand_substrate_scope(
    intermediate_data: Dict[str, Any],
    molecules: List[Dict[str, Any]],
    source_image: Optional[str] = None,
    page_idx: Optional[int] = None,
) -> Tuple[List[NormalizedReaction], ScopeExpansionStats]:
    """便捷函数：展开底物拓展数据
    
    Args:
        intermediate_data: VLM 输出的中间数据 (dict)
        molecules: 分子库数据
        source_image: 来源图像
        page_idx: 页面索引
        
    Returns:
        (标准化反应列表, 展开统计)
    """
    # 解析中间数据
    intermediate = SubstrateScopeIntermediate.model_validate(intermediate_data)
    
    # 创建解析器并加载分子
    resolver = LabelResolver()
    resolver.load_molecules(molecules)
    
    # 展开
    expander = SubstrateScopeExpander(resolver)
    reactions = expander.expand(intermediate, source_image, page_idx)
    
    return reactions, expander.stats
