"""反应后处理模块

整合所有后处理逻辑，将 VLM 输出的中间表示转换为标准化反应数据。

主要功能：
1. 检测中间表示类型
2. 根据类型选择对应的展开器
3. 应用 Label → SMILES 映射
4. 生成反应 SMILES 字符串
5. 数据校验和质量标记
"""
from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

from src.prompts.task_labels import (
    ISOLATED_REACTIONS,
    SUBSTRATE_SCOPE,
    TOTAL_SYNTHESIS,
)

from .label_resolver import LabelResolver, ResolvedMolecule
from .scope_expander import SubstrateScopeExpander, expand_substrate_scope
from .smiles_sanitizer import sanitize_smiles
from .schema import (
    NormalizedReaction,
    NormalizedReactionGroup,
    NormalizedReactant,
    NormalizedProduct,
    NormalizedConditions,
)
from .stereo_utils import collect_reaction_stereo, split_yield_and_stereo

logger = logging.getLogger(__name__)


# ============================================================================
# 类型定义
# ============================================================================

IntermediateKind = Literal[
    "isolated_reactions",
    "total_synthesis",
    "substrate_scope",
    "optimization",
    "unknown",
]


@dataclass
class PostprocessStats:
    """后处理统计"""
    intermediate_kind: str = "unknown"
    total_reactions: int = 0
    complete_reactions: int = 0
    incomplete_reactions: int = 0
    total_labels: int = 0
    resolved_labels: int = 0
    unresolved_labels: int = 0
    warnings: List[str] = field(default_factory=list)


# ============================================================================
# 核心后处理类
# ============================================================================

class ReactionPostprocessor:
    """反应后处理器
    
    使用方法:
    ```python
    processor = ReactionPostprocessor()
    processor.load_molecules(molecules_data)
    
    result = processor.process(
        intermediate_data=vlm_output,
        source_image="image_id",
        source_type=SUBSTRATE_SCOPE,
        page_idx=3,
    )
    ```
    """
    
    def __init__(self):
        self.resolver = LabelResolver()
        self.scope_expander = SubstrateScopeExpander(self.resolver)
        self.stats = PostprocessStats()
        self._source_reaction_id: Optional[str] = None
        self._figure_source_type: Optional[str] = None
    
    def _generate_reaction_id(self, prefix: str, idx: int) -> str:
        """Generate a unique reaction ID with source prefix.
        
        Args:
            prefix: Reaction type prefix (e.g., "isolated", "scope", "opt")
            idx: Local index within this source
            
        Returns:
            Unique reaction ID like "rxn-abc12345-isolated-0000"
        """
        src_prefix = ""
        if self._source_reaction_id:
            # Use first 8 chars of source_reaction_id as prefix
            src_prefix = self._source_reaction_id[:8] + "-"
        return f"rxn-{src_prefix}{prefix}-{idx:04d}"
    
    def load_molecules(self, molecules: List[Dict[str, Any]]) -> None:
        """加载分子数据"""
        self.resolver.load_molecules(molecules)
    
    def process(
        self,
        intermediate_data: Dict[str, Any],
        source_image: Optional[str] = None,
        source_type: Optional[str] = None,
        page_idx: Optional[int] = None,
        source_reaction_id: Optional[str] = None,
    ) -> NormalizedReactionGroup:
        """处理中间数据，返回标准化反应组
        
        Args:
            intermediate_data: VLM 输出的中间数据
            source_image: 来源图像 ID/路径
            source_type: 来源类型 (substrate_scope, optimization, ...)
            page_idx: 页面索引
            source_reaction_id: 来源反应 ID (reactions 表中的 ID)
            
        Returns:
            NormalizedReactionGroup
        """
        self.stats = PostprocessStats()
        self._source_reaction_id = source_reaction_id  # Store for use in processing methods
        self._figure_source_type = source_type
        
        # 设置解析器上下文
        self.resolver.set_context(page_idx=page_idx, image_id=source_image)
        
        # 检测中间表示类型
        kind = self._detect_kind(intermediate_data)
        self.stats.intermediate_kind = kind
        
        # 根据类型分发处理
        reactions: List[NormalizedReaction] = []
        
        if kind == ISOLATED_REACTIONS:
            reactions = self._process_isolated_reactions(
                intermediate_data, source_image, page_idx
            )
        elif kind == TOTAL_SYNTHESIS:
            reactions = self._process_total_synthesis(
                intermediate_data, source_image, page_idx
            )
        elif kind == SUBSTRATE_SCOPE:
            reactions = self._process_substrate_scope(
                intermediate_data, source_image, page_idx
            )
        elif kind == "optimization":
            reactions = self._process_optimization(
                intermediate_data, source_image, page_idx
            )
        else:
            self.stats.warnings.append(f"unknown intermediate kind: {kind}")
        
        # 生成反应 SMILES
        for rxn in reactions:
            rxn.reaction_smiles = self._generate_reaction_smiles(rxn)

        reactions = self._filter_artifact_reactions(reactions)
        
        # 统计
        self.stats.total_reactions = len(reactions)
        self.stats.complete_reactions = sum(1 for r in reactions if r.is_complete)
        self.stats.incomplete_reactions = self.stats.total_reactions - self.stats.complete_reactions
        self.stats.total_labels = self.resolver.stats.total_labels
        self.stats.resolved_labels = (
            self.resolver.stats.resolved_by_label +
            self.resolver.stats.resolved_by_name +
            self.resolver.stats.resolved_by_context
        )
        self.stats.unresolved_labels = self.resolver.stats.unresolved
        
        return NormalizedReactionGroup(
            reactions=reactions,
            source_image=source_image,
            source_type=source_type or kind,
            page_idx=page_idx,
            total_count=len(reactions),
            complete_count=self.stats.complete_reactions,
            warnings=self.stats.warnings,
        )
    
    def _detect_kind(self, data: Dict[str, Any]) -> IntermediateKind:
        """检测中间表示类型"""
        if isinstance(data.get("reactions"), list):
            return ISOLATED_REACTIONS
        if isinstance(data.get("steps"), list):
            return TOTAL_SYNTHESIS
        if isinstance(data.get("template"), dict) and isinstance(data.get("entries"), list):
            return SUBSTRATE_SCOPE
        if isinstance(data.get("template"), dict) and isinstance(data.get("results"), list):
            return "optimization"
        return "unknown"
    
    def _process_isolated_reactions(
        self,
        data: Dict[str, Any],
        source_image: Optional[str],
        page_idx: Optional[int],
    ) -> List[NormalizedReaction]:
        """处理独立反应"""
        reactions_data = data.get("reactions", [])
        results = []
        
        for idx, rxn_data in enumerate(reactions_data):
            rxn = self._convert_reaction(
                rxn_data,
                reaction_id=self._generate_reaction_id("isolated", idx),
                source_image=source_image,
                source_type=ISOLATED_REACTIONS,
                page_idx=page_idx,
                entry_idx=idx,
            )
            if rxn:
                results.append(rxn)
        
        return results

    def _filter_artifact_reactions(
        self,
        reactions: List[NormalizedReaction],
    ) -> List[NormalizedReaction]:
        """Drop low-value artifacts before they enter dedup / DB storage."""
        kept: List[NormalizedReaction] = []

        for rxn in reactions:
            reason = self._artifact_reason(rxn)
            if reason:
                self.stats.warnings.append(f"dropped_{reason}: {rxn.reaction_id}")
                continue
            kept.append(rxn)

        return kept

    def _artifact_reason(self, rxn: NormalizedReaction) -> Optional[str]:
        if rxn.source_type != ISOLATED_REACTIONS:
            return None

        # Work-overview figures often contain catalyst-only/byproduct fragments that
        # should not survive as standalone normalized reactions.
        if self._figure_source_type != "work_overview":
            return None

        if not rxn.reactants or not rxn.products:
            return "work_overview_isolated_missing_core_roles"

        if self._is_sparse_intermediate_artifact(rxn):
            return "work_overview_isolated_intermediate"

        return None

    def _is_sparse_intermediate_artifact(self, rxn: NormalizedReaction) -> bool:
        if rxn.catalysts:
            return False

        if self._has_condition_context(rxn):
            return False

        if any(product.yield_str or product.stereochemistry for product in rxn.products):
            return False

        return any(self._is_intermediate_like_product(product) for product in rxn.products)

    def _has_condition_context(self, rxn: NormalizedReaction) -> bool:
        conditions = rxn.conditions
        return bool(
            conditions.temperature_celsius is not None
            or conditions.temperature_str
            or conditions.time_hours is not None
            or conditions.time_str
            or conditions.solvents
            or conditions.other
            or conditions.atmosphere
        )

    def _is_intermediate_like_product(self, product: NormalizedProduct) -> bool:
        label = (product.molecule.label or "").lower()
        name = (product.molecule.name or "").lower()
        text = f"{label} {name}"
        return any(token in text for token in ("intermediate", "enamine", "iminium"))
    
    def _process_total_synthesis(
        self,
        data: Dict[str, Any],
        source_image: Optional[str],
        page_idx: Optional[int],
    ) -> List[NormalizedReaction]:
        """处理全合成路线"""
        steps_data = data.get("steps", [])
        results = []
        
        for idx, step_data in enumerate(steps_data):
            rxn = self._convert_reaction(
                step_data,
                reaction_id=self._generate_reaction_id("synthesis-step", idx),
                source_image=source_image,
                source_type=TOTAL_SYNTHESIS,
                page_idx=page_idx,
                step_idx=idx,
            )
            if rxn:
                results.append(rxn)
        
        return results
    
    def _process_substrate_scope(
        self,
        data: Dict[str, Any],
        source_image: Optional[str],
        page_idx: Optional[int],
    ) -> List[NormalizedReaction]:
        """处理底物拓展 - 使用专用展开器"""
        try:
            reactions = self.scope_expander.expand(
                intermediate=data,  # 会自动转换
                source_image=source_image,
                page_idx=page_idx,
                source_reaction_id=self._source_reaction_id,
            )
            return reactions
        except Exception as e:
            logger.warning("Substrate scope expansion failed: %s", e)
            self.stats.warnings.append(f"scope_expansion_error: {e}")
            return []
    
    def _process_optimization(
        self,
        data: Dict[str, Any],
        source_image: Optional[str],
        page_idx: Optional[int],
    ) -> List[NormalizedReaction]:
        """处理条件优化表"""
        template = data.get("template", {})
        results_data = data.get("results", [])
        reactions = []
        
        for idx, row in enumerate(results_data):
            # 复制模板
            rxn_data = copy.deepcopy(template)
            
            # 应用行条件
            row_conditions = row.get("conditions", {})
            if isinstance(row_conditions, dict):
                if row_conditions.get("reagents"):
                    rxn_data["reagents"] = row_conditions.get("reagents")
                if row_conditions.get("catalysts"):
                    rxn_data["catalysts"] = row_conditions.get("catalysts")
                if isinstance(row_conditions.get("conditions"), dict):
                    merged_conditions = copy.deepcopy(rxn_data.get("conditions") or {})
                    for key, value in row_conditions["conditions"].items():
                        if value in (None, "", []):
                            continue
                        if key == "other" and isinstance(value, list):
                            existing = merged_conditions.get("other") if isinstance(merged_conditions.get("other"), list) else []
                            merged_conditions["other"] = [*existing, *[item for item in value if item not in existing]]
                            continue
                        merged_conditions[key] = value
                    rxn_data["conditions"] = merged_conditions
            
            # 应用产率
            yield_str = row.get("yield_str")
            if yield_str and rxn_data.get("products"):
                rxn_data["products"][0]["yield_str"] = yield_str
            
            rxn = self._convert_reaction(
                rxn_data,
                reaction_id=self._generate_reaction_id("opt", idx),
                source_image=source_image,
                source_type="optimization",
                page_idx=page_idx,
                entry_idx=idx,
            )
            if rxn:
                # 保存 entry_id
                entry_id = row.get("entry_id")
                if entry_id:
                    rxn.warnings.append(f"entry_id: {entry_id}")
                reactions.append(rxn)
        
        return reactions
    
    def _convert_reaction(
        self,
        rxn_data: Dict[str, Any],
        reaction_id: str,
        source_image: Optional[str],
        source_type: str,
        page_idx: Optional[int],
        entry_idx: Optional[int] = None,
        step_idx: Optional[int] = None,
    ) -> Optional[NormalizedReaction]:
        """将原始反应数据转换为标准化反应"""
        warnings: List[str] = []
        
        # 处理反应物（优先使用 step2 直接产出的 smiles，经 sanitize 处理）
        reactants = []
        for r in rxn_data.get("reactants", []):
            label = r.get("label", "")
            if (not label) and isinstance(r.get("name"), str):
                label = r.get("name", "")
            if not label:
                continue
            smiles = sanitize_smiles(r.get("smiles") or None)
            resolved = ResolvedMolecule(label=label, smiles=smiles, confidence=1.0) if smiles else self.resolver.resolve(label)
            reactants.append(NormalizedReactant(
                molecule=resolved,
                amount=r.get("amount"),
                role="reactant",
            ))
        
        # 处理产物（优先使用 step2 直接产出的 smiles，经 sanitize 处理）
        products = []
        for p in rxn_data.get("products", []):
            label = p.get("label", "")
            if (not label) and isinstance(p.get("name"), str):
                label = p.get("name", "")
            if not label:
                continue
            smiles = sanitize_smiles(p.get("smiles") or None)
            resolved = ResolvedMolecule(label=label, smiles=smiles, confidence=1.0) if smiles else self.resolver.resolve(label)
            yield_text, stereo = split_yield_and_stereo(
                p.get("yield_str"),
                p.get("stereo") or p.get("stereochemistry"),
            )
            yield_value, yield_str = self._parse_yield(yield_text)
            products.append(NormalizedProduct(
                molecule=resolved,
                yield_value=yield_value,
                yield_str=yield_str,
                stereochemistry=stereo,
            ))
        
        # 处理试剂
        reagents = []
        for r in rxn_data.get("reagents", []):
            name = r.get("name", "") if isinstance(r, dict) else str(r)
            if not name:
                continue
            resolved = self.resolver.resolve(name)
            if not resolved.label:
                resolved.label = name
            if not resolved.name:
                resolved.name = name
            reagents.append(NormalizedReactant(
                molecule=resolved,
                amount=r.get("amount") if isinstance(r, dict) else None,
                role="reagent",
            ))
        
        # 处理催化剂（优先使用 step2 直接产出的 smiles）
        catalysts = []
        for c in rxn_data.get("catalysts", []):
            label = c.get("label", "") if isinstance(c, dict) else str(c)
            name = c.get("name") if isinstance(c, dict) else label
            query = label or name
            if not query:
                continue
            smiles = sanitize_smiles((c.get("smiles") if isinstance(c, dict) else None) or None)
            if smiles:
                resolved = ResolvedMolecule(label=query, smiles=smiles, name=name, confidence=1.0)
            else:
                resolved = self.resolver.resolve(query)
                if not resolved.label and name:
                    resolved.label = name
                if not resolved.name:
                    resolved.name = name
            catalysts.append(NormalizedReactant(
                molecule=resolved,
                amount=c.get("amount") if isinstance(c, dict) else None,
                role="catalyst",
            ))

        # 处理条件
        conditions = self._convert_conditions(rxn_data.get("conditions", {}))
        
        # 检查完整性
        is_complete = (
            all(r.molecule.smiles for r in reactants) and
            all(p.molecule.smiles for p in products)
        )
        
        if not is_complete:
            unresolved = []
            for r in reactants:
                if not r.molecule.smiles:
                    unresolved.append(f"reactant:{r.molecule.label}")
            for p in products:
                if not p.molecule.smiles:
                    unresolved.append(f"product:{p.molecule.label}")
            if unresolved:
                warnings.append(f"unresolved: {', '.join(unresolved)}")
        
        return NormalizedReaction(
            reaction_id=reaction_id,
            source_reaction_id=getattr(self, '_source_reaction_id', None),
            reactants=reactants,
            products=products,
            reagents=reagents,
            catalysts=catalysts,
            conditions=conditions,
            stereo=collect_reaction_stereo(product.stereochemistry for product in products),
            source_image=source_image,
            source_type=source_type,
            page_idx=page_idx,
            entry_idx=entry_idx,
            step_idx=step_idx,
            is_complete=is_complete,
            warnings=warnings,
        )
    
    def _convert_conditions(self, cond_data: Any) -> NormalizedConditions:
        """转换反应条件"""
        if isinstance(cond_data, list) and cond_data:
            cond_data = cond_data[0]
        if not isinstance(cond_data, dict):
            return NormalizedConditions()
        
        temp_celsius, temp_str = self._parse_temperature(cond_data.get("temperature"))
        time_hours, time_str = self._parse_time(cond_data.get("time"))
        
        return NormalizedConditions(
            temperature_celsius=temp_celsius,
            temperature_str=temp_str,
            time_hours=time_hours,
            time_str=time_str,
            solvents=cond_data.get("solvents", []),
            other=cond_data.get("other", []),
        )
    
    def _parse_yield(self, yield_str: Optional[str]) -> Tuple[Optional[float], Optional[str]]:
        """解析产率"""
        if not yield_str:
            return None, None
        
        import re
        yield_str = yield_str.strip()
        lower = yield_str.lower()
        
        special = {
            "trace": 1.0, "n.r.": 0.0, "nr": 0.0, "no reaction": 0.0,
            "quant": 99.0, "quant.": 99.0, "quantitative": 99.0,
            "n.d.": None, "nd": None, "-": None, "decomp": None, "complex mixture": None,
        }
        if lower in special:
            return special[lower], yield_str
        
        match = re.search(r"([<>]?)\s*(\d+(?:\.\d+)?)", yield_str)
        if match:
            return float(match.group(2)), yield_str
        
        return None, yield_str
    
    def _parse_temperature(self, temp_str: Optional[str]) -> Tuple[Optional[float], Optional[str]]:
        """解析温度"""
        if not temp_str:
            return None, None
        
        import re
        temp_str = temp_str.strip()
        
        if temp_str.lower() in ("rt", "room temperature", "r.t."):
            return 25.0, temp_str
        
        match = re.search(r"(-?\d+(?:\.\d+)?)", temp_str)
        if match:
            return float(match.group(1)), temp_str
        
        return None, temp_str
    
    def _parse_time(self, time_str: Optional[str]) -> Tuple[Optional[float], Optional[str]]:
        """解析时间"""
        if not time_str:
            return None, None
        
        import re
        time_str = time_str.strip()
        lower = time_str.lower()
        
        # 特殊值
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
    
    def _generate_reaction_smiles(self, rxn: NormalizedReaction) -> Optional[str]:
        """生成反应 SMILES 字符串
        
        格式: reactants>reagents>products
        """
        reactant_smiles = [
            r.molecule.smiles for r in rxn.reactants
            if r.molecule.smiles
        ]
        product_smiles = [
            p.molecule.smiles for p in rxn.products
            if p.molecule.smiles
        ]
        
        if not reactant_smiles or not product_smiles:
            return None
        
        # 试剂/催化剂 SMILES (可选)
        reagent_smiles = [
            r.molecule.smiles for r in rxn.reagents + rxn.catalysts
            if r.molecule.smiles
        ]
        
        left = ".".join(reactant_smiles)
        middle = ".".join(reagent_smiles) if reagent_smiles else ""
        right = ".".join(product_smiles)
        
        return f"{left}>{middle}>{right}"


# ============================================================================
# 便捷函数
# ============================================================================

def postprocess_intermediate(
    intermediate_data: Dict[str, Any],
    molecules: List[Dict[str, Any]],
    source_image: Optional[str] = None,
    source_type: Optional[str] = None,
    page_idx: Optional[int] = None,
) -> Tuple[NormalizedReactionGroup, PostprocessStats]:
    """便捷函数：后处理中间数据
    
    Args:
        intermediate_data: VLM 输出的中间数据
        molecules: 分子库数据
        source_image: 来源图像
        source_type: 来源类型
        page_idx: 页面索引
        
    Returns:
        (标准化反应组, 处理统计)
    """
    processor = ReactionPostprocessor()
    processor.load_molecules(molecules)
    
    result = processor.process(
        intermediate_data=intermediate_data,
        source_image=source_image,
        source_type=source_type,
        page_idx=page_idx,
    )
    
    return result, processor.stats


def postprocess_reactions_file(
    intermediate_file: str,
    molecules_file: str,
    output_file: Optional[str] = None,
) -> Dict[str, Any]:
    """处理 reactions_intermediate.jsonl 文件
    
    Args:
        intermediate_file: 中间文件路径
        molecules_file: 分子文件路径
        output_file: 输出文件路径 (默认为 reactions_normalized.jsonl)
        
    Returns:
        处理摘要
    """
    import json
    from pathlib import Path
    
    intermediate_path = Path(intermediate_file)
    molecules_path = Path(molecules_file)
    
    if output_file is None:
        output_file = str(intermediate_path.parent / "reactions_normalized.jsonl")
    
    # 加载分子
    molecules = []
    if molecules_path.exists():
        with open(molecules_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    molecules.append(json.loads(line))
    
    # 创建处理器
    processor = ReactionPostprocessor()
    processor.load_molecules(molecules)
    
    # 处理每条记录
    total_records = 0
    total_reactions = 0
    all_warnings = []
    
    with open(output_file, "w", encoding="utf-8") as out_f:
        with open(intermediate_path, "r", encoding="utf-8") as in_f:
            for line in in_f:
                if not line.strip():
                    continue
                
                record = json.loads(line)
                intermediate_data = record.get("intermediate_data", {})
                source = record.get("source", {})
                
                result = processor.process(
                    intermediate_data=intermediate_data,
                    source_image=source.get("source_image"),
                    source_type=source.get("image_label"),
                    page_idx=source.get("page_idx"),
                )
                
                # 写入输出
                output_record = {
                    "normalized": result.model_dump(),
                    "source": source,
                    "stats": {
                        "total": result.total_count,
                        "complete": result.complete_count,
                    },
                }
                out_f.write(json.dumps(output_record, ensure_ascii=False) + "\n")
                
                total_records += 1
                total_reactions += result.total_count
                all_warnings.extend(result.warnings)
    
    return {
        "input_file": intermediate_file,
        "output_file": output_file,
        "records_processed": total_records,
        "reactions_generated": total_reactions,
        "warnings_count": len(all_warnings),
    }
