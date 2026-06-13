"""反应数据校验模块

负责验证反应数据的完整性和正确性。

校验项目：
1. SMILES 有效性（RDKit 可解析）
2. 反应平衡性（可选：原子守恒）
3. 产率合理性
4. 必填字段完整性
5. 标签一致性
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set

from .schema import NormalizedReaction, NormalizedReactionGroup


class WarningLevel(Enum):
    """警告级别"""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass
class ValidationWarning:
    """校验警告"""
    level: WarningLevel
    code: str
    message: str
    field: Optional[str] = None
    details: Optional[Dict[str, Any]] = None


@dataclass
class ValidationResult:
    """校验结果"""
    is_valid: bool = True
    warnings: List[ValidationWarning] = field(default_factory=list)
    
    def add_warning(
        self,
        level: WarningLevel,
        code: str,
        message: str,
        field: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.warnings.append(ValidationWarning(
            level=level, code=code, message=message, field=field, details=details
        ))
        if level == WarningLevel.ERROR:
            self.is_valid = False
    
    def merge(self, other: "ValidationResult") -> None:
        self.warnings.extend(other.warnings)
        if not other.is_valid:
            self.is_valid = False


@dataclass
class ValidationStats:
    """校验统计"""
    total_reactions: int = 0
    valid_reactions: int = 0
    invalid_reactions: int = 0
    warning_count: int = 0
    error_count: int = 0
    warnings_by_code: Dict[str, int] = field(default_factory=dict)


class ReactionValidator:
    """反应数据校验器"""
    
    def __init__(
        self,
        validate_smiles: bool = True,
        validate_yield: bool = True,
        validate_balance: bool = False,  # 原子平衡校验较慢，默认关闭
    ):
        self.validate_smiles = validate_smiles
        self.validate_yield = validate_yield
        self.validate_balance = validate_balance
        self.stats = ValidationStats()
        self._rdkit_available = self._check_rdkit()
    
    def _check_rdkit(self) -> bool:
        """检查 RDKit 是否可用"""
        try:
            from rdkit import Chem
            return True
        except ImportError:
            return False
    
    def validate(self, rxn: NormalizedReaction) -> ValidationResult:
        """校验单个反应"""
        result = ValidationResult()
        
        # 1. 基本完整性检查
        self._validate_completeness(rxn, result)
        
        # 2. SMILES 有效性
        if self.validate_smiles and self._rdkit_available:
            self._validate_smiles_validity(rxn, result)
        
        # 3. 产率合理性
        if self.validate_yield:
            self._validate_yield(rxn, result)
        
        # 4. 反应 SMILES 格式
        if rxn.reaction_smiles:
            self._validate_reaction_smiles(rxn.reaction_smiles, result)
        
        # 5. 原子平衡（可选）
        if self.validate_balance and rxn.is_complete and self._rdkit_available:
            self._validate_atom_balance(rxn, result)
        
        return result
    
    def validate_group(
        self,
        group: NormalizedReactionGroup,
    ) -> Tuple[NormalizedReactionGroup, ValidationStats]:
        """校验反应组"""
        self.stats = ValidationStats(total_reactions=len(group.reactions))
        
        validated_reactions = []
        all_warnings: List[str] = list(group.warnings)
        
        for rxn in group.reactions:
            result = self.validate(rxn)
            
            # 将校验警告添加到反应的 warnings 字段
            for w in result.warnings:
                warning_str = f"[{w.level.value}] {w.code}: {w.message}"
                if warning_str not in rxn.warnings:
                    rxn.warnings.append(warning_str)
                
                # 统计
                self.stats.warnings_by_code[w.code] = \
                    self.stats.warnings_by_code.get(w.code, 0) + 1
                
                if w.level == WarningLevel.ERROR:
                    self.stats.error_count += 1
                else:
                    self.stats.warning_count += 1
            
            if result.is_valid:
                self.stats.valid_reactions += 1
            else:
                self.stats.invalid_reactions += 1
            
            validated_reactions.append(rxn)
        
        # 更新组
        validated_group = group.model_copy(deep=True)
        validated_group.reactions = validated_reactions
        validated_group.warnings = all_warnings
        
        return validated_group, self.stats
    
    def _validate_completeness(
        self,
        rxn: NormalizedReaction,
        result: ValidationResult,
    ) -> None:
        """检查基本完整性"""
        # 必须有反应物
        if not rxn.reactants:
            result.add_warning(
                WarningLevel.ERROR,
                "no_reactants",
                "Reaction has no reactants",
                field="reactants",
            )
        
        # 必须有产物
        if not rxn.products:
            result.add_warning(
                WarningLevel.ERROR,
                "no_products",
                "Reaction has no products",
                field="products",
            )
        
        # 检查未解析的标签
        unresolved_reactants = [
            r.molecule.label for r in rxn.reactants
            if not r.molecule.smiles
        ]
        unresolved_products = [
            p.molecule.label for p in rxn.products
            if not p.molecule.smiles
        ]
        
        if unresolved_reactants:
            result.add_warning(
                WarningLevel.WARNING,
                "unresolved_reactants",
                f"Reactants without SMILES: {', '.join(unresolved_reactants)}",
                field="reactants",
                details={"labels": unresolved_reactants},
            )
        
        if unresolved_products:
            result.add_warning(
                WarningLevel.WARNING,
                "unresolved_products",
                f"Products without SMILES: {', '.join(unresolved_products)}",
                field="products",
                details={"labels": unresolved_products},
            )
    
    def _validate_smiles_validity(
        self,
        rxn: NormalizedReaction,
        result: ValidationResult,
    ) -> None:
        """验证 SMILES 字符串的有效性"""
        from rdkit import Chem, RDLogger
        RDLogger.logger().setLevel(RDLogger.CRITICAL)
        
        invalid_smiles = []
        
        # 检查反应物
        for r in rxn.reactants:
            if r.molecule.smiles:
                mol = Chem.MolFromSmiles(r.molecule.smiles)
                if mol is None:
                    invalid_smiles.append(f"reactant:{r.molecule.label}={r.molecule.smiles}")
        
        # 检查产物
        for p in rxn.products:
            if p.molecule.smiles:
                mol = Chem.MolFromSmiles(p.molecule.smiles)
                if mol is None:
                    invalid_smiles.append(f"product:{p.molecule.label}={p.molecule.smiles}")
        
        if invalid_smiles:
            result.add_warning(
                WarningLevel.ERROR,
                "invalid_smiles",
                f"Invalid SMILES: {', '.join(invalid_smiles[:3])}",
                details={"invalid": invalid_smiles},
            )
    
    def _validate_yield(
        self,
        rxn: NormalizedReaction,
        result: ValidationResult,
    ) -> None:
        """验证产率的合理性"""
        for i, p in enumerate(rxn.products):
            if p.yield_value is not None:
                if p.yield_value < 0:
                    result.add_warning(
                        WarningLevel.ERROR,
                        "negative_yield",
                        f"Product {p.molecule.label} has negative yield: {p.yield_value}",
                        field=f"products[{i}].yield_value",
                    )
                elif p.yield_value > 100:
                    result.add_warning(
                        WarningLevel.WARNING,
                        "yield_over_100",
                        f"Product {p.molecule.label} has yield > 100%: {p.yield_value}",
                        field=f"products[{i}].yield_value",
                    )
    
    def _validate_reaction_smiles(
        self,
        reaction_smiles: str,
        result: ValidationResult,
    ) -> None:
        """验证反应 SMILES 格式"""
        # 检查格式：应该是 reactants>reagents>products
        parts = reaction_smiles.split(">")
        if len(parts) != 3:
            result.add_warning(
                WarningLevel.ERROR,
                "invalid_reaction_smiles_format",
                f"Invalid reaction SMILES format: expected 3 parts, got {len(parts)}",
                field="reaction_smiles",
            )
            return
        
        reactants, reagents, products = parts
        
        if not reactants.strip():
            result.add_warning(
                WarningLevel.ERROR,
                "empty_reactants_in_rxn_smiles",
                "Reaction SMILES has empty reactants",
                field="reaction_smiles",
            )
        
        if not products.strip():
            result.add_warning(
                WarningLevel.ERROR,
                "empty_products_in_rxn_smiles",
                "Reaction SMILES has empty products",
                field="reaction_smiles",
            )
    
    def _validate_atom_balance(
        self,
        rxn: NormalizedReaction,
        result: ValidationResult,
    ) -> None:
        """验证原子平衡（反应物和产物的原子数应该守恒）
        
        注意：这是一个简化的检查，实际反应可能涉及溶剂、气体等
        """
        from rdkit import Chem
        from collections import Counter
        
        def count_atoms(smiles_list: List[str]) -> Counter:
            total = Counter()
            for smi in smiles_list:
                mol = Chem.MolFromSmiles(smi)
                if mol:
                    for atom in mol.GetAtoms():
                        total[atom.GetSymbol()] += 1
            return total
        
        reactant_smiles = [r.molecule.smiles for r in rxn.reactants if r.molecule.smiles]
        product_smiles = [p.molecule.smiles for p in rxn.products if p.molecule.smiles]
        
        reactant_atoms = count_atoms(reactant_smiles)
        product_atoms = count_atoms(product_smiles)
        
        # 比较（忽略氢原子，因为可能隐式表示）
        reactant_heavy = {k: v for k, v in reactant_atoms.items() if k != 'H'}
        product_heavy = {k: v for k, v in product_atoms.items() if k != 'H'}
        
        if reactant_heavy != product_heavy:
            diff_atoms = set(reactant_heavy.keys()) ^ set(product_heavy.keys())
            result.add_warning(
                WarningLevel.INFO,
                "atom_imbalance",
                f"Possible atom imbalance (may be due to reagents): {diff_atoms}",
                details={
                    "reactant_atoms": dict(reactant_heavy),
                    "product_atoms": dict(product_heavy),
                },
            )


# ============================================================================
# 便捷函数
# ============================================================================

def validate_reactions(
    reactions: List[NormalizedReaction],
    validate_smiles: bool = True,
    validate_yield: bool = True,
) -> Tuple[List[NormalizedReaction], ValidationStats]:
    """便捷函数：校验反应列表
    
    返回带有校验警告的反应列表和统计信息
    """
    validator = ReactionValidator(
        validate_smiles=validate_smiles,
        validate_yield=validate_yield,
    )
    
    stats = ValidationStats(total_reactions=len(reactions))
    
    for rxn in reactions:
        result = validator.validate(rxn)
        
        for w in result.warnings:
            warning_str = f"[{w.level.value}] {w.code}: {w.message}"
            if warning_str not in rxn.warnings:
                rxn.warnings.append(warning_str)
            
            stats.warnings_by_code[w.code] = stats.warnings_by_code.get(w.code, 0) + 1
            
            if w.level == WarningLevel.ERROR:
                stats.error_count += 1
            else:
                stats.warning_count += 1
        
        if result.is_valid:
            stats.valid_reactions += 1
        else:
            stats.invalid_reactions += 1
    
    return reactions, stats


def filter_valid_reactions(
    reactions: List[NormalizedReaction],
) -> List[NormalizedReaction]:
    """过滤出有效的反应（无 ERROR 级别警告）"""
    validator = ReactionValidator()
    valid = []
    
    for rxn in reactions:
        result = validator.validate(rxn)
        if result.is_valid:
            valid.append(rxn)
    
    return valid


# 需要从 typing 导入 Tuple
from typing import Tuple
