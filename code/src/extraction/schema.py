"""反应数据模型定义"""
from __future__ import annotations
from typing import List, Optional
from pydantic import BaseModel, Field


# ============================================================================
# 基础组件
# ============================================================================

class Reactant(BaseModel):
    label: Optional[str] = Field(None, description="标签/化学名 如 '1a' 'RSO2Na'")
    amount: Optional[str] = Field(None, description="用量 如 '1.5 eq'")
    smiles: Optional[str] = Field(None, description="结构可见时填有效 SMILES；纯文字试剂留 null")
    smarts: Optional[str] = Field(None, description="通用底物的 SMARTS 模式（含 [*:N] 变体位点），如 '[*:1]c1ccccc1Br'。仅在 substrate_scope 模板中使用")


class Product(BaseModel):
    label: Optional[str] = Field(None, description="产物标签 如 '3a'")
    yield_str: Optional[str] = Field(None, description="产率 如 '85%'")
    stereo: Optional[str] = Field(None, description="立体选择性/构型注记 如 '98% ee', '>20:1 dr'")
    smiles: Optional[str] = Field(None, description="结构可见时填有效 SMILES；纯文字留 null")


class Reagent(BaseModel):
    name: str = Field(..., description="试剂名称含用量 如 'K3PO4 (5 mmol)'")
    amount: Optional[str] = None


class Catalyst(BaseModel):
    label: Optional[str] = Field(None, description="催化剂标签 如 'L6'")
    name: Optional[str] = Field(None, description="催化剂名称含用量")
    amount: Optional[str] = None
    smiles: Optional[str] = Field(None, description="结构可见时填有效 SMILES；纯文字留 null")


class ReactionConditions(BaseModel):
    temperature: Optional[str] = None
    time: Optional[str] = None
    solvents: List[str] = Field(default_factory=list)
    other: List[str] = Field(default_factory=list)


# ============================================================================
# 反应模型
# ============================================================================

class Reaction(BaseModel):
    reactants: List[Reactant] = Field(default_factory=list)
    products: List[Product] = Field(default_factory=list)
    reagents: List[Reagent] = Field(default_factory=list)
    catalysts: List[Catalyst] = Field(default_factory=list)
    conditions: ReactionConditions = Field(default_factory=ReactionConditions)
    reaction_type: Optional[str] = None


# ============================================================================
# 中间表示 (用于不同类型图像的提取)
# ============================================================================

class ScopeVariant(BaseModel):
    label: str = Field(..., description="变体标签 如 '1a' '3ag'")
    yield_str: Optional[str] = Field(None, description="产率 如 '85%'")
    stereo: Optional[str] = Field(None, description="立体选择性/构型注记 如 '98% ee', '>20:1 dr'")
    substituent: Optional[str] = Field(None, description="取代基描述 如 'R1=Me'")
    smiles: Optional[str] = Field(None, description="完整分子 SMILES（骨架+取代基），结构不可读时才留 null")


class ScopeEntry(BaseModel):
    reactant_variants: List[ScopeVariant] = Field(default_factory=list, description="底物变体")
    product_variants: List[ScopeVariant] = Field(default_factory=list, description="产物变体")
    conditions_override: Optional[ReactionConditions] = None


class SubstrateScopeIntermediate(BaseModel):
    template: Reaction = Field(..., description="含通用结构的反应模板")
    scope_mode: str = Field(
        "product_variants",
        description="product_variants|reactant_variants|both_variants|unknown"
    )
    entries: List[ScopeEntry] = Field(default_factory=list, description="所有变体条目")
    label_hints: List[str] = Field(
        default_factory=list,
        description="标签关联提示，格式 'key=value' 如 '3ag=from 1a+2g'"
    )


class OptimizationConditions(BaseModel):
    reagents: List[Reagent] = Field(default_factory=list)
    catalysts: List[Catalyst] = Field(default_factory=list)
    conditions: ReactionConditions = Field(default_factory=ReactionConditions)


class OptimizationRow(BaseModel):
    entry_id: str
    conditions: OptimizationConditions
    yield_str: Optional[str] = None
    other_results: List[str] = Field(default_factory=list, description="其他结果如 'ee=90%'")


class OptimizationIntermediate(BaseModel):
    """条件/催化剂优化表的中间表示"""
    template: Reaction
    results: List[OptimizationRow] = Field(default_factory=list)


class TotalSynthesisIntermediate(BaseModel):
    """全合成路线的中间表示"""
    steps: List[Reaction] = Field(default_factory=list)


class IsolatedReactionIntermediate(BaseModel):
    """独立反应的中间表示"""
    reactions: List[Reaction] = Field(default_factory=list)


# ============================================================================
# 标准化输出模型 (后处理阶段输出)
# ============================================================================

class ResolvedMolecule(BaseModel):
    """已解析的分子：包含标签和 SMILES"""
    label: Optional[str] = Field(None, description="分子标签")
    smiles: Optional[str] = Field(None, description="规范化 SMILES")
    name: Optional[str] = Field(None, description="化学名称")
    molecule_id: Optional[str] = Field(None, description="分子库中的 ID (mol-xxxxxx)")
    confidence: float = Field(1.0, description="SMILES 解析置信度 (0-1)")


class NormalizedReactant(BaseModel):
    """标准化反应物"""
    molecule: ResolvedMolecule
    amount: Optional[str] = None
    role: str = Field("reactant", description="角色: reactant|catalyst|reagent")


class NormalizedProduct(BaseModel):
    """标准化产物"""
    molecule: ResolvedMolecule
    yield_value: Optional[float] = Field(None, description="数值产率 (0-100)")
    yield_str: Optional[str] = Field(None, description="原始产率字符串")
    stereochemistry: Optional[str] = Field(None, description="立体化学信息 (ee%, dr)")


class NormalizedConditions(BaseModel):
    """标准化反应条件"""
    temperature_celsius: Optional[float] = Field(None, description="温度 (摄氏度)")
    temperature_str: Optional[str] = Field(None, description="原始温度字符串")
    time_hours: Optional[float] = Field(None, description="时间 (小时)")
    time_str: Optional[str] = Field(None, description="原始时间字符串")
    solvents: List[str] = Field(default_factory=list)
    atmosphere: Optional[str] = Field(None, description="气氛 (N2, Ar, air)")
    other: List[str] = Field(default_factory=list)


class NormalizedReaction(BaseModel):
    """标准化反应 - 后处理最终输出
    
    包含完整的 SMILES 信息，可用于：
    1. 前端展示
    2. 反应 SMILES 字符串生成
    3. 机器学习训练数据
    """
    # 唯一标识
    reaction_id: str = Field(..., description="反应 ID (rxn-xxxxxx)")
    
    # 来源追溯 - 原始反应 ID
    source_reaction_id: Optional[str] = Field(None, description="来源反应 ID (reactions 表中的 ID)")
    
    # 核心反应数据
    reactants: List[NormalizedReactant] = Field(default_factory=list)
    products: List[NormalizedProduct] = Field(default_factory=list)
    reagents: List[NormalizedReactant] = Field(default_factory=list)
    catalysts: List[NormalizedReactant] = Field(default_factory=list)
    conditions: NormalizedConditions = Field(default_factory=NormalizedConditions)
    stereo: List[str] = Field(default_factory=list, description="反应级立体化学/选择性注记汇总")
    
    # 反应 SMILES
    reaction_smiles: Optional[str] = Field(
        None, 
        description="反应 SMILES: reactants>reagents>products 格式"
    )
    
    # 来源追溯
    source_image: Optional[str] = Field(None, description="来源图像路径/ID")
    source_type: Optional[str] = Field(None, description="来源类型: substrate_scope|optimization|...")
    page_idx: Optional[int] = None
    entry_idx: Optional[int] = Field(None, description="scope/optimization 中的条目索引")
    step_idx: Optional[int] = Field(None, description="全合成中的步骤索引")
    
    # 质量标记
    is_complete: bool = Field(True, description="是否所有分子都有 SMILES")
    warnings: List[str] = Field(default_factory=list, description="警告信息列表")


class NormalizedReactionGroup(BaseModel):
    """标准化反应组 - 单个图像/来源的所有反应"""
    reactions: List[NormalizedReaction] = Field(default_factory=list)
    source_image: Optional[str] = None
    source_type: Optional[str] = None
    page_idx: Optional[int] = None
    
    # 组级别统计
    total_count: int = Field(0, description="反应总数")
    complete_count: int = Field(0, description="完整反应数 (所有分子有 SMILES)")
    warnings: List[str] = Field(default_factory=list)
