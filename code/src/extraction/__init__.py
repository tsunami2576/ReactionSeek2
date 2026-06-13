"""反应提取模块

包含从 PDF/图像提取反应数据的完整流水线：
- VLM 反应提取
- 后处理标准化
- 去重与合并
- 数据校验
"""
from .schema import (
    # 基础组件
    Reactant,
    Product,
    Reagent,
    Catalyst,
    ReactionConditions,
    Reaction,
    # 中间表示
    ScopeVariant,
    ScopeEntry,
    SubstrateScopeIntermediate,
    OptimizationConditions,
    OptimizationRow,
    OptimizationIntermediate,
    TotalSynthesisIntermediate,
    IsolatedReactionIntermediate,
    # 标准化输出
    ResolvedMolecule,
    NormalizedReactant,
    NormalizedProduct,
    NormalizedConditions,
    NormalizedReaction,
    NormalizedReactionGroup,
)

from .label_resolver import (
    LabelResolver,
    LabelResolverStats,
    MoleculeRecord,
    parse_label_pattern,
    infer_reactant_labels_from_product,
    infer_product_label_from_reactants,
)

from .scope_expander import (
    SubstrateScopeExpander,
    VariantInferenceResult,
    ScopeExpansionStats,
    expand_substrate_scope,
)

from .reaction_postprocess import (
    ReactionPostprocessor,
    PostprocessStats,
    postprocess_intermediate,
    postprocess_reactions_file,
)

from .reaction_dedup import (
    ReactionDeduplicator,
    DeduplicationStats,
    compute_reaction_signature,
    deduplicate_reactions,
    merge_reactions,
)

from .reaction_validator import (
    ReactionValidator,
    ValidationResult,
    ValidationWarning,
    ValidationStats,
    WarningLevel,
    validate_reactions,
    filter_valid_reactions,
)

__all__ = [
    # Schema
    "Reactant",
    "Product", 
    "Reagent",
    "Catalyst",
    "ReactionConditions",
    "Reaction",
    "ScopeVariant",
    "ScopeEntry",
    "SubstrateScopeIntermediate",
    "OptimizationConditions",
    "OptimizationRow",
    "OptimizationIntermediate",
    "TotalSynthesisIntermediate",
    "IsolatedReactionIntermediate",
    "ResolvedMolecule",
    "NormalizedReactant",
    "NormalizedProduct",
    "NormalizedConditions",
    "NormalizedReaction",
    "NormalizedReactionGroup",
    # Label Resolver
    "LabelResolver",
    "LabelResolverStats",
    "MoleculeRecord",
    "parse_label_pattern",
    "infer_reactant_labels_from_product",
    "infer_product_label_from_reactants",
    # Scope Expander
    "SubstrateScopeExpander",
    "VariantInferenceResult",
    "ScopeExpansionStats",
    "expand_substrate_scope",
    # Postprocess
    "ReactionPostprocessor",
    "PostprocessStats",
    "postprocess_intermediate",
    "postprocess_reactions_file",
    # Dedup
    "ReactionDeduplicator",
    "DeduplicationStats",
    "compute_reaction_signature",
    "deduplicate_reactions",
    "merge_reactions",
    # Validator
    "ReactionValidator",
    "ValidationResult",
    "ValidationWarning",
    "ValidationStats",
    "WarningLevel",
    "validate_reactions",
    "filter_valid_reactions",
]
