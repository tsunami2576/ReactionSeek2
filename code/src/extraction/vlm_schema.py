"""VLM 联合提取输出 Schema.

VLM 在页面/裁剪阶段仅负责检测与结构化信息抽取：
1. 图像区域 (figures) — bbox + caption + 分类
2. 化学要素 (molecules) — label + bbox + figure_ref（不要求模型给出 SMILES）
3. 结构化反应 (reactions) — 复用 extraction/schema.py 中的 intermediate 格式
"""
from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field

from src.extraction.schema import (
    IsolatedReactionIntermediate,
    OptimizationIntermediate,
    SubstrateScopeIntermediate,
    TotalSynthesisIntermediate,
)


# ============================================================================
# 子结构：图像区域
# ============================================================================

class FigureRegion(BaseModel):
    bbox: List[float] = Field(..., description="[y1,x1,y2,x2] 0-1000")
    page_idx: int = Field(..., description="1-based page index")
    caption: Optional[str] = None
    caption_bbox: Optional[List[float]] = Field(None, description="[y1,x1,y2,x2] 0-1000")
    figure_label: Optional[str] = Field(None, description="e.g. 'Scheme 1'")
    figure_label_bbox: Optional[List[float]] = Field(None, description="[y1,x1,y2,x2] 0-1000")
    category: str = Field(
        ...,
        description=(
            "Primary category. One of: substrate_scope, condition_optimization, "
            "catalyst_optimization, isolated_reactions, total_synthesis, "
            "work_overview, mechanism, only_molecules, data_graph, other"
        ),
    )
    secondary_categories: List[str] = Field(
        default_factory=list,
        description=(
            "Additional categories that genuinely coexist in this figure "
            "(e.g. ['condition_optimization'] when a Table sits in the same figure as a Scheme). "
            "Leave EMPTY unless you are certain a second distinct section exists. "
            "Allowed values: same set as `category`. Do NOT duplicate the primary category here."
        ),
    )

    def all_categories(self) -> List[str]:
        """Return primary + secondary categories, deduplicated."""
        seen: set[str] = set()
        result: List[str] = []
        for c in [self.category] + list(self.secondary_categories):
            c = c.strip()
            if c and c not in seen:
                seen.add(c)
                result.append(c)
        return result


# ============================================================================
# 子结构：化学要素（分子）
# ============================================================================

class DetectedMolecule(BaseModel):
    label: str = Field(..., description="Compound id visible in image e.g. '1a' 'L4'")
    bbox: Optional[List[float]] = Field(None, description="[y1,x1,y2,x2] 0-1000")
    page_idx: Optional[int] = None
    figure_ref: Optional[str] = Field(None, description="e.g. 'Scheme 1'")
    smiles: Optional[str] = Field(None, description="SMILES if structure drawn; null otherwise")


# ============================================================================
# 子结构：化学要素（通用标注）
# ============================================================================

class ChemicalElement(BaseModel):
    """图像中的通用化学要素标注（用于前端标注层与后处理挂接）。"""
    element_id: str = Field(..., description="Stable id within this page, e.g. 'p4-el-0001'")
    element_type: str = Field(
        ...,
        description=(
            "Element type. Suggested: molecule, index, r_group, arrow_condition, "
            "reaction_template, substrate_scope_scheme, optimization_chart, synthesis_route, other"
        ),
    )
    label: Optional[str] = Field(None, description="Short label near the element, e.g. '1a', 'L4', 'Entry 3'")
    text: Optional[str] = Field(None, description="Raw text attached to this element if directly readable")
    bbox: List[float] = Field(
        ...,
        description="Bounding box [y1, x1, y2, x2] in page-normalized 0-1000 coordinates",
    )
    page_idx: Optional[int] = Field(None, description="1-based page index where detected")
    figure_ref: Optional[str] = Field(None, description="Figure association, e.g. 'Scheme 1'")


class ElementTextLink(BaseModel):
    """元素与文本的显式挂接关系。"""
    element_id: str = Field(..., description="Reference to ChemicalElement.element_id")
    page_idx: int = Field(..., description="1-based page index")
    text: str = Field(..., description="Linked text span")
    relation: Optional[str] = Field(
        None,
        description="Link type, e.g. condition, yield, index_alias, note",
    )
    figure_ref: Optional[str] = Field(None, description="Figure association if applicable")
    confidence: Optional[float] = Field(None, description="Optional confidence 0..1")


# ============================================================================
# 子结构：反应数据（按图像分组）
# ============================================================================

class FigureReactionData(BaseModel):
    """一个 figure 中提取出的反应数据。

    根据 category 不同，恰好填充一个 intermediate 字段。
    """
    figure_ref: str = Field(
        ..., description="Referenced figure label, e.g. 'Scheme 1'"
    )
    category: str = Field(
        ..., description="Same category as FigureRegion.category"
    )
    reasoning: str = Field(
        "",
        description=(
            "Brief analysis of the figure BEFORE extraction. "
            "Summarise: (1) what the figure shows, (2) how many distinct reactions/entries exist, "
            "(3) which compounds are reactants vs products vs side-products, "
            "(4) any special notes (footnotes, variant conditions, excluded entries). "
            "Keep it concise (3-8 sentences). This guides the structured extraction that follows."
        ),
    )
    # 以下四个字段根据 category 只填其一
    substrate_scope: Optional[SubstrateScopeIntermediate] = None
    optimization: Optional[OptimizationIntermediate] = None
    total_synthesis: Optional[TotalSynthesisIntermediate] = None
    isolated_reactions: Optional[IsolatedReactionIntermediate] = None


# ============================================================================
# 子结构：提取到的文本信息
# ============================================================================

class ExtractedText(BaseModel):
    """从 PDF 页面中提取到的文本信息。"""
    page_idx: int = Field(..., description="1-based page index")
    text: str = Field(..., description="Extracted text content")


# ============================================================================
# 顶层：VLM 联合提取结果
# ============================================================================

class PageExtractionResult(BaseModel):
    """单个 PDF 页面的 VLM 提取结果。"""
    page_idx: int = Field(0, description="1-based page index; always overwritten by the caller after parsing")
    figures: List[FigureRegion] = Field(default_factory=list)
    molecules: List[DetectedMolecule] = Field(default_factory=list)
    chemical_elements: List[ChemicalElement] = Field(default_factory=list)
    element_text_links: List[ElementTextLink] = Field(default_factory=list)
    reactions: List[FigureReactionData] = Field(default_factory=list)
    extracted_texts: List[ExtractedText] = Field(default_factory=list)


class VLMExtractionResult(BaseModel):
    """整篇 PDF 的 VLM 联合提取结果。"""
    pages: List[PageExtractionResult] = Field(default_factory=list)
