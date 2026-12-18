"""Pydantic schemas for the DatePe Profile Photo Analyzer API."""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class CategoryScore(BaseModel):
    key: str
    label: str
    score: float = Field(..., ge=0.0, le=10.0)
    weight: float = Field(..., ge=0.0, le=1.0)
    weighted_contribution: float
    status: Literal["strong", "good", "fair", "weak"]
    summary: str
    evidence: List[str] = Field(default_factory=list)


class ImprovementAction(BaseModel):
    priority: Literal["high", "medium", "low"]
    category: str
    title: str
    action: str
    expected_gain: str


class SignalAuditEntry(BaseModel):
    signal: str
    cv_measurement: str
    vision_ai_assessment: Optional[str] = None
    final_decision: str
    reconciliation_note: str


class SafetyModerationResult(BaseModel):
    passed: bool
    flags: List[str] = Field(default_factory=list)
    notes: str


class FairnessReport(BaseModel):
    attractiveness_judged: bool = False
    identity_or_recognition_used: bool = False
    skin_tone_fairness_mode: str
    protections_applied: List[str]


class CVMetricsSummary(BaseModel):
    width: int
    height: int
    aspect_ratio: str
    orientation: str
    faces_detected: int
    primary_face_area_pct: float
    primary_face_box: Optional[List[int]] = None  # [x, y, w, h]
    face_sharpness_laplacian: float
    background_edge_density: float
    face_rms_contrast: float
    backlight_ratio: float
    highlight_clip_pct: float
    shadow_crush_pct: float
    eyes_detected_count: int
    eye_region_darkness_ratio: float
    smile_confidence: float
    head_symmetry_score: float
    exif_camera: Optional[str] = None
    exif_software: Optional[str] = None
    screenshot_likelihood: float


class PhotoAnalysisResponse(BaseModel):
    filename: str
    suitability_verdict: str
    suitability_tier: Literal["lead", "strong", "secondary", "avoid"]
    is_suitable: bool
    recommended_slot: str
    likeability_score: float = Field(..., ge=1.0, le=10.0)
    likeability_display: str  # e.g., "8.2/10"
    potential_score: float = Field(..., ge=1.0, le=10.0)
    analysis_mode: Literal["hybrid_cv_plus_vision_ai", "deterministic_cv_engine"]
    executive_summary: str
    why_this_rating: List[str]
    strengths: List[str]
    weaknesses: List[str]
    how_to_improve: List[ImprovementAction]
    categories: List[CategoryScore]
    safety: SafetyModerationResult
    fairness: FairnessReport
    cv_metrics: CVMetricsSummary
    signal_audit: List[SignalAuditEntry]
    preview_data_url: Optional[str] = None


class RankedPhotoEntry(BaseModel):
    rank: int
    original_index: int
    filename: str
    likeability_score: float
    likeability_display: str
    suitability_tier: Literal["lead", "strong", "secondary", "avoid"]
    recommended_role: str
    why_ranked_here: str
    analysis: PhotoAnalysisResponse


class LineupComparisonResponse(BaseModel):
    total_photos: int
    ranked_photos: List[RankedPhotoEntry]
    lineup_summary: str
    ranking_explanation: List[str]
    fairness_note: str
