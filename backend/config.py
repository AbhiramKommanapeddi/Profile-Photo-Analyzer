"""Central configuration for DatePe Profile Photo Analyzer scoring rubric and thresholds.

Keeping all weights, thresholds, and guardrail caps in one place makes the rubric
transparent, auditable, and easy to adjust or defend during live review.
"""

from dataclasses import dataclass
from typing import Dict


# Research-backed category weights (sum = 1.00)
# Derived from Photofeeler, Hinge, and Snappr dating photo performance findings.
CATEGORY_WEIGHTS: Dict[str, float] = {
    "face_visibility": 0.22,
    "expression_eye_contact": 0.20,
    "lighting_exposure": 0.18,
    "sharpness_resolution": 0.15,
    "pose_framing": 0.13,
    "background_authenticity": 0.12,
}

CATEGORY_LABELS: Dict[str, str] = {
    "face_visibility": "Face Visibility & Clarity",
    "expression_eye_contact": "Expression & Eye Contact",
    "lighting_exposure": "Lighting & Exposure Quality",
    "sharpness_resolution": "Sharpness & Resolution",
    "pose_framing": "Pose, Framing & Dimensions",
    "background_authenticity": "Background & Authenticity",
}


@dataclass(frozen=True)
class Thresholds:
    # Resolution bounds (shortest edge in px)
    min_acceptable_short_edge: int = 400
    good_short_edge: int = 720
    ideal_short_edge: int = 1080

    # Face sharpness (Laplacian variance on face ROI)
    blurry_face_laplacian: float = 45.0
    soft_face_laplacian: float = 95.0
    crisp_face_laplacian: float = 180.0

    # Face area ratio relative to image area
    too_small_face_ratio: float = 0.025
    ideal_min_face_ratio: float = 0.06
    ideal_max_face_ratio: float = 0.34
    too_close_face_ratio: float = 0.48

    # Lighting / exposure (skin-tone-fair metrics: contrast, clipping, backlight)
    backlight_contrast_ratio_warn: float = 1.75
    backlight_contrast_ratio_severe: float = 2.35
    highlight_clip_warn: float = 0.10
    shadow_crush_warn: float = 0.18
    min_face_rms_contrast: float = 24.0

    # Score caps for hard suitability rules
    cap_no_face: float = 3.0
    cap_safety_flag: float = 2.2
    cap_heavy_occlusion_or_sunglasses: float = 5.8
    cap_ambiguous_group_photo: float = 5.6
    cap_extreme_blur: float = 4.6


THRESHOLDS = Thresholds()

# Suitability verdict bands
SUITABILITY_BANDS = [
    (8.2, "Highly Suitable — Ideal Lead Photo", "lead"),
    (6.8, "Suitable — Strong Profile Photo", "strong"),
    (5.2, "Conditionally Suitable — Secondary Slot Only", "secondary"),
    (0.0, "Not Recommended — Replace or Retake", "avoid"),
]

# Software tags in EXIF that suggest heavy retouching/AI generation
RETOUCH_SOFTWARE_HINTS = (
    "facetune",
    "faceapp",
    "remini",
    "airbrush",
    "meitu",
    "snow",
    "b612",
    "stable diffusion",
    "midjourney",
    "dall-e",
    "photoshop",
)
