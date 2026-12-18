"""Comprehensive tests for DatePe Profile Photo Analyzer scoring, fairness, and API."""

import io
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.config import CATEGORY_WEIGHTS, THRESHOLDS
from backend.cv_analyzer import RawCVResult
from backend.lineup_ranker import rank_lineup
from backend.main import app
from backend.scoring_engine import score_photo
from backend.vision_ai import VisionSemanticSignals


def _make_cv(**overrides) -> RawCVResult:
    defaults = dict(
        width=1200,
        height=1500,
        aspect_ratio_str="4:5",
        aspect_ratio_float=0.8,
        orientation="portrait",
        faces=[(380, 260, 440, 440)],
        is_profile_only=False,
        primary_face_box=(380, 260, 440, 440),
        primary_face_area_pct=10.8,
        secondary_face_ratio=0.0,
        headroom_clipped=False,
        chin_clipped=False,
        face_center_x_norm=0.5,
        face_center_y_norm=0.32,
        face_sharpness_laplacian=240.0,
        global_sharpness_laplacian=150.0,
        background_sharpness_laplacian=60.0,
        has_portrait_bokeh=True,
        face_rms_contrast=42.0,
        backlight_ratio=1.15,
        highlight_clip_pct=0.01,
        shadow_crush_pct=0.01,
        left_right_light_diff=4.0,
        color_cast_magnitude=8.0,
        warmth_bias=3.0,
        eyes_detected_count=2,
        eyeglasses_detector_hits=0,
        eye_region_darkness_ratio=0.92,
        eye_region_contrast_ratio=0.95,
        eye_roll_degrees=1.5,
        smile_confidence=0.86,
        head_symmetry_score=0.84,
        background_edge_density=0.05,
        skin_texture_variance=4.5,
        has_letterbox_bars=False,
        screenshot_likelihood=0.0,
        exif_camera="Apple iPhone 15",
        exif_software=None,
        exif_present=True,
        preview_data_url="",
    )
    defaults.update(overrides)
    return RawCVResult(**defaults)


def test_rubric_weights_sum_to_one():
    assert abs(sum(CATEGORY_WEIGHTS.values()) - 1.0) < 1e-9


def test_ideal_portrait_scores_high_and_suitable():
    res = score_photo("lead.jpg", _make_cv())
    assert res.is_suitable is True
    assert res.suitability_tier == "lead"
    assert res.likeability_score >= 8.5
    assert res.safety.passed is True
    assert res.fairness.attractiveness_judged is False
    assert res.fairness.identity_or_recognition_used is False


def test_no_face_is_capped_and_unsuitable():
    res = score_photo(
        "landscape.jpg",
        _make_cv(faces=[], primary_face_box=None, primary_face_area_pct=0.0),
    )
    assert res.is_suitable is False
    assert res.likeability_score <= THRESHOLDS.cap_no_face
    assert res.suitability_tier == "avoid"


def test_sunglasses_trigger_secondary_cap():
    res = score_photo(
        "shades.jpg",
        _make_cv(
            eyes_detected_count=0,
            eye_region_darkness_ratio=0.42,
            eye_region_contrast_ratio=0.45,
        ),
    )
    assert res.likeability_score <= THRESHOLDS.cap_heavy_occlusion_or_sunglasses
    assert any("sunglasses" in w.lower() for w in res.weaknesses)
    assert any("sunglasses" in a.title.lower() for a in res.how_to_improve)


def test_ambiguous_group_photo_capped():
    res = score_photo(
        "group.jpg",
        _make_cv(
            faces=[(200, 250, 300, 300), (620, 260, 270, 270)],
            secondary_face_ratio=0.81,
        ),
    )
    assert res.likeability_score <= THRESHOLDS.cap_ambiguous_group_photo
    assert any("group photo" in w.lower() for w in res.weaknesses)


def test_vision_ai_backlight_override_logged():
    cv = _make_cv(backlight_ratio=2.65)
    vision = VisionSemanticSignals(provider="gemini", ai_lighting_assessment="well_lit")
    res = score_photo("backlit.jpg", cv, vision)
    lighting_audit = next(a for a in res.signal_audit if "Lighting" in a.signal)
    assert "OVERRIDE" in lighting_audit.reconciliation_note
    lighting_cat = next(c for c in res.categories if c.key == "lighting_exposure")
    assert lighting_cat.score < 7.0


def test_skin_tone_fairness_override_prevents_bias():
    cv = _make_cv(face_rms_contrast=38.0, shadow_crush_pct=0.02, backlight_ratio=1.1)
    vision = VisionSemanticSignals(provider="openai", ai_lighting_assessment="too_dark")
    res = score_photo("fair.jpg", cv, vision)
    lighting_audit = next(a for a in res.signal_audit if "Lighting" in a.signal)
    assert "FAIRNESS OVERRIDE" in lighting_audit.reconciliation_note
    lighting_cat = next(c for c in res.categories if c.key == "lighting_exposure")
    assert lighting_cat.score >= 7.6


def test_safety_flag_forces_do_not_use():
    cv = _make_cv()
    vision = VisionSemanticSignals(provider="gemini", safety_flags=["visible_sensitive_pii"])
    res = score_photo("id_card.jpg", cv, vision)
    assert res.safety.passed is False
    assert res.is_suitable is False
    assert res.likeability_score <= THRESHOLDS.cap_safety_flag
    assert res.recommended_slot == "Do Not Upload"


def test_bonus_lineup_ranking_orders_most_likeable_first():
    p_bad = score_photo(
        "blurry_shades.jpg",
        _make_cv(
            face_sharpness_laplacian=32.0,
            eyes_detected_count=0,
            eye_region_darkness_ratio=0.45,
            eye_region_contrast_ratio=0.48,
            smile_confidence=0.25,
        ),
    )
    p_mid = score_photo(
        "serious_ok.jpg",
        _make_cv(smile_confidence=0.35, backlight_ratio=1.85),
    )
    p_best = score_photo("great_lead.jpg", _make_cv())

    lineup = rank_lineup([p_bad, p_best, p_mid])
    assert [e.filename for e in lineup.ranked_photos] == [
        "great_lead.jpg",
        "serious_ok.jpg",
        "blurry_shades.jpg",
    ]
    assert lineup.ranked_photos[0].rank == 1
    assert "Primary Lead Photo" in lineup.ranked_photos[0].recommended_role
    assert "zero face recognition" in lineup.fairness_note.lower()


def _synthetic_png_bytes(width: int = 800, height: int = 1000) -> bytes:
    img = Image.new("RGB", (width, height), (225, 210, 200))
    draw = ImageDraw.Draw(img)
    draw.ellipse([260, 200, 540, 480], fill=(205, 160, 130))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_fastapi_endpoints_end_to_end():
    client = TestClient(app)
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    rubric = client.get("/api/rubric")
    assert rubric.status_code == 200
    assert len(rubric.json()["weights"]) == 6

    img_bytes = _synthetic_png_bytes()
    single = client.post(
        "/api/analyze",
        files={"file": ("sample.png", img_bytes, "image/png")},
    )
    assert single.status_code == 200
    payload = single.json()
    assert 1.0 <= payload["likeability_score"] <= 10.0
    assert payload["suitability_verdict"]
    assert len(payload["how_to_improve"]) >= 1

    batch = client.post(
        "/api/analyze-lineup",
        files=[
            ("files", ("a.png", img_bytes, "image/png")),
            ("files", ("b.png", _synthetic_png_bytes(500, 500), "image/png")),
            ("files", ("c.png", _synthetic_png_bytes(320, 320), "image/png")),
        ],
    )
    assert batch.status_code == 200
    ranked = batch.json()["ranked_photos"]
    assert len(ranked) == 3
    assert ranked[0]["likeability_score"] >= ranked[1]["likeability_score"] >= ranked[2]["likeability_score"]
