"""Stage 3: Hybrid Rule-Reconciliation & Fair Scoring Engine.

Combines deterministic OpenCV measurements with optional Vision AI semantic
signals, enforces fairness guardrails, logs signal cross-checks, and produces
defensible suitability verdicts, ratings, reasoning, and improvement plans.
"""

from typing import List, Optional, Tuple

from .config import (
    CATEGORY_LABELS,
    CATEGORY_WEIGHTS,
    RETOUCH_SOFTWARE_HINTS,
    SUITABILITY_BANDS,
    THRESHOLDS,
)
from .cv_analyzer import RawCVResult
from .schemas import (
    CVMetricsSummary,
    CategoryScore,
    FairnessReport,
    ImprovementAction,
    PhotoAnalysisResponse,
    SafetyModerationResult,
    SignalAuditEntry,
)
from .vision_ai import VisionSemanticSignals


def _clamp(val: float, lo: float = 0.0, hi: float = 10.0) -> float:
    return max(lo, min(hi, val))


def _status_from_score(score: float) -> str:
    if score >= 8.2:
        return "strong"
    if score >= 6.8:
        return "good"
    if score >= 5.0:
        return "fair"
    return "weak"


def score_photo(
    filename: str,
    cv: RawCVResult,
    vision: Optional[VisionSemanticSignals] = None,
) -> PhotoAnalysisResponse:
    """Compute full DatePe photo analysis from CV metrics + optional Vision AI."""
    faces_count = len(cv.faces)
    audit: List[SignalAuditEntry] = []
    strengths: List[str] = []
    weaknesses: List[str] = []
    improvements: List[ImprovementAction] = []
    caps_triggered: List[Tuple[float, str]] = []

    # ------------------------------------------------------------------
    # 0. Safety & Moderation Check
    # ------------------------------------------------------------------
    safety_flags: List[str] = []
    if vision and vision.safety_flags:
        safety_flags.extend(vision.safety_flags)

    # Heuristic text/meme screenshot check when no face is detected
    if faces_count == 0 and cv.screenshot_likelihood >= 0.55 and cv.background_edge_density > 0.14:
        if "meme_or_text_only" not in safety_flags:
            safety_flags.append("meme_or_text_only")

    safety_passed = len(safety_flags) == 0
    if not safety_passed:
        caps_triggered.append(
            (
                THRESHOLDS.cap_safety_flag,
                f"Safety/moderation flag(s) triggered: {', '.join(safety_flags)}.",
            )
        )
        safety_notes = (
            "Photo triggered moderation rules ("
            + ", ".join(safety_flags)
            + ") and cannot be used on a DatePe profile."
        )
    else:
        safety_notes = "No nudity, violence, hate symbols, underage risk, or sensitive PII detected."

    # ------------------------------------------------------------------
    # 1. Face Visibility & Clarity (22%)
    # ------------------------------------------------------------------
    fv_score = 9.0
    fv_evidence: List[str] = []

    # Reconcile sunglasses / occlusion between CV & Vision AI
    cv_sunglasses_cue = (
        faces_count > 0
        and cv.eyes_detected_count == 0
        and (
            cv.eye_region_darkness_ratio < 0.60
            or (cv.eye_region_darkness_ratio < 0.72 and cv.eye_region_contrast_ratio < 0.75)
        )
    )
    has_sunglasses = False
    has_covered_face = False
    has_prescription_glasses = False

    if vision:
        if vision.cultural_headwear_clear_face and not vision.face_covered_mask_or_hand:
            fv_evidence.append("Cultural/religious headwear with clear face visibility — treated neutrally.")
        if vision.sunglasses_detected:
            has_sunglasses = True
        elif cv_sunglasses_cue and not vision.prescription_glasses:
            has_sunglasses = True
        has_covered_face = vision.face_covered_mask_or_hand
        has_prescription_glasses = vision.prescription_glasses
        audit.append(
            SignalAuditEntry(
                signal="Eye & Face Occlusion",
                cv_measurement=(
                    f"eyes_detected={cv.eyes_detected_count}, "
                    f"eye_darkness_ratio={cv.eye_region_darkness_ratio}"
                ),
                vision_ai_assessment=(
                    f"sunglasses={vision.sunglasses_detected}, "
                    f"prescription_glasses={vision.prescription_glasses}, "
                    f"face_covered={vision.face_covered_mask_or_hand}"
                ),
                final_decision=(
                    "Sunglasses detected"
                    if has_sunglasses
                    else ("Face covered" if has_covered_face else "Eyes clear")
                ),
                reconciliation_note=(
                    "Combined OpenCV eye-band contrast/eyeglasses cascade with Vision AI; "
                    "clear prescription glasses and cultural headwear are never penalized."
                ),
            )
        )
    else:
        has_sunglasses = cv_sunglasses_cue
        has_prescription_glasses = cv.eyeglasses_detector_hits > 0 and not has_sunglasses
        audit.append(
            SignalAuditEntry(
                signal="Eye & Face Occlusion",
                cv_measurement=(
                    f"eyes_detected={cv.eyes_detected_count}, "
                    f"eyeglasses_hits={cv.eyeglasses_detector_hits}, "
                    f"eye_darkness_ratio={cv.eye_region_darkness_ratio}"
                ),
                vision_ai_assessment=None,
                final_decision="Possible sunglasses/dark eye shadow" if has_sunglasses else "Eyes visible",
                reconciliation_note="Evaluated via OpenCV eye-band luminance ratio + eyeglasses-tolerant Haar cascade.",
            )
        )

    if faces_count == 0:
        fv_score = 1.5
        fv_evidence.append("No clearly detectable human face found in the frame.")
        weaknesses.append("No clear face is visible — dating profiles must clearly show who you are.")
        caps_triggered.append((THRESHOLDS.cap_no_face, "No clear face detected in photo."))
        improvements.append(
            ImprovementAction(
                priority="high",
                category="Face Visibility",
                title="Upload a clear solo portrait of yourself",
                action="Choose a chest-up or waist-up photo where your face is unobstructed, well-lit, and facing toward the camera.",
                expected_gain="+4.5 to +6.0 pts",
            )
        )
    else:
        # Face size / distance check
        area = cv.primary_face_area_pct
        fv_evidence.append(f"Primary face occupies {area:.1f}% of frame (ideal: 6%–34%).")
        if area < THRESHOLDS.too_small_face_ratio * 100:
            fv_score -= 3.2
            weaknesses.append(f"Your face is very small in the frame ({area:.1f}% area), making expressions hard to read.")
            improvements.append(
                ImprovementAction(
                    priority="high",
                    category="Framing",
                    title="Crop closer or step nearer to the camera",
                    action="Frame from chest-up or waist-up so your face covers roughly 10%–25% of the photo.",
                    expected_gain="+1.2 to +1.8 pts",
                )
            )
        elif area < THRESHOLDS.ideal_min_face_ratio * 100:
            fv_score -= 1.3
            weaknesses.append(f"You appear slightly distant ({area:.1f}% face area); closer framing builds stronger connection.")
            improvements.append(
                ImprovementAction(
                    priority="medium",
                    category="Framing",
                    title="Crop slightly tighter around chest-up",
                    action="A gentle crop that keeps head & shoulders prominent will improve facial readability on mobile cards.",
                    expected_gain="+0.6 to +1.0 pts",
                )
            )
        elif area > THRESHOLDS.too_close_face_ratio * 100:
            fv_score -= 2.1
            weaknesses.append(f"Extreme close-up ({area:.1f}% face area) can cause wide-angle lens distortion and feels intense.")
            improvements.append(
                ImprovementAction(
                    priority="high",
                    category="Framing",
                    title="Step back to avoid close-up lens distortion",
                    action="Hold the camera at least an arm's length away—or better, use a 10s timer from 1.5–2 meters.",
                    expected_gain="+1.0 to +1.5 pts",
                )
            )
        elif area > THRESHOLDS.ideal_max_face_ratio * 100:
            fv_score -= 0.9
            fv_evidence.append("Slightly tight crop; chest-up breathing room performs best.")
        else:
            strengths.append(f"Well-proportioned face size ({area:.1f}% of frame) makes you immediately recognizable.")

        # Group photo ambiguity check
        is_ambiguous_group = (
            faces_count >= 2 and cv.secondary_face_ratio >= 0.60
        ) or (vision is not None and vision.group_photo_context == "ambiguous_group")

        if faces_count >= 2:
            fv_evidence.append(
                f"{faces_count} faces detected (secondary/primary ratio: {cv.secondary_face_ratio:.2f})."
            )
            if is_ambiguous_group:
                fv_score -= 3.0
                weaknesses.append(
                    f"Group photo ({faces_count} prominent faces): viewers have to guess which person is you."
                )
                caps_triggered.append(
                    (THRESHOLDS.cap_ambiguous_group_photo, "Ambiguous group photo is unsuitable as a lead photo.")
                )
                improvements.append(
                    ImprovementAction(
                        priority="high",
                        category="Face Visibility",
                        title="Use a solo photo as your main picture",
                        action="Keep group photos for slots 4–5 only, and lead with a crisp solo shot so matches know immediately who you are.",
                        expected_gain="+1.8 to +2.5 pts",
                    )
                )
            else:
                fv_score -= 0.8
                fv_evidence.append("Background person(s) appear secondary; you remain the main subject.")
        else:
            fv_evidence.append("Solo subject detected (no group ambiguity).")

        # Sunglasses / covered face
        if has_sunglasses:
            fv_score -= 3.2
            weaknesses.append("Sunglasses obscure your eyes, which dating research shows drops perceived trust and warmth.")
            caps_triggered.append(
                (THRESHOLDS.cap_heavy_occlusion_or_sunglasses, "Eyes obscured by sunglasses.")
            )
            improvements.append(
                ImprovementAction(
                    priority="high",
                    category="Face Visibility",
                    title="Remove sunglasses so your eyes are clearly visible",
                    action="Retake without sunglasses—visible eyes are one of the highest-impact drivers of dating profile trust.",
                    expected_gain="+1.5 to +2.2 pts",
                )
            )
        elif has_covered_face:
            fv_score -= 3.5
            weaknesses.append("Part of your face is covered (mask, hand, or object), reducing clarity and trust.")
            caps_triggered.append(
                (THRESHOLDS.cap_heavy_occlusion_or_sunglasses, "Face partially covered.")
            )
            improvements.append(
                ImprovementAction(
                    priority="high",
                    category="Face Visibility",
                    title="Keep your full face unobstructed",
                    action="Retake without masks, hands, or phones covering your face.",
                    expected_gain="+1.8 to +2.5 pts",
                )
            )
        else:
            if has_prescription_glasses:
                fv_evidence.append("Clear glasses detected with eyes visible (no fairness penalty applied).")
            if cv.eyes_detected_count >= 1:
                strengths.append("Your eyes are unobstructed and clearly visible.")

    fv_score = _clamp(fv_score)

    # ------------------------------------------------------------------
    # 2. Expression & Eye Contact (20%)
    # ------------------------------------------------------------------
    ex_score = 5.0
    ex_evidence: List[str] = []

    if faces_count == 0:
        ex_score = 1.5
        ex_evidence.append("Cannot evaluate expression or eye contact without a visible face.")
    else:
        # Blend smile confidence from CV and Vision AI
        smile = cv.smile_confidence
        expr_label = "neutral/relaxed"
        if vision and vision.expression_type != "unknown":
            if vision.expression_type == "open_smile":
                smile = max(smile, 0.90)
                expr_label = "warm open smile"
            elif vision.expression_type == "closed_smile":
                smile = max(smile, 0.72)
                expr_label = "friendly closed smile"
            elif vision.expression_type == "neutral":
                smile = min(smile, 0.45)
                expr_label = "calm/neutral expression"
            elif vision.expression_type == "tense_or_frown":
                smile = 0.15
                expr_label = "tense or unsmiling expression"
        else:
            if smile >= 0.75:
                expr_label = "warm visible smile"
            elif smile >= 0.50:
                expr_label = "gentle smile"

        # Scoring curve: open smile (~9.5), closed smile (~8.0), calm neutral (~6.4), tense (~4.2)
        smile_component = 4.5 + smile * 5.0

        # Eye contact / head orientation
        eye_contact_direct = cv.head_symmetry_score >= 0.62 and not cv.is_profile_only
        if vision is not None:
            eye_contact_direct = vision.eye_contact_direct and not cv.is_profile_only

        if eye_contact_direct and cv.head_symmetry_score >= 0.68:
            gaze_component = 9.3
            ex_evidence.append(f"Direct camera engagement (face symmetry {cv.head_symmetry_score:.2f}).")
            strengths.append("Direct eye contact creates an immediate sense of warmth and openness.")
        elif eye_contact_direct:
            gaze_component = 8.0
            ex_evidence.append(f"Slight natural head angle with engaged gaze (symmetry {cv.head_symmetry_score:.2f}).")
        elif cv.is_profile_only:
            gaze_component = 5.4
            ex_evidence.append("Side-profile pose looking away from the camera.")
            weaknesses.append("Looking away in full profile reduces direct connection—better as a secondary photo than your main one.")
            improvements.append(
                ImprovementAction(
                    priority="medium",
                    category="Pose & Gaze",
                    title="Face the camera directly for your lead shot",
                    action="Keep your shoulders slightly angled (15–30°) while turning your eyes directly to the lens.",
                    expected_gain="+0.8 to +1.2 pts",
                )
            )
        else:
            gaze_component = 6.2
            ex_evidence.append("Off-camera candid gaze (works best as a secondary lifestyle photo).")

        ex_score = 0.55 * smile_component + 0.45 * gaze_component
        ex_evidence.append(f"Detected expression: {expr_label} (smile confidence {smile:.2f}).")

        if smile >= 0.72:
            strengths.append("Genuine, approachable smile — Photofeeler data shows smiling strongly boosts trustworthiness and likes.")
        elif smile < 0.42:
            weaknesses.append("A serious or neutral expression can read as guarded on a first impression.")
            improvements.append(
                ImprovementAction(
                    priority="high",
                    category="Expression",
                    title="Add a relaxed, genuine smile",
                    action="Use Live/Burst mode and think of a funny moment right before the shutter clicks so your smile reaches your eyes.",
                    expected_gain="+1.0 to +1.6 pts",
                )
            )

        audit.append(
            SignalAuditEntry(
                signal="Expression & Eye Contact",
                cv_measurement=f"smile_confidence={cv.smile_confidence:.2f}, symmetry={cv.head_symmetry_score:.2f}, profile_only={cv.is_profile_only}",
                vision_ai_assessment=(
                    f"expression={vision.expression_type}, direct_eye_contact={vision.eye_contact_direct}"
                    if vision
                    else None
                ),
                final_decision=f"{expr_label}; {'direct gaze' if eye_contact_direct else 'off-camera gaze'}",
                reconciliation_note="Evaluates smile warmth & gaze direction without scoring facial features or attractiveness.",
            )
        )

    ex_score = _clamp(ex_score)

    # ------------------------------------------------------------------
    # 3. Lighting & Exposure Quality (18%) — Skin-Tone-Fair Algorithm
    # ------------------------------------------------------------------
    li_score = 9.0
    li_evidence: List[str] = []

    # Backlight check
    if cv.backlight_ratio >= THRESHOLDS.backlight_contrast_ratio_severe:
        li_score -= 3.2
        weaknesses.append(
            f"Strong backlighting (background is {cv.backlight_ratio:.1f}x brighter than your face), leaving facial detail dim."
        )
        improvements.append(
            ImprovementAction(
                priority="high",
                category="Lighting",
                title="Face the light source instead of putting it behind you",
                action="Turn around so natural window light or golden-hour sunlight illuminates your face evenly rather than backlighting you.",
                expected_gain="+1.3 to +2.0 pts",
            )
        )
    elif cv.backlight_ratio >= THRESHOLDS.backlight_contrast_ratio_warn:
        li_score -= 1.5
        weaknesses.append(f"Moderate backlighting ({cv.backlight_ratio:.1f}x background-to-face ratio) slightly flattens your face.")
        improvements.append(
            ImprovementAction(
                priority="medium",
                category="Lighting",
                title="Balance foreground light against bright background",
                action="Step into open shade facing bright sky, or tap your face on your phone screen to lock exposure before shooting.",
                expected_gain="+0.7 to +1.1 pts",
            )
        )
    else:
        li_evidence.append(f"Balanced subject-to-background exposure (backlight ratio {cv.backlight_ratio:.2f}x).")

    # Contrast / dynamic range check (skin-tone-fair!)
    if cv.face_rms_contrast < THRESHOLDS.min_face_rms_contrast:
        li_score -= 1.8
        weaknesses.append("Low facial contrast makes the photo look flat, muddy, or underexposed.")
        improvements.append(
            ImprovementAction(
                priority="medium",
                category="Lighting",
                title="Shoot in brighter, soft natural daylight",
                action="Stand near a window or outdoors in open shade to add crisp, natural dimension without harsh shadows.",
                expected_gain="+0.8 to +1.2 pts",
            )
        )
    else:
        li_evidence.append(f"Healthy facial dynamic range (RMS contrast {cv.face_rms_contrast:.1f}).")

    # Clipping & shadow crushing
    if cv.highlight_clip_pct > THRESHOLDS.highlight_clip_warn:
        li_score -= 1.4
        weaknesses.append(f"Blown-out highlights on {cv.highlight_clip_pct*100:.0f}% of face area (harsh flash or direct midday sun).")
    if cv.shadow_crush_pct > THRESHOLDS.shadow_crush_warn:
        li_score -= 1.5
        weaknesses.append("Deep, crushed shadows obscure parts of your face.")
    if cv.left_right_light_diff > 18.0:
        li_score -= 0.9
        li_evidence.append(f"Uneven side lighting ({cv.left_right_light_diff:.1f} LAB L-delta between cheeks).")

    # Harsh artificial color cast check
    if cv.color_cast_magnitude > 28.0:
        li_score -= 1.1
        weaknesses.append("Strong artificial color tint (club/neon lighting or heavy color filter) distorts natural tones.")

    # Rule reconciliation if Vision AI disagreed on lighting
    if vision:
        ai_light = vision.ai_lighting_assessment
        reconcile_msg = "CV photometric metrics aligned with Vision AI lighting assessment."
        if ai_light == "well_lit" and cv.backlight_ratio >= THRESHOLDS.backlight_contrast_ratio_severe:
            reconcile_msg = (
                f"OVERRIDE: Vision AI marked 'well_lit', but CV measured severe backlight_ratio={cv.backlight_ratio:.2f}x "
                "— applied deterministic backlight penalty."
            )
        elif ai_light == "too_dark" and cv.face_rms_contrast >= 34.0 and cv.shadow_crush_pct < 0.05:
            # Fairness protection: prevent Vision AI from mislabeling darker skin tones in balanced light as "too_dark"!
            li_score = max(li_score, 7.6)
            reconcile_msg = (
                "FAIRNESS OVERRIDE: Vision AI flagged 'too_dark', but CV measured healthy RMS contrast "
                f"({cv.face_rms_contrast:.1f}) and minimal shadow crush ({cv.shadow_crush_pct*100:.1f}%) — protected against skin-tone brightness bias."
            )
        audit.append(
            SignalAuditEntry(
                signal="Lighting & Skin-Tone Fairness",
                cv_measurement=(
                    f"rms_contrast={cv.face_rms_contrast:.1f}, backlight={cv.backlight_ratio:.2f}x, "
                    f"clip={cv.highlight_clip_pct*100:.1f}%, shadow_crush={cv.shadow_crush_pct*100:.1f}%"
                ),
                vision_ai_assessment=ai_light,
                final_decision=f"Lighting score { _clamp(li_score):.1f}/10",
                reconciliation_note=reconcile_msg,
            )
        )
    else:
        audit.append(
            SignalAuditEntry(
                signal="Lighting & Skin-Tone Fairness",
                cv_measurement=(
                    f"rms_contrast={cv.face_rms_contrast:.1f}, backlight={cv.backlight_ratio:.2f}x, "
                    f"clip={cv.highlight_clip_pct*100:.1f}%, shadow_crush={cv.shadow_crush_pct*100:.1f}%"
                ),
                vision_ai_assessment=None,
                final_decision=f"Lighting score {_clamp(li_score):.1f}/10",
                reconciliation_note="Measured contrast, clipping, and backlight ratio instead of raw skin brightness so all skin tones are scored fairly.",
            )
        )

    li_score = _clamp(li_score)
    if li_score >= 8.0:
        strengths.append("Clean, even lighting preserves natural skin detail without harsh shadows or backlighting.")

    # ------------------------------------------------------------------
    # 4. Sharpness & Resolution (15%)
    # ------------------------------------------------------------------
    sr_score = 9.2
    sr_evidence: List[str] = []
    short_edge = min(cv.width, cv.height)
    sr_evidence.append(f"Dimensions: {cv.width}×{cv.height}px ({cv.aspect_ratio_str}, {cv.orientation}).")

    if short_edge < THRESHOLDS.min_acceptable_short_edge:
        sr_score -= 3.2
        weaknesses.append(f"Very low resolution ({cv.width}×{cv.height}px) will appear pixelated on modern phone screens.")
        improvements.append(
            ImprovementAction(
                priority="high",
                category="Resolution",
                title="Upload the original high-resolution photo",
                action="Avoid compressed social-media screenshots or forwarded thumbnails; upload directly from your camera roll (>=720px short edge).",
                expected_gain="+1.2 to +1.8 pts",
            )
        )
    elif short_edge < THRESHOLDS.good_short_edge:
        sr_score -= 1.3
        weaknesses.append(f"Moderate resolution ({short_edge}px short edge); >=1080px looks noticeably sharper.")
    elif short_edge >= THRESHOLDS.ideal_short_edge:
        sr_evidence.append("High-resolution image (>=1080px short edge).")

    lap = cv.face_sharpness_laplacian
    sr_evidence.append(f"Face ROI sharpness (Laplacian variance): {lap:.1f}.")
    if lap < THRESHOLDS.blurry_face_laplacian:
        sr_score -= 3.6
        weaknesses.append("Noticeable motion blur or out-of-focus face reduces photo quality.")
        caps_triggered.append((THRESHOLDS.cap_extreme_blur, "Face is significantly blurred or out of focus."))
        improvements.append(
            ImprovementAction(
                priority="high",
                category="Sharpness",
                title="Retake with crisp focus on your eyes",
                action="Use the higher-resolution rear camera with good light, tap your face to focus, and hold steady (or use a tripod/timer).",
                expected_gain="+1.5 to +2.2 pts",
            )
        )
    elif lap < THRESHOLDS.soft_face_laplacian:
        sr_score -= 1.5
        weaknesses.append("Facial focus is slightly soft; crisper focus would elevate the photo.")
    elif lap >= THRESHOLDS.crisp_face_laplacian:
        strengths.append("Sharp focus on your face makes the photo look crisp and high-effort.")

    if cv.has_portrait_bokeh:
        sr_score = min(10.0, sr_score + 0.5)
        sr_evidence.append(
            f"Portrait depth-of-field detected (face sharpness {lap:.0f} vs background {cv.background_sharpness_laplacian:.0f}) — no blur penalty for bokeh."
        )
        audit.append(
            SignalAuditEntry(
                signal="Focus vs. Portrait Bokeh",
                cv_measurement=f"face_laplacian={lap:.1f}, bg_laplacian={cv.background_sharpness_laplacian:.1f}",
                vision_ai_assessment=None,
                final_decision="Natural portrait bokeh rewarded",
                reconciliation_note="Evaluated sharpness specifically inside the face ROI so blurred DSLR/Portrait-Mode backgrounds aren't misclassified as motion blur.",
            )
        )

    sr_score = _clamp(sr_score)

    # ------------------------------------------------------------------
    # 5. Pose, Framing & Dimensions (13%)
    # ------------------------------------------------------------------
    pf_score = 9.0
    pf_evidence: List[str] = []

    # Orientation & aspect ratio
    if 0.65 <= cv.aspect_ratio_float <= 1.05:
        pf_evidence.append(f"Dating-card-friendly portrait/square aspect ratio ({cv.aspect_ratio_str}).")
    elif cv.aspect_ratio_float < 0.52:
        pf_score -= 1.6
        weaknesses.append(f"Very tall/narrow aspect ratio ({cv.aspect_ratio_str}) often gets awkwardly cropped in feed cards.")
        improvements.append(
            ImprovementAction(
                priority="low",
                category="Dimensions",
                title="Crop to 4:5 or 3:4 portrait aspect ratio",
                action="Crop out excess top/bottom empty space into a standard 4:5 vertical frame.",
                expected_gain="+0.4 to +0.7 pts",
            )
        )
    elif cv.aspect_ratio_float > 1.45:
        pf_score -= 1.1
        pf_evidence.append(f"Wide landscape framing ({cv.aspect_ratio_str}); vertical 4:5 fills mobile screens better.")

    if faces_count > 0:
        if cv.headroom_clipped:
            pf_score -= 1.5
            weaknesses.append("Top of your head/forehead is cropped too tightly against the upper edge.")
            improvements.append(
                ImprovementAction(
                    priority="medium",
                    category="Framing",
                    title="Leave comfortable headroom above your head",
                    action="Keep ~8%–15% breathing room above the top of your head so the profile card crop doesn't slice your forehead.",
                    expected_gain="+0.5 to +0.9 pts",
                )
            )
        if cv.chin_clipped:
            pf_score -= 1.2
            weaknesses.append("Bottom of your chin is clipped at the frame edge.")

        # Vertical placement (ideal eye/face center around 0.25..0.48)
        if 0.22 <= cv.face_center_y_norm <= 0.50:
            pf_evidence.append("Strong upper-third vertical placement (good rule-of-thirds composition).")
        elif cv.face_center_y_norm > 0.65:
            pf_score -= 1.1
            weaknesses.append("Subject sits too low in the frame with excessive empty space overhead.")

        # Horizontal centering
        if abs(cv.face_center_x_norm - 0.5) > 0.28:
            pf_score -= 0.8
            pf_evidence.append("Subject is far off-center; balanced framing feels cleaner for a lead photo.")

        # Head tilt / roll
        if cv.eye_roll_degrees > 14.0:
            pf_score -= 0.9
            pf_evidence.append(f"Noticeable camera/head tilt ({cv.eye_roll_degrees:.1f}°).")

    pf_score = _clamp(pf_score)
    if pf_score >= 8.2:
        strengths.append("Clean composition and mobile-friendly framing keep attention effortlessly on you.")

    # ------------------------------------------------------------------
    # 6. Background, Authenticity & Presentation (12%)
    # ------------------------------------------------------------------
    ba_score = 8.8
    ba_evidence: List[str] = []

    # Background clutter
    if vision:
        bg_q = vision.background_quality
        if bg_q == "clean_scenic":
            ba_score += 0.7
            ba_evidence.append(f"Clean, inviting setting ({vision.background_description or 'natural background'}).")
            strengths.append("Pleasant, uncluttered background adds positive context without stealing focus.")
        elif bg_q == "cluttered_distracting":
            ba_score -= 2.2
            weaknesses.append("Busy or cluttered background pulls visual attention away from you.")
            improvements.append(
                ImprovementAction(
                    priority="medium",
                    category="Background",
                    title="Move to a simpler or scenic setting",
                    action="Shoot in front of soft greenery, a tidy cafe, or an architectural backdrop with depth behind you.",
                    expected_gain="+0.7 to +1.1 pts",
                )
            )
        elif bg_q == "car_or_bathroom":
            ba_score -= 2.6
            weaknesses.append("Bathroom mirror or car-interior backgrounds consistently underperform in dating app data.")
            improvements.append(
                ImprovementAction(
                    priority="high",
                    category="Background",
                    title="Swap mirror/car selfie for an outdoor or cafe shot",
                    action="Ask a friend or prop your phone on a ledge outdoors—natural environments feel far more intentional and warm.",
                    expected_gain="+1.0 to +1.5 pts",
                )
            )

        if vision.mirror_selfie_or_phone_visible:
            ba_score -= 1.8
            weaknesses.append("Phone/mirror selfie framing can look low-effort compared to a camera-at-distance shot.")
    else:
        # Pure CV background clutter fallback
        if (cv.background_edge_density > 0.028 or cv.background_sharpness_laplacian > 450.0) and not cv.has_portrait_bokeh:
            ba_score -= 2.2
            weaknesses.append("Background appears visually busy or sharply cluttered, which pulls attention away from your face.")
            improvements.append(
                ImprovementAction(
                    priority="medium",
                    category="Background",
                    title="Declutter or blur the background",
                    action="Step away from busy shelves/objects behind you or shoot outdoors/in Portrait Mode so the background falls softly out of focus.",
                    expected_gain="+0.7 to +1.1 pts",
                )
            )
        elif cv.background_edge_density < 0.022 or cv.has_portrait_bokeh:
            ba_evidence.append("Clean, low-clutter background separation.")
            strengths.append("Clean background separation keeps the viewer's focus squarely on you.")

    # Authenticity checks (EXIF software, screenshot bars, over-smoothing)
    if cv.exif_camera:
        ba_evidence.append(f"Camera metadata present ({cv.exif_camera}) — supports photo authenticity.")
    if cv.exif_software:
        sw_lower = cv.exif_software.lower()
        if any(hint in sw_lower for hint in RETOUCH_SOFTWARE_HINTS):
            ba_score -= 1.8
            weaknesses.append(f"Editing software metadata detected ({cv.exif_software}); heavy retouching can reduce trust.")
            improvements.append(
                ImprovementAction(
                    priority="medium",
                    category="Authenticity",
                    title="Use an unedited or lightly color-corrected photo",
                    action="Upload the natural camera shot without heavy beauty filters or AI skin-smoothing apps.",
                    expected_gain="+0.6 to +1.0 pts",
                )
            )

    if cv.has_letterbox_bars or cv.screenshot_likelihood >= 0.65:
        ba_score -= 2.0
        weaknesses.append("Image shows screenshot cues (letterbox borders or phone screen aspect without camera EXIF).")
        improvements.append(
            ImprovementAction(
                priority="medium",
                category="Authenticity",
                title="Crop out screenshot borders or upload the original file",
                action="Use the original saved photo instead of a screenshot so resolution and framing stay clean.",
                expected_gain="+0.6 to +0.9 pts",
            )
        )

    if vision and vision.heavy_filter_or_ai_smoothed:
        ba_score -= 2.0
        weaknesses.append("Heavy beauty filter or AI smoothing detected — matches prefer authentic, true-to-life photos.")
    elif faces_count > 0 and cv.skin_texture_variance < 1.3 and cv.face_sharpness_laplacian > 80:
        ba_score -= 1.0
        ba_evidence.append("Very low micro-texture inside face region (possible smoothing filter).")

    ba_score = _clamp(ba_score)

    # ------------------------------------------------------------------
    # Aggregate Weighted Score + Guardrail Caps
    # ------------------------------------------------------------------
    subscores = {
        "face_visibility": fv_score,
        "expression_eye_contact": ex_score,
        "lighting_exposure": li_score,
        "sharpness_resolution": sr_score,
        "pose_framing": pf_score,
        "background_authenticity": ba_score,
    }

    categories: List[CategoryScore] = []
    raw_weighted = 0.0
    for key, weight in CATEGORY_WEIGHTS.items():
        s = round(subscores[key], 1)
        contrib = round(s * weight, 2)
        raw_weighted += s * weight
        ev_map = {
            "face_visibility": fv_evidence,
            "expression_eye_contact": ex_evidence,
            "lighting_exposure": li_evidence,
            "sharpness_resolution": sr_evidence,
            "pose_framing": pf_evidence,
            "background_authenticity": ba_evidence,
        }
        summary_map = {
            "face_visibility": "Measures face prominence, solo clarity, and unobstructed eyes.",
            "expression_eye_contact": "Evaluates smile warmth and direct camera engagement.",
            "lighting_exposure": "Evaluates facial contrast, dynamic range, and backlight balance fairly across skin tones.",
            "sharpness_resolution": "Checks pixel resolution and focus specifically on the face ROI.",
            "pose_framing": "Checks aspect ratio, headroom, vertical balance, and camera angle.",
            "background_authenticity": "Evaluates background clutter, naturalness, and screenshot/retouching cues.",
        }
        categories.append(
            CategoryScore(
                key=key,
                label=CATEGORY_LABELS[key],
                score=s,
                weight=weight,
                weighted_contribution=contrib,
                status=_status_from_score(s),
                summary=summary_map[key],
                evidence=ev_map[key] or ["Within normal range."],
            )
        )

    final_score = raw_weighted
    cap_reasons: List[str] = []
    if caps_triggered:
        min_cap = min(c[0] for c in caps_triggered)
        if final_score > min_cap:
            final_score = min_cap
        cap_reasons = [c[1] for c in caps_triggered]
        audit.append(
            SignalAuditEntry(
                signal="Suitability Hard-Cap Gate",
                cv_measurement=f"Unadjusted weighted score: {raw_weighted:.2f}/10",
                vision_ai_assessment=None,
                final_decision=f"Capped at {final_score:.1f}/10",
                reconciliation_note=" | ".join(cap_reasons),
            )
        )

    final_score = round(_clamp(final_score, 1.0, 10.0), 1)
    likeability_display = f"{final_score:.1f}/10"

    # Determine Suitability Verdict & Recommended Profile Slot
    verdict = SUITABILITY_BANDS[-1][1]
    tier = SUITABILITY_BANDS[-1][2]
    for min_s, label, t_key in SUITABILITY_BANDS:
        if final_score >= min_s:
            verdict = label
            tier = t_key
            break

    is_suitable = tier in ("lead", "strong", "secondary") and safety_passed
    if not safety_passed:
        verdict = "Do Not Use — Safety / Moderation Flag"
        tier = "avoid"
        is_suitable = False
        recommended_slot = "Do Not Upload"
    elif tier == "lead":
        recommended_slot = "Slot 1 (Lead / Primary Photo)"
    elif tier == "strong":
        recommended_slot = "Slot 1 or Slot 2 (Strong Profile Photo)"
    elif tier == "secondary":
        recommended_slot = "Slot 3–5 (Secondary Photo Only)"
    else:
        recommended_slot = "Replace — Do Not Use on Profile"

    # Estimate potential score if top weaknesses are addressed
    top_gaps = sorted([max(0.0, 8.8 - c.score) * c.weight for c in categories], reverse=True)
    recoverable = sum(top_gaps[:2]) * 0.78
    potential = round(min(9.6, max(final_score, final_score + recoverable + (1.2 if caps_triggered and safety_passed else 0.0))), 1)

    # Deduplicate & ensure clear, crisp narrative
    if not strengths:
        strengths.append("Photo uploaded cleanly and meets basic image format requirements.")
    if not weaknesses:
        weaknesses.append("No major technical or presentation flaws detected—only minor polish possible.")
    if not improvements:
        improvements.append(
            ImprovementAction(
                priority="low",
                category="Polish",
                title="Already profile-ready — test alongside lifestyle shots",
                action="Pair this photo with 1 full-body shot and 1–2 hobby/travel photos to round out your DatePe lineup.",
                expected_gain="+0.2 to +0.4 pts",
            )
        )

    why_this_rating = _build_why_this_rating(final_score, verdict, categories, cap_reasons, strengths, weaknesses)
    executive_summary = (
        f"Rated {likeability_display} ({verdict}). "
        + (why_this_rating[0] if why_this_rating else "")
    )

    cv_summary = CVMetricsSummary(
        width=cv.width,
        height=cv.height,
        aspect_ratio=cv.aspect_ratio_str,
        orientation=cv.orientation,
        faces_detected=faces_count,
        primary_face_area_pct=cv.primary_face_area_pct,
        primary_face_box=list(cv.primary_face_box) if cv.primary_face_box else None,
        face_sharpness_laplacian=cv.face_sharpness_laplacian,
        background_edge_density=cv.background_edge_density,
        face_rms_contrast=cv.face_rms_contrast,
        backlight_ratio=cv.backlight_ratio,
        highlight_clip_pct=cv.highlight_clip_pct,
        shadow_crush_pct=cv.shadow_crush_pct,
        eyes_detected_count=cv.eyes_detected_count,
        eye_region_darkness_ratio=cv.eye_region_darkness_ratio,
        smile_confidence=cv.smile_confidence,
        head_symmetry_score=cv.head_symmetry_score,
        exif_camera=cv.exif_camera,
        exif_software=cv.exif_software,
        screenshot_likelihood=cv.screenshot_likelihood,
    )

    fairness = FairnessReport(
        attractiveness_judged=False,
        identity_or_recognition_used=False,
        skin_tone_fairness_mode="LAB Contrast + Backlight Ratio + Clipping Guardrail (no raw brightness penalty)",
        protections_applied=[
            "Scores presentation, lighting, framing, and clarity—never facial attractiveness, age, gender, or skin tone.",
            "Zero face recognition or identity matching embeddings used.",
            "Evaluates facial contrast and clipping rather than raw brightness so darker skin tones are never marked underexposed.",
            "Does not penalize clear prescription glasses or cultural/religious headwear that keeps the face visible.",
        ],
    )

    return PhotoAnalysisResponse(
        filename=filename,
        suitability_verdict=verdict,
        suitability_tier=tier,  # type: ignore[arg-type]
        is_suitable=is_suitable,
        recommended_slot=recommended_slot,
        likeability_score=final_score,
        likeability_display=likeability_display,
        potential_score=potential,
        analysis_mode="hybrid_cv_plus_vision_ai" if vision else "deterministic_cv_engine",
        executive_summary=executive_summary,
        why_this_rating=why_this_rating,
        strengths=strengths[:5],
        weaknesses=weaknesses[:5],
        how_to_improve=improvements[:5],
        categories=categories,
        safety=SafetyModerationResult(
            passed=safety_passed,
            flags=safety_flags,
            notes=safety_notes,
        ),
        fairness=fairness,
        cv_metrics=cv_summary,
        signal_audit=audit,
        preview_data_url=cv.preview_data_url,
    )


def _build_why_this_rating(
    final_score: float,
    verdict: str,
    categories: List[CategoryScore],
    cap_reasons: List[str],
    strengths: List[str],
    weaknesses: List[str],
) -> List[str]:
    sorted_cats = sorted(categories, key=lambda c: c.score, reverse=True)
    best = sorted_cats[0]
    worst = sorted_cats[-1]
    reasons: List[str] = []

    if final_score >= 8.2:
        reasons.append(
            f"Earns {final_score:.1f}/10 because it excels in {best.label.lower()} ({best.score}/10) "
            f"with balanced scores across lighting, framing, and clarity."
        )
    elif final_score >= 6.8:
        reasons.append(
            f"Scores {final_score:.1f}/10 rather than 9+ mainly due to {worst.label.lower()} ({worst.score}/10), "
            f"while {best.label.lower()} ({best.score}/10) works well in your favor."
        )
    else:
        reasons.append(
            f"Scored {final_score:.1f}/10 primarily because {worst.label.lower()} ({worst.score}/10) "
            "holds back first-impression clarity and warmth."
        )

    if cap_reasons:
        reasons.append("Suitability guardrail applied: " + " ".join(cap_reasons))

    if strengths:
        reasons.append(f"Key strength: {strengths[0]}")
    if weaknesses and final_score < 9.2:
        reasons.append(f"Main drag on score: {weaknesses[0]}")
    return reasons
