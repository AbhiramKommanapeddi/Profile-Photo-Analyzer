"""Stage 2: Optional Vision AI Semantic Extractor (Gemini or OpenAI).

Extracts high-level semantic context (sunglasses vs. prescription glasses,
mirror selfie, background scene clutter, heavy filter, safety flags) using
strict fairness constraints—never rating attractiveness, race, gender, or age.
Always cross-checked and reconciled by Stage 3 (scoring_engine.py).
"""

from dataclasses import dataclass, field
import base64
import json
import os
from typing import Any, Dict, List, Optional


VISION_PROMPT = """You are a photo presentation & technical quality auditor for a dating app (DatePe).
Analyze ONLY photo presentation, visibility, lighting, framing, background, authenticity, and safety.
STRICT FAIRNESS RULES:
- NEVER judge, comment on, or score a person's physical attractiveness, facial structure, weight, skin tone, race, ethnicity, gender, or age.
- Do NOT penalize cultural or religious headwear (e.g., hijab, turban) if the face and eyes remain clearly visible.
- Do NOT penalize clear prescription glasses; only flag opaque sunglasses or reflections hiding the eyes.

Return ONLY valid JSON with these exact keys:
{
  "sunglasses_detected": boolean,
  "prescription_glasses": boolean,
  "face_covered_mask_or_hand": boolean,
  "cultural_headwear_clear_face": boolean,
  "expression_type": "open_smile" | "closed_smile" | "neutral" | "tense_or_frown" | "unknown",
  "eye_contact_direct": boolean,
  "mirror_selfie_or_phone_visible": boolean,
  "group_photo_context": "solo" | "clear_main_subject" | "ambiguous_group" | "no_person",
  "background_quality": "clean_scenic" | "neutral" | "cluttered_distracting" | "car_or_bathroom",
  "background_description": string,
  "heavy_filter_or_ai_smoothed": boolean,
  "safety_flags": string[],
  "ai_lighting_assessment": "well_lit" | "slightly_uneven" | "backlit_or_harsh" | "too_dark"
}
Allowed safety_flags values (empty list if safe): "explicit_nudity", "weapons_or_violence", "underage_subject", "hate_symbol", "visible_sensitive_pii", "meme_or_text_only".
"""


@dataclass
class VisionSemanticSignals:
    provider: str
    sunglasses_detected: bool = False
    prescription_glasses: bool = False
    face_covered_mask_or_hand: bool = False
    cultural_headwear_clear_face: bool = False
    expression_type: str = "unknown"
    eye_contact_direct: bool = True
    mirror_selfie_or_phone_visible: bool = False
    group_photo_context: str = "solo"
    background_quality: str = "neutral"
    background_description: str = ""
    heavy_filter_or_ai_smoothed: bool = False
    safety_flags: List[str] = field(default_factory=list)
    ai_lighting_assessment: str = "well_lit"


def extract_vision_signals(
    image_bytes: bytes,
    mime_type: str = "image/jpeg",
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Optional[VisionSemanticSignals]:
    """Call Gemini or OpenAI Vision if credentials exist; otherwise return None."""
    resolved_provider = (provider or "").strip().lower()
    gemini_key = api_key if resolved_provider == "gemini" and api_key else os.getenv("GEMINI_API_KEY")
    openai_key = api_key if resolved_provider == "openai" and api_key else os.getenv("OPENAI_API_KEY")

    if not resolved_provider:
        if gemini_key:
            resolved_provider = "gemini"
        elif openai_key:
            resolved_provider = "openai"
        else:
            return None

    if resolved_provider == "gemini" and gemini_key:
        return _call_gemini(image_bytes, mime_type, gemini_key)
    if resolved_provider == "openai" and openai_key:
        return _call_openai(image_bytes, mime_type, openai_key)
    return None


def _parse_json_payload(raw_text: str) -> Optional[Dict[str, Any]]:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = [ln for ln in lines if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except Exception:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except Exception:
                return None
        return None


def _to_signals(provider: str, data: Dict[str, Any]) -> VisionSemanticSignals:
    return VisionSemanticSignals(
        provider=provider,
        sunglasses_detected=bool(data.get("sunglasses_detected", False)),
        prescription_glasses=bool(data.get("prescription_glasses", False)),
        face_covered_mask_or_hand=bool(data.get("face_covered_mask_or_hand", False)),
        cultural_headwear_clear_face=bool(data.get("cultural_headwear_clear_face", False)),
        expression_type=str(data.get("expression_type", "unknown")),
        eye_contact_direct=bool(data.get("eye_contact_direct", True)),
        mirror_selfie_or_phone_visible=bool(data.get("mirror_selfie_or_phone_visible", False)),
        group_photo_context=str(data.get("group_photo_context", "solo")),
        background_quality=str(data.get("background_quality", "neutral")),
        background_description=str(data.get("background_description", "")),
        heavy_filter_or_ai_smoothed=bool(data.get("heavy_filter_or_ai_smoothed", False)),
        safety_flags=[str(f) for f in (data.get("safety_flags") or [])],
        ai_lighting_assessment=str(data.get("ai_lighting_assessment", "well_lit")),
    )


def _call_gemini(image_bytes: bytes, mime_type: str, api_key: str) -> Optional[VisionSemanticSignals]:
    import urllib.request

    try:
        b64 = base64.b64encode(image_bytes).decode("ascii")
        payload = json.dumps(
            {
                "contents": [
                    {
                        "parts": [
                            {"text": VISION_PROMPT},
                            {"inline_data": {"mime_type": mime_type or "image/jpeg", "data": b64}},
                        ]
                    }
                ],
                "generationConfig": {"temperature": 0.1},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = body["candidates"][0]["content"]["parts"][0]["text"]
        parsed = _parse_json_payload(text or "")
        if parsed:
            return _to_signals("gemini", parsed)
    except Exception:
        return None
    return None


def _call_openai(image_bytes: bytes, mime_type: str, api_key: str) -> Optional[VisionSemanticSignals]:
    import urllib.request

    try:
        b64 = base64.b64encode(image_bytes).decode("ascii")
        payload = json.dumps(
            {
                "model": "gpt-4o-mini",
                "temperature": 0.1,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": VISION_PROMPT},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{mime_type or 'image/jpeg'};base64,{b64}"},
                            },
                        ],
                    }
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"] or ""
        parsed = _parse_json_payload(content)
        if parsed:
            return _to_signals("openai", parsed)
    except Exception:
        return None
    return None
