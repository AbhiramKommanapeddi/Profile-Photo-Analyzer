"""FastAPI backend for DatePe Profile Photo Analyzer."""

from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import CATEGORY_LABELS, CATEGORY_WEIGHTS, SUITABILITY_BANDS
from .cv_analyzer import CVAnalyzer
from .lineup_ranker import rank_lineup
from .schemas import LineupComparisonResponse, PhotoAnalysisResponse
from .scoring_engine import score_photo
from .vision_ai import extract_vision_signals

app = FastAPI(
    title="DatePe Profile Photo Analyzer API",
    description="Hybrid deterministic CV + optional Vision AI dating profile photo analyzer by Ruvox Technologies.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

cv_analyzer = CVAnalyzer()

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "service": "datepe-photo-analyzer"}


@app.get("/api/rubric")
def get_rubric() -> dict:
    return {
        "weights": [
            {"key": k, "label": CATEGORY_LABELS[k], "weight": w}
            for k, w in CATEGORY_WEIGHTS.items()
        ],
        "suitability_bands": [
            {"min_score": m, "label": lbl, "tier": tier}
            for m, lbl, tier in SUITABILITY_BANDS
        ],
        "fairness_principles": [
            "Rates photo quality and presentation only — never physical attractiveness, skin tone, gender, age, or identity.",
            "Zero face recognition or identity tracking.",
            "Skin-tone-fair lighting evaluation using LAB contrast, highlight clipping, and backlight ratios.",
            "Clear prescription glasses and cultural/religious headwear with visible face are never penalized.",
        ],
    }


def _analyze_single_bytes(
    filename: str,
    content: bytes,
    mime_type: str,
    ai_provider: Optional[str],
    api_key: Optional[str],
) -> PhotoAnalysisResponse:
    if not content:
        raise HTTPException(status_code=400, detail=f"Empty file uploaded: {filename}")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File {filename} exceeds 15 MB limit.")
    try:
        cv_result = cv_analyzer.analyze_bytes(content)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not decode image '{filename}'. Please upload a valid JPG, PNG, or WebP image. ({exc})",
        ) from exc

    vision_signals = extract_vision_signals(
        image_bytes=content,
        mime_type=mime_type or "image/jpeg",
        provider=ai_provider,
        api_key=api_key,
    )
    return score_photo(filename=filename, cv=cv_result, vision=vision_signals)


@app.post("/api/analyze", response_model=PhotoAnalysisResponse)
async def analyze_photo(
    file: UploadFile = File(...),
    ai_provider: Optional[str] = Form(default=None),
    api_key: Optional[str] = Form(default=None),
) -> PhotoAnalysisResponse:
    content = await file.read()
    return _analyze_single_bytes(
        filename=file.filename or "uploaded_photo.jpg",
        content=content,
        mime_type=file.content_type or "image/jpeg",
        ai_provider=ai_provider,
        api_key=api_key,
    )


@app.post("/api/analyze-lineup", response_model=LineupComparisonResponse)
async def analyze_lineup(
    files: List[UploadFile] = File(...),
    ai_provider: Optional[str] = Form(default=None),
    api_key: Optional[str] = Form(default=None),
) -> LineupComparisonResponse:
    if len(files) < 2 or len(files) > 5:
        raise HTTPException(
            status_code=400,
            detail="Please upload between 2 and 5 photos (3 recommended for the bonus lineup comparison).",
        )
    analyses: List[PhotoAnalysisResponse] = []
    for f in files:
        content = await f.read()
        analyses.append(
            _analyze_single_bytes(
                filename=f.filename or "photo.jpg",
                content=content,
                mime_type=f.content_type or "image/jpeg",
                ai_provider=ai_provider,
                api_key=api_key,
            )
        )
    return rank_lineup(analyses)


# Serve built React frontend when present (for single-service / Vercel fallback)
_FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _FRONTEND_DIST.is_dir():
    _ASSETS_DIR = _FRONTEND_DIST / "assets"
    if _ASSETS_DIR.is_dir():
        app.mount("/assets", StaticFiles(directory=str(_ASSETS_DIR)), name="assets")

    @app.get("/")
    def serve_index() -> FileResponse:
        return FileResponse(str(_FRONTEND_DIST / "index.html"))

    @app.get("/{full_path:path}")
    def serve_spa_fallback(full_path: str) -> FileResponse:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        candidate = _FRONTEND_DIST / full_path
        if candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(_FRONTEND_DIST / "index.html"))
