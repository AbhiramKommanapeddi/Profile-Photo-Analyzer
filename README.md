# DatePe — Profile Photo Analyzer

**Ruvox Technologies · Frontend Engineer Assignment**

An end-to-end Profile Photo Analyzer built for **DatePe**. It evaluates a single uploaded dating profile photo across four required outputs (**Suitability Verdict**, **Likeability Rating out of 10**, **Clear Explanation of Why**, and **Concrete Actionable Improvements**), plus the **Bonus 3-Photo Lineup Ranker**.

---

## Architecture Overview

The analyzer uses a **3-Stage Hybrid Pipeline** (`Deterministic CV + Optional Vision AI + Rule Reconciliation`):

1. **Stage 1 — Deterministic Computer Vision (`backend/cv_analyzer.py`)**
   - Uses OpenCV (built-in Haar cascades for frontal/profile faces, eyeglasses-tolerant eyes, and smiles) + Pillow (EXIF metadata & orientation normalization) + NumPy.
   - Measures:
     - Resolution, aspect ratio, orientation, and screenshot/letterbox cues.
     - Face count, primary face area %, group-photo dominance ratio, headroom/chin clipping, and horizontal/vertical composition.
     - **Face-ROI Laplacian sharpness** (so portrait-mode/DSLR background bokeh is rewarded rather than penalized as blur).
     - **Skin-tone-fair lighting metrics** in perceptual LAB space: RMS contrast, highlight clipping %, shadow crushing %, and background-to-face backlight ratio (never raw skin brightness).
     - Eye-band luminance/contrast ratios (to distinguish dark sunglasses from clear prescription glasses).
     - Background Canny edge density and EXIF camera vs. retouching software tags.

2. **Stage 2 — Optional Vision AI Semantic Check (`backend/vision_ai.py`)**
   - Optionally calls Gemini (`gemini-2.0-flash`) or OpenAI (`gpt-4o-mini`) via user-supplied or environment API key for semantic context (sunglasses vs. prescription glasses, cultural headwear, mirror selfie, background clutter, safety/moderation flags).
   - Explicitly constrained to ignore attractiveness, skin tone, gender, age, race, or identity.
   - Works **100% offline/locally** out of the box when no API key is configured.

3. **Stage 3 — Rule Reconciliation & Scoring Engine (`backend/scoring_engine.py` + `backend/config.py`)**
   - Weighted rubric anchored in dating-photo studies (Photofeeler & Hinge):
     - **22%** Face Visibility & Clarity
     - **20%** Expression & Eye Contact
     - **18%** Lighting & Exposure Quality
     - **15%** Sharpness & Resolution
     - **13%** Pose, Framing & Dimensions
     - **12%** Background & Authenticity
   - Applies hard suitability caps (no face, safety/moderation flag, sunglasses occlusion, ambiguous group photo, extreme blur) and logs every CV-vs-AI reconciliation or fairness override in the **Signal Audit** panel.

4. **Bonus — 3-Photo Lineup Ranker (`backend/lineup_ranker.py`)**
   - Independently rates 3 uploaded photos of the same user out of 10 (with zero face recognition), ranks them most likeable first, assigns DatePe profile slots, and explains why `#1` beats `#2` and `#3`.

---

## Running Locally

### 1. Start the Backend (FastAPI)
From the project root (`c:\Users\abhik\Downloads\Profile Photo Analyzer`):
```powershell
uvicorn backend.main:app --reload --port 8000
```

### 2. Start the Frontend (React + Vite)
In a second terminal:
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

### 3. Run Automated Tests
```powershell
pytest -v
```
