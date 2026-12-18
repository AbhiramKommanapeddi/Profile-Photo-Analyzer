"""Stage 1: Deterministic Computer Vision & Image Quality Analyzer.

Uses OpenCV (built-in Haar cascades, Laplacian focus, Canny edge density, LAB
photometric metrics) and Pillow (EXIF metadata, orientation normalization).
Zero external network calls or face-recognition embeddings are used.
"""

from dataclasses import dataclass, field
import io
import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageOps


@dataclass
class RawCVResult:
    width: int
    height: int
    aspect_ratio_str: str
    aspect_ratio_float: float
    orientation: str
    faces: List[Tuple[int, int, int, int]] = field(default_factory=list)
    is_profile_only: bool = False
    primary_face_box: Optional[Tuple[int, int, int, int]] = None
    primary_face_area_pct: float = 0.0
    secondary_face_ratio: float = 0.0  # largest_other / primary
    headroom_clipped: bool = False
    chin_clipped: bool = False
    face_center_x_norm: float = 0.5
    face_center_y_norm: float = 0.4

    # Sharpness & Bokeh
    face_sharpness_laplacian: float = 0.0
    global_sharpness_laplacian: float = 0.0
    background_sharpness_laplacian: float = 0.0
    has_portrait_bokeh: bool = False

    # Skin-tone-fair lighting & color
    face_rms_contrast: float = 0.0
    backlight_ratio: float = 1.0
    highlight_clip_pct: float = 0.0
    shadow_crush_pct: float = 0.0
    left_right_light_diff: float = 0.0
    color_cast_magnitude: float = 0.0
    warmth_bias: float = 0.0

    # Eyes, Smile, Pose
    eyes_detected_count: int = 0
    eyeglasses_detector_hits: int = 0
    eye_region_darkness_ratio: float = 1.0
    eye_region_contrast_ratio: float = 1.0
    eye_roll_degrees: float = 0.0
    smile_confidence: float = 0.0
    head_symmetry_score: float = 0.5

    # Background & Authenticity
    background_edge_density: float = 0.0
    skin_texture_variance: float = 0.0
    has_letterbox_bars: bool = False
    screenshot_likelihood: float = 0.0
    exif_camera: Optional[str] = None
    exif_software: Optional[str] = None
    exif_present: bool = False
    preview_data_url: str = ""


class CVAnalyzer:
    """Stateless, deterministic computer vision extractor."""

    def __init__(self) -> None:
        base = cv2.data.haarcascades
        self.face_alt2 = cv2.CascadeClassifier(base + "haarcascade_frontalface_alt2.xml")
        self.face_default = cv2.CascadeClassifier(base + "haarcascade_frontalface_default.xml")
        self.profile_face = cv2.CascadeClassifier(base + "haarcascade_profileface.xml")
        self.eye_cascade = cv2.CascadeClassifier(base + "haarcascade_eye.xml")
        self.eye_glasses_cascade = cv2.CascadeClassifier(base + "haarcascade_eye_tree_eyeglasses.xml")
        self.smile_cascade = cv2.CascadeClassifier(base + "haarcascade_smile.xml")

    def analyze_bytes(self, image_bytes: bytes) -> RawCVResult:
        pil_img = Image.open(io.BytesIO(image_bytes))
        exif_info = self._extract_exif(pil_img)

        # Normalize EXIF orientation before pixel analysis
        pil_img = ImageOps.exif_transpose(pil_img)
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")

        orig_w, orig_h = pil_img.size
        preview_data_url = self._build_preview_data_url(pil_img)

        # Convert to OpenCV BGR (preserve full image for resolution check, work on max 1200px for speed)
        rgb_np = np.array(pil_img)
        bgr_full = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)

        scale = min(1.0, 1200.0 / max(orig_w, orig_h))
        if scale < 1.0:
            work_bgr = cv2.resize(
                bgr_full,
                (max(1, int(orig_w * scale)), max(1, int(orig_h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            work_bgr = bgr_full

        wh, ww = work_bgr.shape[:2]
        gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
        gray_eq = cv2.equalizeHist(gray)

        # Aspect ratio & orientation
        gcd_val = math.gcd(orig_w, orig_h) or 1
        ar_float = orig_w / max(1, orig_h)
        if orig_h > orig_w * 1.08:
            orientation = "portrait"
        elif orig_w > orig_h * 1.08:
            orientation = "landscape"
        else:
            orientation = "square"

        ar_str = self._friendly_aspect_ratio(orig_w, orig_h, gcd_val)

        # Detect faces
        faces, is_profile_only = self._detect_faces(gray_eq, ww, wh)

        # Map primary face back to original pixel coordinates too
        primary_face_work: Optional[Tuple[int, int, int, int]] = None
        primary_face_orig: Optional[Tuple[int, int, int, int]] = None
        primary_area_pct = 0.0
        secondary_ratio = 0.0
        headroom_clipped = False
        chin_clipped = False
        cx_norm, cy_norm = 0.5, 0.4

        if faces:
            # Primary face = largest area weighted gently toward center-upper third
            def face_rank_key(box: Tuple[int, int, int, int]) -> float:
                x, y, w, h = box
                area = w * h
                cx = (x + w / 2) / ww
                center_bonus = 1.15 - 0.3 * abs(cx - 0.5)
                return area * center_bonus

            faces_sorted = sorted(faces, key=face_rank_key, reverse=True)
            primary_face_work = faces_sorted[0]
            px, py, pw, ph = primary_face_work
            primary_area_pct = round((pw * ph) / max(1, ww * wh) * 100.0, 2)
            primary_face_orig = (
                int(px / scale),
                int(py / scale),
                int(pw / scale),
                int(ph / scale),
            )
            if len(faces_sorted) > 1:
                other_areas = [b[2] * b[3] for b in faces_sorted[1:]]
                secondary_ratio = round(max(other_areas) / max(1, pw * ph), 3)

            headroom_clipped = py <= int(0.015 * wh)
            chin_clipped = (py + ph) >= int(0.985 * wh)
            cx_norm = round((px + pw / 2) / ww, 3)
            cy_norm = round((py + ph / 2) / wh, 3)

        # Sharpness
        global_lap = float(cv2.Laplacian(cv2.resize(gray, (400, 400)), cv2.CV_64F).var())
        if primary_face_work is not None:
            px, py, pw, ph = primary_face_work
            face_gray = gray[py : py + ph, px : px + pw]
            face_norm = cv2.resize(face_gray, (200, 200), interpolation=cv2.INTER_AREA)
            face_lap = float(cv2.Laplacian(face_norm, cv2.CV_64F).var())
        else:
            face_lap = global_lap

        # Background sharpness & edge density
        bg_lap, bg_edge_density = self._analyze_background(work_bgr, gray, primary_face_work)
        has_bokeh = (
            primary_face_work is not None
            and face_lap > 95.0
            and bg_lap > 0.0
            and face_lap > bg_lap * 1.45
        )

        # Skin-tone-fair lighting & color analysis
        lighting = self._analyze_lighting(work_bgr, primary_face_work)

        # Eyes, Smile, Symmetry, Skin texture
        if primary_face_work is not None:
            eyes_metrics = self._analyze_eyes_and_smile(
                work_bgr, gray_eq, primary_face_work, is_profile_only
            )
        else:
            eyes_metrics = {
                "eyes_count": 0,
                "eyeglasses_hits": 0,
                "eye_darkness_ratio": 1.0,
                "eye_contrast_ratio": 1.0,
                "eye_roll_deg": 0.0,
                "smile_conf": 0.0,
                "symmetry": 0.0,
                "skin_texture": 0.0,
            }

        # Letterbox & screenshot heuristics
        has_bars, screenshot_prob = self._detect_screenshot_cues(
            work_bgr, orig_w, orig_h, ar_float, exif_info
        )

        faces_orig = [
            (int(x / scale), int(y / scale), int(w / scale), int(h / scale))
            for (x, y, w, h) in faces
        ]

        return RawCVResult(
            width=orig_w,
            height=orig_h,
            aspect_ratio_str=ar_str,
            aspect_ratio_float=round(ar_float, 3),
            orientation=orientation,
            faces=faces_orig,
            is_profile_only=is_profile_only,
            primary_face_box=primary_face_orig,
            primary_face_area_pct=primary_area_pct,
            secondary_face_ratio=secondary_ratio,
            headroom_clipped=headroom_clipped,
            chin_clipped=chin_clipped,
            face_center_x_norm=cx_norm,
            face_center_y_norm=cy_norm,
            face_sharpness_laplacian=round(face_lap, 1),
            global_sharpness_laplacian=round(global_lap, 1),
            background_sharpness_laplacian=round(bg_lap, 1),
            has_portrait_bokeh=has_bokeh,
            face_rms_contrast=round(lighting["face_rms_contrast"], 1),
            backlight_ratio=round(lighting["backlight_ratio"], 2),
            highlight_clip_pct=round(lighting["highlight_clip_pct"], 3),
            shadow_crush_pct=round(lighting["shadow_crush_pct"], 3),
            left_right_light_diff=round(lighting["left_right_diff"], 1),
            color_cast_magnitude=round(lighting["color_cast"], 1),
            warmth_bias=round(lighting["warmth_bias"], 1),
            eyes_detected_count=eyes_metrics["eyes_count"],
            eyeglasses_detector_hits=eyes_metrics["eyeglasses_hits"],
            eye_region_darkness_ratio=round(eyes_metrics["eye_darkness_ratio"], 2),
            eye_region_contrast_ratio=round(eyes_metrics["eye_contrast_ratio"], 2),
            eye_roll_degrees=round(eyes_metrics["eye_roll_deg"], 1),
            smile_confidence=round(eyes_metrics["smile_conf"], 2),
            head_symmetry_score=round(eyes_metrics["symmetry"], 2),
            background_edge_density=round(bg_edge_density, 3),
            skin_texture_variance=round(eyes_metrics["skin_texture"], 1),
            has_letterbox_bars=has_bars,
            screenshot_likelihood=round(screenshot_prob, 2),
            exif_camera=exif_info.get("camera"),
            exif_software=exif_info.get("software"),
            exif_present=exif_info.get("present", False),
            preview_data_url=preview_data_url,
        )

    def _detect_faces(
        self, gray_eq: np.ndarray, ww: int, wh: int
    ) -> Tuple[List[Tuple[int, int, int, int]], bool]:
        min_face = max(40, int(min(ww, wh) * 0.08))
        f1 = self.face_alt2.detectMultiScale(
            gray_eq, scaleFactor=1.1, minNeighbors=7, minSize=(min_face, min_face)
        )
        f2 = self.face_default.detectMultiScale(
            gray_eq, scaleFactor=1.12, minNeighbors=7, minSize=(min_face, min_face)
        )
        boxes: List[Tuple[int, int, int, int]] = []
        for arr in (f1, f2):
            if len(arr) > 0:
                boxes.extend([tuple(map(int, b)) for b in arr])

        merged = self._merge_overlapping_boxes(boxes, iou_thresh=0.32)
        if merged:
            # Filter out tiny background false positives (< 18% of largest face area)
            largest_area = max(b[2] * b[3] for b in merged)
            merged = [b for b in merged if (b[2] * b[3]) >= 0.18 * largest_area]
            return merged, False

        # Fallback: profile faces (left and flipped right)
        prof_boxes: List[Tuple[int, int, int, int]] = []
        p_left = self.profile_face.detectMultiScale(
            gray_eq, scaleFactor=1.1, minNeighbors=5, minSize=(min_face, min_face)
        )
        if len(p_left) > 0:
            prof_boxes.extend([tuple(map(int, b)) for b in p_left])

        flipped = cv2.flip(gray_eq, 1)
        p_right = self.profile_face.detectMultiScale(
            flipped, scaleFactor=1.1, minNeighbors=5, minSize=(min_face, min_face)
        )
        if len(p_right) > 0:
            for (x, y, w, h) in p_right:
                prof_boxes.append((ww - x - w, int(y), int(w), int(h)))

        merged_prof = self._merge_overlapping_boxes(prof_boxes, iou_thresh=0.32)
        return merged_prof, len(merged_prof) > 0

    @staticmethod
    def _merge_overlapping_boxes(
        boxes: List[Tuple[int, int, int, int]], iou_thresh: float = 0.32
    ) -> List[Tuple[int, int, int, int]]:
        if not boxes:
            return []
        # Sort by area descending
        sorted_b = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
        kept: List[Tuple[int, int, int, int]] = []
        for box in sorted_b:
            if all(CVAnalyzer._iou(box, k) < iou_thresh for k in kept):
                kept.append(box)
        return kept

    @staticmethod
    def _iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
        ax1, ay1, aw, ah = a
        bx1, by1, bw, bh = b
        ax2, ay2 = ax1 + aw, ay1 + ah
        bx2, by2 = bx1 + bw, by1 + bh
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        inter = (ix2 - ix1) * (iy2 - iy1)
        union = aw * ah + bw * bh - inter
        return inter / max(1, union)

    def _analyze_background(
        self,
        bgr: np.ndarray,
        gray: np.ndarray,
        face_box: Optional[Tuple[int, int, int, int]],
    ) -> Tuple[float, float]:
        h, w = gray.shape
        mask = np.ones((h, w), dtype=np.uint8)
        if face_box is not None:
            fx, fy, fw, fh = face_box
            # Exclude tight head region and lower torso so side/upper background stays visible
            hx1 = max(0, int(fx - 0.18 * fw))
            hx2 = min(w, int(fx + fw + 0.18 * fw))
            hy1 = max(0, int(fy - 0.25 * fh))
            hy2 = min(h, int(fy + 1.15 * fh))
            mask[hy1:hy2, hx1:hx2] = 0

            tx1 = max(0, int(fx - 0.45 * fw))
            tx2 = min(w, int(fx + fw + 0.45 * fw))
            ty1 = min(h, hy2)
            mask[ty1:h, tx1:tx2] = 0

        bg_pixels = int(np.sum(mask))
        if bg_pixels < 0.08 * h * w:
            # Tight portrait where face/torso fills most of frame -> background clutter is minimal
            return 0.0, 0.03

        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 55, 140)
        bg_edge_density = float(np.sum((edges > 0) & (mask == 1)) / bg_pixels)

        # Compute background sharpness via masked Laplacian variance
        lap = cv2.Laplacian(cv2.resize(gray, (400, 400)), cv2.CV_64F)
        mask_small = cv2.resize(mask, (400, 400), interpolation=cv2.INTER_NEAREST)
        bg_vals = lap[mask_small == 1]
        bg_lap = float(np.var(bg_vals)) if bg_vals.size > 20 else 0.0
        return bg_lap, bg_edge_density

    def _analyze_lighting(
        self, bgr: np.ndarray, face_box: Optional[Tuple[int, int, int, int]]
    ) -> Dict[str, float]:
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        L = lab[:, :, 0] * (100.0 / 255.0)  # 0..100 perceptual lightness
        A = lab[:, :, 1] - 128.0
        B = lab[:, :, 2] - 128.0
        h, w = L.shape

        if face_box is not None:
            fx, fy, fw, fh = face_box
            # Inner face oval crop
            ix1 = max(0, int(fx + 0.14 * fw))
            ix2 = min(w, int(fx + 0.86 * fw))
            iy1 = max(0, int(fy + 0.12 * fh))
            iy2 = min(h, int(fy + 0.90 * fh))
            face_L = L[iy1:iy2, ix1:ix2]

            # Outer background L
            bg_mask = np.ones((h, w), dtype=bool)
            bg_mask[max(0, fy - int(0.3 * fh)) : min(h, fy + int(2.5 * fh)), max(0, fx - int(0.5 * fw)) : min(w, fx + int(1.5 * fw))] = False
            bg_L = L[bg_mask] if np.sum(bg_mask) > 50 else L.flatten()

            # Left vs right cheek lighting balance
            mid_x = max(1, face_L.shape[1] // 2)
            left_mean = float(np.mean(face_L[:, :mid_x])) if face_L.size else 50.0
            right_mean = float(np.mean(face_L[:, mid_x:])) if face_L.size else 50.0
            lr_diff = abs(left_mean - right_mean)
        else:
            face_L = L[int(0.2 * h) : int(0.8 * h), int(0.2 * w) : int(0.8 * w)]
            bg_L = L.flatten()
            lr_diff = 0.0

        if face_L.size == 0:
            face_L = L

        # Skin-tone-fair metrics:
        # 1. RMS contrast on 0-255 scale equivalent (face_rms * 2.55)
        face_rms = float(np.std(face_L) * 2.55)
        # 2. Highlight clipping & true shadow crushing
        highlight_clip = float(np.mean(face_L > 96.0))
        shadow_crush = float(np.mean(face_L < 8.0))
        # 3. Backlight ratio: bright background vs face 65th percentile
        face_p65 = max(12.0, float(np.percentile(face_L, 65)))
        bg_p80 = float(np.percentile(bg_L, 80))
        backlight_ratio = bg_p80 / face_p65

        # Color cast magnitude (extreme green/magenta/blue artificial tint)
        mean_a = float(np.mean(A))
        mean_b = float(np.mean(B))
        color_cast = math.hypot(mean_a, mean_b)

        return {
            "face_rms_contrast": face_rms,
            "backlight_ratio": backlight_ratio,
            "highlight_clip_pct": highlight_clip,
            "shadow_crush_pct": shadow_crush,
            "left_right_diff": lr_diff,
            "color_cast": color_cast,
            "warmth_bias": mean_b,
        }

    def _analyze_eyes_and_smile(
        self,
        bgr: np.ndarray,
        gray_eq: np.ndarray,
        face_box: Tuple[int, int, int, int],
        is_profile_only: bool,
    ) -> Dict[str, float]:
        fx, fy, fw, fh = face_box
        face_gray_eq = gray_eq[fy : fy + fh, fx : fx + fw]
        face_bgr = bgr[fy : fy + fh, fx : fx + fw]
        face_gray_raw = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)

        # Eye region: upper-middle 18% to 56% of face box
        ey1, ey2 = int(0.18 * fh), int(0.56 * fh)
        eye_band_eq = face_gray_eq[ey1:ey2, :]
        min_eye = max(12, int(fw * 0.11))

        eyes_std = self.eye_cascade.detectMultiScale(
            eye_band_eq, scaleFactor=1.08, minNeighbors=5, minSize=(min_eye, min_eye)
        )
        eyes_glass = self.eye_glasses_cascade.detectMultiScale(
            eye_band_eq, scaleFactor=1.08, minNeighbors=4, minSize=(min_eye, min_eye)
        )
        all_eye_boxes: List[Tuple[int, int, int, int]] = []
        for arr in (eyes_std, eyes_glass):
            if len(arr) > 0:
                all_eye_boxes.extend([tuple(map(int, e)) for e in arr])
        merged_eyes = self._merge_overlapping_boxes(all_eye_boxes, iou_thresh=0.3)[:2]

        eye_roll_deg = 0.0
        if len(merged_eyes) == 2:
            e1, e2 = sorted(merged_eyes, key=lambda e: e[0])
            dx = (e2[0] + e2[2] / 2) - (e1[0] + e1[2] / 2)
            dy = (e2[1] + e2[3] / 2) - (e1[1] + e1[3] / 2)
            if abs(dx) > 5:
                eye_roll_deg = abs(math.degrees(math.atan2(dy, dx)))

        # Eye-band darkness & contrast ratio vs cheek/forehead reference (catches opaque sunglasses)
        lab_face = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        L_face = lab_face[:, :, 0]
        eye_crop_L = L_face[int(0.26 * fh) : int(0.45 * fh), int(0.16 * fw) : int(0.84 * fw)]
        cheek_crop_L = L_face[int(0.52 * fh) : int(0.72 * fh), int(0.18 * fw) : int(0.82 * fw)]

        eye_mean = max(1.0, float(np.mean(eye_crop_L))) if eye_crop_L.size else 100.0
        cheek_mean = max(1.0, float(np.mean(cheek_crop_L))) if cheek_crop_L.size else 100.0
        eye_std_l = float(np.std(eye_crop_L)) if eye_crop_L.size else 20.0
        cheek_std_l = max(1.0, float(np.std(cheek_crop_L))) if cheek_crop_L.size else 20.0

        # Check dark opaque lens coverage in left & right eye pockets (L < 38 on 0-255 LAB L)
        left_lens = L_face[int(0.27 * fh) : int(0.45 * fh), int(0.16 * fw) : int(0.46 * fw)]
        right_lens = L_face[int(0.27 * fh) : int(0.45 * fh), int(0.54 * fw) : int(0.84 * fw)]
        dark_lens_frac = 0.0
        if left_lens.size and right_lens.size:
            dark_lens_frac = float(
                0.5 * (np.mean(left_lens < 42.0) + np.mean(right_lens < 42.0))
            )

        eye_darkness_ratio = eye_mean / cheek_mean
        if dark_lens_frac > 0.38 and len(merged_eyes) == 0:
            # Dark lens pixels detected across both eye sockets -> compress ratio to signal occlusion
            eye_darkness_ratio = min(eye_darkness_ratio, 0.52)
        eye_contrast_ratio = eye_std_l / cheek_std_l

        # Smile detection in lower half of face: combine strict Haar + teeth-highlight & lip geometry
        my1, my2 = int(0.56 * fh), int(0.92 * fh)
        mx1, mx2 = int(0.20 * fw), int(0.80 * fw)
        mouth_eq = face_gray_eq[my1:my2, mx1:mx2]
        min_smile = (max(16, int(fw * 0.24)), max(10, int(fh * 0.10)))
        smiles_strict = self.smile_cascade.detectMultiScale(
            mouth_eq, scaleFactor=1.15, minNeighbors=32, minSize=min_smile
        )
        smiles_med = self.smile_cascade.detectMultiScale(
            mouth_eq, scaleFactor=1.14, minNeighbors=20, minSize=min_smile
        )

        # Teeth highlight cue: bright, low-saturation pixels inside inner mouth zone vs cheek lightness
        mouth_bgr = face_bgr[int(0.66 * fh) : int(0.86 * fh), int(0.30 * fw) : int(0.70 * fw)]
        teeth_ratio = 0.0
        if mouth_bgr.size > 24:
            mouth_lab = cv2.cvtColor(mouth_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
            mouth_hsv = cv2.cvtColor(mouth_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
            teeth_mask = (mouth_lab[:, :, 0] > cheek_mean + 14.0) & (mouth_hsv[:, :, 1] < 85.0)
            teeth_ratio = float(np.mean(teeth_mask))

        if len(smiles_strict) > 0 and teeth_ratio >= 0.025:
            smile_conf = 0.92
        elif teeth_ratio >= 0.035:
            smile_conf = 0.85
        elif teeth_ratio >= 0.012 and len(smiles_med) > 0:
            smile_conf = 0.70
        else:
            # Closed or neutral mouth: check horizontal lip-curve Sobel energy gently
            mouth_raw = face_gray_raw[int(0.66 * fh) : int(0.84 * fh), int(0.28 * fw) : int(0.72 * fw)]
            if mouth_raw.size > 20:
                gy = cv2.Sobel(mouth_raw, cv2.CV_64F, 0, 1, ksize=3)
                energy = float(np.mean(np.abs(gy)))
                smile_conf = min(0.45, max(0.20, (energy - 12.0) / 45.0))
            else:
                smile_conf = 0.30

        # Horizontal face symmetry (front-facing eye contact vs turned profile)
        if is_profile_only:
            symmetry = 0.35
        else:
            inner = face_gray_raw[int(0.2 * fh) : int(0.8 * fh), int(0.15 * fw) : int(0.85 * fw)]
            if inner.size > 40:
                inner_r = cv2.resize(inner, (80, 80)).astype(np.float32)
                left_h = inner_r[:, :40]
                right_h = np.fliplr(inner_r[:, 40:])
                norm_l = (left_h - np.mean(left_h)) / (np.std(left_h) + 1e-5)
                norm_r = (right_h - np.mean(right_h)) / (np.std(right_h) + 1e-5)
                corr = float(np.mean(norm_l * norm_r))
                symmetry = max(0.0, min(1.0, (corr + 0.2) / 1.1))
            else:
                symmetry = 0.5

        # Cheek skin texture variance (very low high-pass texture with sharp edges indicates heavy beauty filter)
        cheek_raw = face_gray_raw[int(0.50 * fh) : int(0.70 * fh), int(0.22 * fw) : int(0.42 * fw)]
        if cheek_raw.size > 16:
            cheek_resized = cv2.resize(cheek_raw, (48, 48))
            blurred = cv2.GaussianBlur(cheek_resized, (5, 5), 0)
            high_freq = cheek_resized.astype(np.float32) - blurred.astype(np.float32)
            skin_texture = float(np.std(high_freq))
        else:
            skin_texture = 5.0

        return {
            "eyes_count": len(merged_eyes),
            "eyeglasses_hits": len(eyes_glass),
            "eye_darkness_ratio": eye_darkness_ratio,
            "eye_contrast_ratio": eye_contrast_ratio,
            "eye_roll_deg": eye_roll_deg,
            "smile_conf": smile_conf,
            "symmetry": symmetry,
            "skin_texture": skin_texture,
        }

    def _detect_screenshot_cues(
        self,
        bgr: np.ndarray,
        orig_w: int,
        orig_h: int,
        ar_float: float,
        exif_info: Dict[str, Any],
    ) -> Tuple[bool, float]:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        strip_h = max(4, int(0.055 * h))
        top_std = float(np.std(gray[:strip_h, :]))
        bot_std = float(np.std(gray[h - strip_h :, :]))
        top_mean = float(np.mean(gray[:strip_h, :]))
        bot_mean = float(np.mean(gray[h - strip_h :, :]))

        has_bars = (top_std < 3.5 and bot_std < 3.5) and (
            (top_mean < 25 and bot_mean < 25) or (top_mean > 235 and bot_mean > 235)
        )

        prob = 0.0
        if has_bars:
            prob += 0.55
        # Tall modern smartphone screenshot aspect ratio (e.g. 9:19.5 -> 0.46) with no EXIF camera
        if ar_float < 0.52 and not exif_info.get("camera"):
            prob += 0.30
        if not exif_info.get("present"):
            prob += 0.12
        return has_bars, min(1.0, prob)

    @staticmethod
    def _extract_exif(pil_img: Image.Image) -> Dict[str, Any]:
        info: Dict[str, Any] = {"present": False, "camera": None, "software": None}
        try:
            raw_exif = pil_img.getexif()
            if not raw_exif:
                return info
            info["present"] = True
            make = None
            model = None
            for tag_id, val in raw_exif.items():
                tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                if tag_name == "Make":
                    make = str(val).strip()
                elif tag_name == "Model":
                    model = str(val).strip()
                elif tag_name == "Software":
                    info["software"] = str(val).strip()
            if make or model:
                info["camera"] = " ".join(p for p in (make, model) if p).strip()
        except Exception:
            pass
        return info

    @staticmethod
    def _friendly_aspect_ratio(w: int, h: int, gcd_val: int) -> str:
        rw, rh = w // gcd_val, h // gcd_val
        if rw <= 25 and rh <= 25:
            return f"{rw}:{rh}"
        ratio = w / max(1, h)
        known = [
            (1.0, "1:1"),
            (0.8, "4:5"),
            (0.75, "3:4"),
            (0.667, "2:3"),
            (0.5625, "9:16"),
            (1.333, "4:3"),
            (1.5, "3:2"),
            (1.778, "16:9"),
        ]
        closest = min(known, key=lambda k: abs(k[0] - ratio))
        if abs(closest[0] - ratio) < 0.04:
            return closest[1]
        return f"{ratio:.2f}:1"

    @staticmethod
    def _build_preview_data_url(pil_img: Image.Image) -> str:
        import base64

        thumb = pil_img.copy()
        thumb.thumbnail((720, 720))
        buf = io.BytesIO()
        thumb.save(buf, format="JPEG", quality=84)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
