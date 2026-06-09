"""
Central configuration for Document Duplication Detector.
"""

from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_IMAGES_DIR = DATA_DIR / "sample_images"
OUTPUTS_DIR = DATA_DIR / "outputs"
ASSETS_DIR = PROJECT_ROOT / "assets"

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Image Processing ───────────────────────────────────────────────────
DEFAULT_IMAGE_SIZE = (800, 600)          # (width, height) for comparison
SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}

# ── SIFT Feature Matching ──────────────────────────────────────────────
SIFT_N_FEATURES = 5000
LOWE_RATIO = 0.75
RANSAC_THRESHOLD = 5.0
MIN_MATCH_COUNT = 10
HOMOGRAPHY_MIN_INLIERS = 30   # inliers needed for full quantity score

# ── Scoring Weights ────────────────────────────────────────────────────
COMPARISON_WEIGHTS = {
    "feature": 0.45,
    "ssim":    0.20,
    "ocr":     0.20,
    "hash":    0.15,
}

# ── Verdict Thresholds (combined score 0–1) ────────────────────────────
VERDICT_THRESHOLDS = {
    "duplicate":        0.85,
    "likely_duplicate": 0.70,
    "inconclusive":     0.40,
    # below inconclusive → NOT DUPLICATE
}

# ── OCR ────────────────────────────────────────────────────────────────
OCR_LANGUAGES = ["en", "ar"]

# ── Document Detection ─────────────────────────────────────────────────
DOC_DETECTION_MIN_AREA_RATIO = 0.15
DOC_CANNY_LOW = 50
DOC_CANNY_HIGH = 150

# ── Visualization ──────────────────────────────────────────────────────
MATCH_LINE_COLOR = (0, 255, 0)
MATCH_MAX_LINES = 50

# ── App Metadata ───────────────────────────────────────────────────────
APP_TITLE = "Document Duplication Detector"
VERSION = "1.0.0"
APP_DESCRIPTION = (
    "Upload two document photos to determine whether they are images of "
    "the same physical document."
)
