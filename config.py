"""
ZATCA X-Ray POC — Central Configuration
========================================
All tuneable parameters live here so the rest of the codebase
stays free of magic numbers.
"""

import os
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_IMAGES_DIR = DATA_DIR / "sample_images"
METADATA_DIR = DATA_DIR / "metadata"
OUTPUTS_DIR = DATA_DIR / "outputs"
ASSETS_DIR = PROJECT_ROOT / "assets"

# Ensure output directory exists
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Image Processing Defaults ────────────────────────────────────────
DEFAULT_IMAGE_SIZE = (512, 512)          # (width, height) for normalization
SUPPORTED_FORMATS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}
GRAYSCALE_DEFAULT = True

# ── Comparison Engine Defaults ───────────────────────────────────────
COMPARISON_METHODS = [
    "Absolute Difference",
    "SSIM (Structural Similarity)",
    "Combined (Diff + SSIM)",
]
DEFAULT_COMPARISON_METHOD = "Combined (Diff + SSIM)"

# ── Anomaly Detection Defaults ───────────────────────────────────────
DEFAULT_SENSITIVITY_THRESHOLD = 30       # pixel-intensity diff threshold (0-255)
DEFAULT_MIN_ANOMALY_AREA = 500           # minimum contour area in pixels
SEVERITY_BANDS = {
    "low":    (0.0,  0.3),
    "medium": (0.3,  0.6),
    "high":   (0.6,  1.0),
}

# ── Visualization ────────────────────────────────────────────────────
HEATMAP_COLORMAP = "jet"
BOUNDING_BOX_COLOR = (0, 255, 0)         # BGR green
BOUNDING_BOX_THICKNESS = 2
OVERLAY_ALPHA = 0.45

# ── Metadata ─────────────────────────────────────────────────────────
METADATA_CSV_PATH = METADATA_DIR / "scans.csv"
METADATA_REQUIRED_COLUMNS = [
    "scan_id", "plate_number", "timestamp", "location",
    "image_path", "vehicle_type", "scan_type", "orientation",
]

# ── App Info ─────────────────────────────────────────────────────────
APP_TITLE = "ZATCA X-Ray Scan Analysis & Comparison"
APP_VERSION = "1.0.0-POC"
APP_DESCRIPTION = (
    "AI-powered X-ray image comparison system for border inspection. "
    "Upload or select current and historical scans to detect anomalies, "
    "cargo changes, and suspicious modifications."
)
