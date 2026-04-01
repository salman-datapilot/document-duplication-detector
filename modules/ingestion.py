"""
Ingestion Module
=================
Handles image loading from uploads, local files, and sample datasets.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image

import config
from modules.utils import (
    load_image_from_bytes,
    load_image_from_path,
    pil_to_cv2,
    validate_image_format,
)


def ingest_uploaded_file(
    uploaded_file,
    grayscale: bool = config.GRAYSCALE_DEFAULT,
) -> np.ndarray:
    """
    Read a Streamlit UploadedFile object into an OpenCV array.

    Parameters
    ----------
    uploaded_file : streamlit.runtime.uploaded_file_manager.UploadedFile
    grayscale : bool

    Returns
    -------
    np.ndarray
    """
    if not validate_image_format(uploaded_file.name):
        raise ValueError(
            f"Unsupported image format: {uploaded_file.name}. "
            f"Accepted: {', '.join(config.SUPPORTED_FORMATS)}"
        )
    raw = uploaded_file.read()
    return load_image_from_bytes(raw, grayscale=grayscale)


def ingest_from_path(
    path: str | Path,
    grayscale: bool = config.GRAYSCALE_DEFAULT,
) -> np.ndarray:
    """Load an image from a filesystem path."""
    return load_image_from_path(path, grayscale=grayscale)


def load_metadata(
    csv_path: str | Path | None = None,
) -> pd.DataFrame:
    """
    Load the scan metadata CSV.

    Returns an empty DataFrame with correct columns if the file is missing.
    """
    csv_path = Path(csv_path) if csv_path else config.METADATA_CSV_PATH
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        # Ensure required columns exist
        for col in config.METADATA_REQUIRED_COLUMNS:
            if col not in df.columns:
                df[col] = None
        return df
    # Return empty frame with correct schema
    return pd.DataFrame(columns=config.METADATA_REQUIRED_COLUMNS)


def list_sample_images() -> List[Path]:
    """Return a sorted list of sample image paths."""
    sample_dir = config.SAMPLE_IMAGES_DIR
    if not sample_dir.exists():
        return []
    images = [
        p
        for p in sorted(sample_dir.iterdir())
        if p.suffix.lower() in config.SUPPORTED_FORMATS
    ]
    return images


def load_metadata_json(json_path: str | Path) -> pd.DataFrame:
    """Load metadata from a JSON file."""
    json_path = Path(json_path)
    if not json_path.exists():
        raise FileNotFoundError(f"Metadata JSON not found: {json_path}")
    return pd.read_json(json_path)
