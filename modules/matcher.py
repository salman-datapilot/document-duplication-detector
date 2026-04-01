"""
Matcher Module
===============
Finds the most-recent previous scan for a given plate number
from the local metadata store.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pandas as pd

import config


def find_previous_scan(
    plate_number: str,
    metadata: pd.DataFrame,
    exclude_scan_id: Optional[str] = None,
) -> Optional[Dict]:
    """
    Return the most recent scan record for *plate_number*,
    excluding *exclude_scan_id* if provided.

    Returns
    -------
    dict or None
        The matched record as a dictionary, or None if no match found.
    """
    if metadata.empty:
        return None

    mask = metadata["plate_number"].astype(str).str.upper() == plate_number.strip().upper()
    subset = metadata.loc[mask]

    if exclude_scan_id is not None:
        subset = subset[subset["scan_id"].astype(str) != str(exclude_scan_id)]

    if subset.empty:
        return None

    # Sort by timestamp descending and take the latest
    if "timestamp" in subset.columns:
        subset = subset.copy()
        subset["timestamp"] = pd.to_datetime(subset["timestamp"], errors="coerce")
        subset = subset.sort_values("timestamp", ascending=False)

    record = subset.iloc[0].to_dict()
    return record


def find_all_scans(
    plate_number: str,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    """Return all scans for a plate number, sorted newest-first."""
    if metadata.empty:
        return metadata

    mask = metadata["plate_number"].astype(str).str.upper() == plate_number.strip().upper()
    subset = metadata.loc[mask].copy()

    if "timestamp" in subset.columns:
        subset["timestamp"] = pd.to_datetime(subset["timestamp"], errors="coerce")
        subset = subset.sort_values("timestamp", ascending=False)

    return subset.reset_index(drop=True)


def resolve_image_path(record: Dict) -> Path:
    """
    Resolve the image_path field in a metadata record to an absolute Path.
    Supports both absolute and project-relative paths.
    """
    raw = record.get("image_path", "")
    p = Path(raw)
    if p.is_absolute() and p.exists():
        return p
    # Try relative to project root
    candidate = config.PROJECT_ROOT / raw
    if candidate.exists():
        return candidate
    # Try relative to sample images
    candidate = config.SAMPLE_IMAGES_DIR / Path(raw).name
    if candidate.exists():
        return candidate
    raise FileNotFoundError(
        f"Cannot resolve image path '{raw}' from metadata record."
    )
