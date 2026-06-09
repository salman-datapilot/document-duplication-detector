"""
Reporting Module
=================
Generate JSON and text reports from a DuplicationResult.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import config
from modules.duplication_scorer import DuplicationResult


def build_json_report(result: DuplicationResult) -> dict:
    """Build a JSON-serializable dict from a DuplicationResult."""
    return {
        "report_generated_at": datetime.now(timezone.utc).isoformat(),
        "app_version": config.VERSION,
        "verdict": result.verdict,
        "confidence": round(result.confidence, 4),
        "signals": {
            "perceptual_hash": round(result.hash_score, 4),
            "feature_matching": round(result.feature_score, 4),
            "ssim": round(result.ssim_score, 4),
            "ocr_text": round(result.ocr_score, 4) if result.ocr_available else None,
        },
        "weights_used": {k: round(v, 4) for k, v in result.weights_used.items()},
        "document_detection": {
            "doc_a_detected": result.doc_detected_a,
            "doc_b_detected": result.doc_detected_b,
        },
        "ocr_text": {
            "document_a": result.text_a if result.ocr_available else None,
            "document_b": result.text_b if result.ocr_available else None,
        },
    }


def export_json(
    result: DuplicationResult,
    output_path: Optional[str | Path] = None,
) -> str:
    """Serialize report to a JSON string and optionally write to disk."""
    data = build_json_report(result)
    json_str = json.dumps(data, indent=2, ensure_ascii=False)
    if output_path:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json_str, encoding="utf-8")
    return json_str


def generate_text_report(result: DuplicationResult) -> str:
    """Human-readable plain-text report."""
    lines = [
        "=" * 60,
        f"  Document Duplication Report  —  {config.APP_TITLE} v{config.VERSION}",
        "=" * 60,
        f"  Verdict    : {result.verdict}",
        f"  Confidence : {result.confidence:.1%}",
        "",
        "  Signal Scores",
        "  ─────────────",
        f"  Perceptual Hash  : {result.hash_score:.1%}",
        f"  Feature Matching : {result.feature_score:.1%}",
        f"  SSIM             : {result.ssim_score:.1%}",
    ]
    if result.ocr_available:
        lines.append(f"  OCR Text         : {result.ocr_score:.1%}")
    else:
        lines.append("  OCR Text         : N/A (no text detected)")

    lines += [
        "",
        "  Document Detection",
        "  ──────────────────",
        f"  Document A boundary found : {'Yes' if result.doc_detected_a else 'No (used full image)'}",
        f"  Document B boundary found : {'Yes' if result.doc_detected_b else 'No (used full image)'}",
    ]

    if result.ocr_available and result.text_a:
        preview_a = result.text_a[:200] + ("…" if len(result.text_a) > 200 else "")
        lines += ["", "  Extracted Text — Document A", f"  {preview_a}"]
    if result.ocr_available and result.text_b:
        preview_b = result.text_b[:200] + ("…" if len(result.text_b) > 200 else "")
        lines += ["", "  Extracted Text — Document B", f"  {preview_b}"]

    lines += ["", "=" * 60]
    return "\n".join(lines)
