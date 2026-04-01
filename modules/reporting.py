"""
Reporting Module
=================
Generate JSON / CSV summaries and textual interpretations.
"""

from __future__ import annotations

import json
import csv
import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

import config
from modules.anomaly_detection import AnomalyReport, AnomalyRegion
from modules.comparison import ComparisonResult


def build_json_report(
    report: AnomalyReport,
    comparison: ComparisonResult,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Build a JSON-serializable report dictionary.
    """
    data: Dict[str, Any] = {
        "report_generated_at": datetime.now(timezone.utc).isoformat(),
        "app_version": config.APP_VERSION,
        "comparison_method": comparison.method,
        "ssim_score": comparison.ssim_score,
        "anomaly_summary": {
            "total_regions": len(report.regions),
            "total_anomaly_area_px": report.total_anomaly_area,
            "anomaly_score": report.anomaly_score,
            "severity": report.severity,
            "summary_text": report.summary,
        },
        "regions": [
            {
                "id": i,
                "bbox": {"x": r.bbox[0], "y": r.bbox[1], "w": r.bbox[2], "h": r.bbox[3]},
                "area_px": r.area,
                "centroid": {"x": r.centroid[0], "y": r.centroid[1]},
                "mean_intensity": r.mean_intensity,
                "confidence": r.confidence,
                "severity": r.severity,
            }
            for i, r in enumerate(report.regions, 1)
        ],
    }

    if metadata:
        data["scan_metadata"] = {
            k: (str(v) if not isinstance(v, (str, int, float, bool, type(None))) else v)
            for k, v in metadata.items()
        }

    return data


def export_json(
    report: AnomalyReport,
    comparison: ComparisonResult,
    metadata: Optional[Dict[str, Any]] = None,
    output_path: Optional[Path] = None,
) -> str:
    """
    Serialize the report to a JSON string and optionally write to disk.
    """
    data = build_json_report(report, comparison, metadata)
    json_str = json.dumps(data, indent=2, ensure_ascii=False)

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json_str, encoding="utf-8")

    return json_str


def export_csv_summary(
    report: AnomalyReport,
    comparison: ComparisonResult,
) -> str:
    """
    Return a CSV string summarising anomaly regions (one row per region).
    """
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "region_id", "x", "y", "width", "height", "area_px",
        "centroid_x", "centroid_y", "mean_intensity",
        "confidence", "severity",
    ])
    for i, r in enumerate(report.regions, 1):
        writer.writerow([
            i, r.bbox[0], r.bbox[1], r.bbox[2], r.bbox[3],
            r.area, r.centroid[0], r.centroid[1],
            r.mean_intensity, r.confidence, r.severity,
        ])
    return output.getvalue()


def generate_text_interpretation(
    report: AnomalyReport,
    comparison: ComparisonResult,
) -> str:
    """
    Human-readable textual interpretation for demo presentations.
    """
    lines = [
        "═" * 60,
        "  ZATCA X-Ray Comparison — Analysis Report",
        "═" * 60,
        "",
        f"  Method Used      : {comparison.method}",
    ]

    if comparison.ssim_score is not None:
        lines.append(f"  SSIM Score       : {comparison.ssim_score:.4f}")

    lines += [
        f"  Regions Detected : {len(report.regions)}",
        f"  Anomaly Score    : {report.anomaly_score:.3f}",
        f"  Severity Level   : {report.severity.upper()}",
        "",
        "─" * 60,
        "  INTERPRETATION",
        "─" * 60,
        "",
    ]

    if report.anomaly_score < 0.1:
        lines.append("  The two scans appear highly similar. No significant")
        lines.append("  differences were detected.")
    elif report.severity == "low":
        lines.append("  Minor differences detected. These could be due to")
        lines.append("  normal positioning variance or cargo settling.")
    elif report.severity == "medium":
        lines.append("  Moderate differences detected. Some cargo areas show")
        lines.append("  notable changes that may warrant further review.")
    else:
        lines.append("  ⚠️  Significant anomalies detected. The scan shows")
        lines.append("  substantial structural or cargo differences.")
        lines.append("  Manual physical inspection is recommended.")

    if report.regions:
        lines += [
            "",
            "─" * 60,
            "  DETECTED REGIONS",
            "─" * 60,
        ]
        for i, r in enumerate(report.regions[:10], 1):
            lines.append(
                f"  [{i}] Area: {r.area}px | Confidence: {r.confidence:.0%} "
                f"| Severity: {r.severity} | At: ({r.centroid[0]}, {r.centroid[1]})"
            )

    lines += ["", "═" * 60]
    return "\n".join(lines)
