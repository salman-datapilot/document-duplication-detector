"""
ZATCA X-Ray Scan Analysis & Comparison — Streamlit App
=======================================================

AI-powered X-ray image comparison system for border inspection.
Run with:  streamlit run app.py
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

# ── Ensure project root is on sys.path ──────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from modules.ingestion import (
    ingest_uploaded_file,
    ingest_from_path,
    load_metadata,
    list_sample_images,
)
from modules.matcher import find_previous_scan, find_all_scans, resolve_image_path
from modules.preprocessing import preprocess_pair
from modules.comparison import run_comparison, ComparisonResult
from modules.anomaly_detection import detect_anomalies, AnomalyReport
from modules.visualization import (
    draw_anomaly_overlay,
    create_heatmap,
    create_diff_overlay,
    side_by_side,
    create_matplotlib_figure,
)
from modules.reporting import (
    export_json,
    export_csv_summary,
    generate_text_interpretation,
    build_json_report,
)
from modules.utils import numpy_to_bytes, cv2_to_pil

# ═════════════════════════════════════════════════════════════════════
# Page Configuration
# ═════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═════════════════════════════════════════════════════════════════════
# Custom CSS
# ═════════════════════════════════════════════════════════════════════

st.markdown("""
<style>
    /* ── Global ─────────────────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* ── Header banner ──────────────────────────────────── */
    .hero-banner {
        background: linear-gradient(135deg, #0a1628 0%, #1a365d 40%, #2d5a8e 70%, #1a8a6e 100%);
        padding: 2.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        position: relative;
        overflow: hidden;
    }
    .hero-banner::before {
        content: "";
        position: absolute;
        top: -50%;
        right: -20%;
        width: 500px;
        height: 500px;
        background: radial-gradient(circle, rgba(26,138,110,0.25) 0%, transparent 70%);
        border-radius: 50%;
    }
    .hero-banner h1 {
        color: #ffffff;
        font-size: 2rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
        position: relative;
    }
    .hero-banner .subtitle {
        color: rgba(255,255,255,0.75);
        font-size: 1rem;
        font-weight: 300;
        position: relative;
    }
    .hero-banner .version {
        color: rgba(255,255,255,0.5);
        font-size: 0.75rem;
        position: relative;
    }

    /* ── Metric cards ───────────────────────────────────── */
    .metric-card {
        background: linear-gradient(145deg, #0f172a, #1e293b);
        border: 1px solid rgba(99,102,241,0.2);
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        text-align: center;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(99,102,241,0.15);
    }
    .metric-card .value {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #6366f1, #06b6d4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-card .label {
        color: #94a3b8;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 0.25rem;
    }

    /* ── Severity badges ────────────────────────────────── */
    .severity-badge {
        display: inline-block;
        padding: 0.3em 0.9em;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
        letter-spacing: 0.03em;
    }
    .severity-low    { background: #064e3b; color: #6ee7b7; }
    .severity-medium { background: #78350f; color: #fcd34d; }
    .severity-high   { background: #7f1d1d; color: #fca5a5; }

    /* ── Section dividers ───────────────────────────────── */
    .section-header {
        border-left: 4px solid #6366f1;
        padding-left: 0.75rem;
        margin: 2rem 0 1rem 0;
        font-weight: 600;
        font-size: 1.15rem;
    }

    /* ── Sidebar polish ─────────────────────────────────── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
    }
    section[data-testid="stSidebar"] .stMarkdown h2 {
        color: #e2e8f0;
    }

    /* ── Info box ────────────────────────────────────────── */
    .info-box {
        background: rgba(99,102,241,0.08);
        border: 1px solid rgba(99,102,241,0.25);
        border-radius: 10px;
        padding: 1rem 1.25rem;
        margin: 0.5rem 0;
        font-size: 0.9rem;
    }

    /* ── Hide Streamlit branding ────────────────────────── */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════
# Hero Banner
# ═════════════════════════════════════════════════════════════════════

st.markdown(f"""
<div class="hero-banner">
    <h1>🔬 {config.APP_TITLE}</h1>
    <div class="subtitle">{config.APP_DESCRIPTION}</div>
    <div class="version">v{config.APP_VERSION}</div>
</div>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════
# Sidebar — Controls
# ═════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## ⚙️ Analysis Controls")
    st.markdown("---")

    # ── Comparison method ────────────────────────────────
    comparison_method = st.selectbox(
        "Comparison Method",
        options=config.COMPARISON_METHODS,
        index=config.COMPARISON_METHODS.index(config.DEFAULT_COMPARISON_METHOD),
        help="Algorithm used to compute differences between scans.",
    )

    # ── Sensitivity ──────────────────────────────────────
    sensitivity = st.slider(
        "Sensitivity Threshold",
        min_value=5,
        max_value=100,
        value=config.DEFAULT_SENSITIVITY_THRESHOLD,
        step=1,
        help="Lower = more sensitive (detects subtler differences).",
    )

    # ── Minimum area ─────────────────────────────────────
    min_area = st.slider(
        "Min Anomaly Area (px)",
        min_value=100,
        max_value=5000,
        value=config.DEFAULT_MIN_ANOMALY_AREA,
        step=100,
        help="Ignore anomaly regions smaller than this threshold.",
    )

    st.markdown("---")

    # ── Preprocessing options ────────────────────────────
    st.markdown("### 🔧 Preprocessing")
    apply_denoise = st.checkbox("Apply Denoising", value=True)
    apply_equalize = st.checkbox("Apply CLAHE Equalisation", value=True)
    apply_align = st.checkbox("Align Images (ORB)", value=True)

    st.markdown("---")

    # ── Display options ──────────────────────────────────
    st.markdown("### 📊 Display")
    show_preprocessing = st.checkbox("Show Preprocessing Outputs", value=False)
    show_raw_diff = st.checkbox("Show Raw Diff Map", value=True)
    show_heatmap = st.checkbox("Show Heatmap Overlay", value=True)

    st.markdown("---")

    # ── Mode ─────────────────────────────────────────────
    st.markdown("### 📋 Input Mode")
    input_mode = st.radio(
        "Select mode",
        options=["Manual Upload", "Metadata Matching"],
        index=0,
        help="Manual: upload two images. Metadata: match by plate number.",
    )


# ═════════════════════════════════════════════════════════════════════
# Main Panel — Image Input
# ═════════════════════════════════════════════════════════════════════

st.markdown('<div class="section-header">📥 Image Input</div>', unsafe_allow_html=True)

prev_image = None
curr_image = None
matched_meta = None

if input_mode == "Manual Upload":
    col_prev, col_curr = st.columns(2)

    with col_prev:
        st.markdown("#### Previous Scan")
        prev_upload = st.file_uploader(
            "Upload previous X-ray scan",
            type=["png", "jpg", "jpeg", "bmp", "tiff", "tif"],
            key="prev_upload",
        )
        if prev_upload is not None:
            try:
                prev_image = ingest_uploaded_file(prev_upload)
                st.image(prev_upload, caption="Previous Scan", use_container_width=True)
            except Exception as e:
                st.error(f"Error loading previous scan: {e}")

    with col_curr:
        st.markdown("#### Current Scan")
        curr_upload = st.file_uploader(
            "Upload current X-ray scan",
            type=["png", "jpg", "jpeg", "bmp", "tiff", "tif"],
            key="curr_upload",
        )
        if curr_upload is not None:
            try:
                curr_image = ingest_uploaded_file(curr_upload)
                st.image(curr_upload, caption="Current Scan", use_container_width=True)
            except Exception as e:
                st.error(f"Error loading current scan: {e}")

else:
    # ── Metadata Matching Mode ───────────────────────────
    metadata = load_metadata()
    if metadata.empty:
        st.warning(
            "No metadata found. Place a `scans.csv` in `data/metadata/` "
            "or upload a CSV below."
        )
        uploaded_csv = st.file_uploader("Upload metadata CSV", type=["csv"], key="meta_csv")
        if uploaded_csv is not None:
            import pandas as pd
            metadata = pd.read_csv(uploaded_csv)

    if not metadata.empty:
        plate_numbers = sorted(metadata["plate_number"].dropna().unique().tolist())
        selected_plate = st.selectbox("Select Plate Number", plate_numbers)

        if selected_plate:
            all_scans = find_all_scans(selected_plate, metadata)
            st.markdown(f"**{len(all_scans)} scan(s)** found for plate `{selected_plate}`")

            if len(all_scans) >= 2:
                st.dataframe(all_scans[["scan_id", "timestamp", "location", "vehicle_type"]], use_container_width=True)

                prev_record = all_scans.iloc[1].to_dict()
                curr_record = all_scans.iloc[0].to_dict()
                matched_meta = {"previous": prev_record, "current": curr_record}

                st.markdown('<div class="info-box">'
                            f'<b>Previous:</b> {prev_record.get("scan_id")} — {prev_record.get("timestamp")}<br>'
                            f'<b>Current:</b> {curr_record.get("scan_id")} — {curr_record.get("timestamp")}'
                            '</div>', unsafe_allow_html=True)

                try:
                    prev_path = resolve_image_path(prev_record)
                    curr_path = resolve_image_path(curr_record)
                    prev_image = ingest_from_path(prev_path)
                    curr_image = ingest_from_path(curr_path)

                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.image(cv2_to_pil(prev_image), caption="Previous Scan", use_container_width=True)
                    with col_b:
                        st.image(cv2_to_pil(curr_image), caption="Current Scan", use_container_width=True)

                except FileNotFoundError as e:
                    st.warning(
                        f"Image files not found on disk: {e}\n\n"
                        "You can still use Manual Upload mode or add sample images "
                        "to `data/sample_images/`."
                    )
            elif len(all_scans) == 1:
                st.info("Only one scan found for this plate. Need at least two for comparison.")
            else:
                st.info("No scans found for this plate number.")


# ═════════════════════════════════════════════════════════════════════
# Run Comparison
# ═════════════════════════════════════════════════════════════════════

st.markdown("---")

can_compare = prev_image is not None and curr_image is not None

if not can_compare:
    st.markdown(
        '<div class="info-box">'
        '📌 Upload or select <b>two X-ray scans</b> to begin analysis.'
        '</div>',
        unsafe_allow_html=True,
    )

run_btn = st.button(
    "🚀  Run Comparison Analysis",
    disabled=not can_compare,
    use_container_width=True,
    type="primary",
)

if run_btn and can_compare:
    with st.spinner("Processing scans..."):
        # ── Step 1: Preprocess ───────────────────────────
        prev_proc, curr_proc = preprocess_pair(
            prev_image,
            curr_image,
            target_size=config.DEFAULT_IMAGE_SIZE,
            denoise=apply_denoise,
            equalize=apply_equalize,
            align=apply_align,
        )

        # ── Step 2: Compare ─────────────────────────────
        comparison = run_comparison(
            prev_proc, curr_proc,
            method=comparison_method,
            threshold=sensitivity,
        )

        # ── Step 3: Detect anomalies ────────────────────
        report = detect_anomalies(
            comparison,
            min_area=min_area,
        )

        # ── Step 4: Visualize ───────────────────────────
        overlay_img = draw_anomaly_overlay(curr_proc, report)
        heatmap_img = create_heatmap(comparison.diff_map)
        diff_overlay = create_diff_overlay(curr_proc, comparison.diff_map)

    # ═════════════════════════════════════════════════════
    # Results Display
    # ═════════════════════════════════════════════════════

    st.markdown('<div class="section-header">📊 Analysis Results</div>', unsafe_allow_html=True)

    # ── Metric cards ─────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f'''
            <div class="metric-card">
                <div class="value">{len(report.regions)}</div>
                <div class="label">Anomaly Regions</div>
            </div>
        ''', unsafe_allow_html=True)
    with m2:
        st.markdown(f'''
            <div class="metric-card">
                <div class="value">{report.anomaly_score:.2f}</div>
                <div class="label">Anomaly Score</div>
            </div>
        ''', unsafe_allow_html=True)
    with m3:
        ssim_display = f"{comparison.ssim_score:.4f}" if comparison.ssim_score is not None else "N/A"
        st.markdown(f'''
            <div class="metric-card">
                <div class="value">{ssim_display}</div>
                <div class="label">SSIM Score</div>
            </div>
        ''', unsafe_allow_html=True)
    with m4:
        sev_class = f"severity-{report.severity}"
        st.markdown(f'''
            <div class="metric-card">
                <div class="value"><span class="severity-badge {sev_class}">{report.severity.upper()}</span></div>
                <div class="label">Severity Level</div>
            </div>
        ''', unsafe_allow_html=True)

    st.markdown("")

    # ── Preprocessed images (optional) ───────────────────
    if show_preprocessing:
        st.markdown('<div class="section-header">🔧 Preprocessing Output</div>', unsafe_allow_html=True)
        cp1, cp2 = st.columns(2)
        with cp1:
            st.image(cv2_to_pil(prev_proc), caption="Previous (Preprocessed)", use_container_width=True)
        with cp2:
            st.image(cv2_to_pil(curr_proc), caption="Current (Preprocessed)", use_container_width=True)

    # ── Comparison visuals ───────────────────────────────
    st.markdown('<div class="section-header">🔍 Comparison Visuals</div>', unsafe_allow_html=True)

    tab_overlay, tab_heatmap, tab_diff, tab_sidebyside = st.tabs([
        "Anomaly Overlay", "Heatmap", "Diff Map", "Side-by-Side"
    ])

    with tab_overlay:
        st.image(
            cv2_to_pil(cv2.cvtColor(overlay_img, cv2.COLOR_BGR2RGB)),
            caption="Anomaly Detection Overlay (Current Scan)",
            use_container_width=True,
        )
    with tab_heatmap:
        st.image(
            cv2_to_pil(cv2.cvtColor(diff_overlay, cv2.COLOR_BGR2RGB)),
            caption="Difference Heatmap Overlay",
            use_container_width=True,
        )
    with tab_diff:
        if show_raw_diff:
            st.image(
                cv2_to_pil(comparison.diff_map),
                caption="Raw Difference Map",
                use_container_width=True,
            )
        if comparison.thresholded is not None:
            st.image(
                cv2_to_pil(comparison.thresholded),
                caption="Thresholded Binary Mask",
                use_container_width=True,
            )
    with tab_sidebyside:
        sbs = side_by_side(prev_proc, curr_proc)
        st.image(
            cv2_to_pil(cv2.cvtColor(sbs, cv2.COLOR_BGR2RGB)),
            caption="Side-by-Side: Previous vs Current",
            use_container_width=True,
        )

    # ── Findings Summary ─────────────────────────────────
    st.markdown('<div class="section-header">📋 Findings Summary</div>', unsafe_allow_html=True)

    st.markdown(report.summary)

    if report.regions:
        with st.expander("🔎 Detailed Region Breakdown", expanded=False):
            for i, r in enumerate(report.regions, 1):
                sev_class = f"severity-{r.severity}"
                st.markdown(
                    f"**Region {i}** — "
                    f'<span class="severity-badge {sev_class}">{r.severity.upper()}</span> '
                    f"| Area: `{r.area}px` | Confidence: `{r.confidence:.0%}` "
                    f"| Location: `({r.centroid[0]}, {r.centroid[1]})` "
                    f"| BBox: `x={r.bbox[0]}, y={r.bbox[1]}, w={r.bbox[2]}, h={r.bbox[3]}`",
                    unsafe_allow_html=True,
                )

    # ── Matched metadata (if available) ──────────────────
    if matched_meta:
        with st.expander("🏷️ Matched Scan Metadata", expanded=False):
            import pandas as pd
            meta_df = pd.DataFrame([matched_meta.get("previous", {}), matched_meta.get("current", {})],
                                     index=["Previous", "Current"])
            st.dataframe(meta_df, use_container_width=True)

    # ── Text report ──────────────────────────────────────
    with st.expander("📝 Full Text Report", expanded=False):
        text_report = generate_text_interpretation(report, comparison)
        st.code(text_report, language=None)

    # ═════════════════════════════════════════════════════
    # Export Section
    # ═════════════════════════════════════════════════════

    st.markdown('<div class="section-header">📤 Export Results</div>', unsafe_allow_html=True)

    exp1, exp2, exp3 = st.columns(3)

    with exp1:
        # ── JSON report download ─────────────────────────
        json_str = export_json(report, comparison, metadata=matched_meta)
        st.download_button(
            label="⬇️  Download JSON Report",
            data=json_str,
            file_name="zatca_xray_report.json",
            mime="application/json",
            use_container_width=True,
        )

    with exp2:
        # ── Annotated image download ─────────────────────
        overlay_bytes = numpy_to_bytes(overlay_img)
        st.download_button(
            label="⬇️  Download Annotated Image",
            data=overlay_bytes,
            file_name="zatca_xray_annotated.png",
            mime="image/png",
            use_container_width=True,
        )

    with exp3:
        # ── CSV summary download ─────────────────────────
        csv_str = export_csv_summary(report, comparison)
        st.download_button(
            label="⬇️  Download CSV Summary",
            data=csv_str,
            file_name="zatca_xray_summary.csv",
            mime="text/csv",
            use_container_width=True,
        )


# ═════════════════════════════════════════════════════════════════════
# Footer
# ═════════════════════════════════════════════════════════════════════

st.markdown("---")
st.markdown(
    '<div style="text-align:center; color:#64748b; font-size:0.8rem;">'
    f'ZATCA X-Ray Analysis POC — v{config.APP_VERSION} — Built for demonstration purposes'
    '</div>',
    unsafe_allow_html=True,
)
