"""
Document Duplication Detector — Streamlit App
==============================================
Upload two document photos to check if they are images of the same document.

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

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from modules.ingestion import ingest_uploaded_file
from modules.duplication_scorer import score_duplication, DuplicationResult
from modules.visualization import side_by_side, score_breakdown_chart
from modules.reporting import export_json, generate_text_report
from modules.utils import cv2_to_pil, numpy_to_bytes

# ── Page config ──────────────────────────────────────────────────────

st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .verdict-badge {
        border-radius: 12px;
        padding: 18px 28px;
        text-align: center;
        font-size: 1.6rem;
        font-weight: 700;
        letter-spacing: 1px;
        margin-bottom: 12px;
    }
    .duplicate     { background: #e74c3c22; border: 2px solid #e74c3c; color: #e74c3c; }
    .likely        { background: #e67e2222; border: 2px solid #e67e22; color: #e67e22; }
    .inconclusive  { background: #f1c40f22; border: 2px solid #f1c40f; color: #f1c40f; }
    .not-duplicate { background: #2ecc7122; border: 2px solid #2ecc71; color: #2ecc71; }
    .signal-bar-label { font-size: 0.85rem; color: #aaa; margin-bottom: 2px; }
    .stButton>button { width: 100%; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚙️ Settings")
    st.divider()

    use_ocr = st.toggle("Enable OCR Text Comparison", value=True,
                        help="Extract and compare text content. More accurate but slower.")

    st.subheader("Signal Weights")
    w_feature = st.slider("Feature Matching", 0.0, 1.0, 0.45, 0.05)
    w_ssim    = st.slider("SSIM",             0.0, 1.0, 0.20, 0.05)
    w_ocr     = st.slider("OCR Text",         0.0, 1.0, 0.20, 0.05) if use_ocr else 0.0
    w_hash    = st.slider("Perceptual Hash",  0.0, 1.0, 0.15, 0.05)

    total_w = w_feature + w_ssim + w_ocr + w_hash
    if abs(total_w) < 0.01:
        st.warning("All weights are zero — using defaults.")
        custom_weights = None
    else:
        # Normalize so they sum to 1
        custom_weights = {
            "feature": w_feature / total_w,
            "ssim":    w_ssim    / total_w,
            "ocr":     w_ocr     / total_w,
            "hash":    w_hash    / total_w,
        }

    st.divider()
    st.caption(f"{config.APP_TITLE} v{config.VERSION}")
    st.caption(config.APP_DESCRIPTION)

# ── Hero ──────────────────────────────────────────────────────────────

st.title("🔍 Document Duplication Detector")
st.markdown(
    "Upload two photos of documents to determine whether they are images "
    "of the **same physical document** or two different documents."
)
st.divider()

# ── Upload section ────────────────────────────────────────────────────

col_a, col_b = st.columns(2)

with col_a:
    st.subheader("Document A")
    upload_a = st.file_uploader(
        "Upload first document", type=["jpg", "jpeg", "png", "bmp", "tiff", "webp"],
        key="upload_a",
    )
    if upload_a:
        st.image(upload_a, use_container_width=True)

with col_b:
    st.subheader("Document B")
    upload_b = st.file_uploader(
        "Upload second document", type=["jpg", "jpeg", "png", "bmp", "tiff", "webp"],
        key="upload_b",
    )
    if upload_b:
        st.image(upload_b, use_container_width=True)

st.divider()

# ── Run analysis ──────────────────────────────────────────────────────

run_btn = st.button(
    "🔍 Analyse Documents",
    type="primary",
    disabled=(upload_a is None or upload_b is None),
)

if upload_a is None or upload_b is None:
    st.info("Upload both documents above to run the analysis.")
    st.stop()

if not run_btn and "result" not in st.session_state:
    st.stop()

if run_btn:
    try:
        img_a = ingest_uploaded_file(upload_a)
        img_b = ingest_uploaded_file(upload_b)
    except ValueError as e:
        st.error(str(e))
        st.stop()

    with st.spinner("Analysing documents… this may take a moment for OCR."):
        result: DuplicationResult = score_duplication(
            img_a, img_b,
            weights=custom_weights,
            use_ocr=use_ocr,
        )
    st.session_state["result"] = result
    st.session_state["img_a"] = img_a
    st.session_state["img_b"] = img_b

# ── Display results ───────────────────────────────────────────────────

result: DuplicationResult = st.session_state["result"]
img_a = st.session_state["img_a"]
img_b = st.session_state["img_b"]

st.header("Results")

# Verdict badge
verdict_css = {
    "DUPLICATE":        "duplicate",
    "LIKELY DUPLICATE": "likely",
    "INCONCLUSIVE":     "inconclusive",
    "NOT DUPLICATE":    "not-duplicate",
    "ANALYSIS FAILED":  "inconclusive",
}.get(result.verdict, "inconclusive")

st.markdown(
    f'<div class="verdict-badge {verdict_css}">'
    f'{result.verdict} &nbsp;—&nbsp; {result.confidence:.0%} confidence'
    f'</div>',
    unsafe_allow_html=True,
)

# Quality / detection notices
quality = getattr(result, "analysis_quality", "good")
if quality == "failed":
    st.error("Analysis failed — no signal could be computed. Check that the images are valid documents.")
elif quality == "degraded":
    st.warning("Analysis quality is degraded — document boundary was not detected in one or both images.")
if not result.doc_detected_a:
    st.caption("⚠️ Document A: no clear boundary detected — used full image.")
if not result.doc_detected_b:
    st.caption("⚠️ Document B: no clear boundary detected — used full image.")
if getattr(result, "alignment_failed", False):
    st.caption("⚠️ Geometric alignment failed — SSIM computed on unaligned images.")
if not result.ocr_available and use_ocr:
    st.caption("ℹ️ OCR extracted no text from either image — OCR signal excluded.")

st.divider()

# Score breakdown chart
st.subheader("Signal Breakdown")
fig = score_breakdown_chart(
    hash_score=result.hash_score,
    feature_score=result.feature_score,
    ssim_score=result.ssim_score,
    ocr_score=result.ocr_score,
    ocr_available=result.ocr_available,
    confidence=result.confidence,
    verdict=result.verdict,
)
st.pyplot(fig)

st.divider()

# Tabs for detailed views
tab_features, tab_docs, tab_text, tab_export = st.tabs(
    ["Matched Features", "Cropped Documents", "Extracted Text", "Export"]
)

with tab_features:
    st.subheader("ORB Feature Matches")
    st.caption(f"Feature match score: {result.feature_score:.1%}")
    match_pil = cv2_to_pil(result.match_image)
    st.image(match_pil, use_container_width=True)

with tab_docs:
    st.subheader("Side-by-Side Comparison")
    composite = side_by_side(img_a, img_b, labels=("Document A", "Document B"))
    st.image(cv2_to_pil(composite), use_container_width=True)

with tab_text:
    st.subheader("OCR Extracted Text")
    if not result.ocr_available:
        st.info("OCR was disabled or no text was detected in either image.")
    else:
        tc1, tc2 = st.columns(2)
        with tc1:
            st.markdown("**Document A**")
            st.text_area("", value=result.text_a or "(no text found)", height=200,
                         key="text_a_display", disabled=True)
        with tc2:
            st.markdown("**Document B**")
            st.text_area("", value=result.text_b or "(no text found)", height=200,
                         key="text_b_display", disabled=True)
        st.metric("Text Similarity", f"{result.ocr_score:.1%}")

with tab_export:
    st.subheader("Export Report")

    json_str = export_json(result)
    st.download_button(
        "⬇️ Download JSON Report",
        data=json_str.encode("utf-8"),
        file_name="duplication_report.json",
        mime="application/json",
    )

    text_report = generate_text_report(result)
    st.download_button(
        "⬇️ Download Text Report",
        data=text_report.encode("utf-8"),
        file_name="duplication_report.txt",
        mime="text/plain",
    )

    match_bytes = numpy_to_bytes(result.match_image)
    st.download_button(
        "⬇️ Download Feature Match Image",
        data=match_bytes,
        file_name="feature_matches.png",
        mime="image/png",
    )

    with st.expander("Preview JSON"):
        st.json(json_str)
