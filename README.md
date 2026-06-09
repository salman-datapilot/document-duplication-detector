# Document Duplication Detector

> Determine whether two camera-captured document photos are images of the same physical document.

Upload two photos of a document (ID card, utility bill, contract, passport, etc.) and the system returns a **DUPLICATE / NOT DUPLICATE** verdict with a confidence score, using four complementary signals: SIFT feature matching, SSIM, perceptual hashing, and OCR text comparison.

---

## Quick Start

**Requirements:** Python 3.9+

```bash
pip install -r requirements.txt

# Generate sample test images (optional)
python generate_samples.py

# Launch the app
streamlit run app.py
```

Opens at `http://localhost:8501`.

---

## How It Works

Each pair of document images goes through a 4-signal pipeline:

| Signal | Weight | What it detects |
|--------|--------|----------------|
| SIFT Feature Matching | 45% | Matching keypoints (content-level similarity) |
| SSIM | 20% | Pixel-structure similarity after geometric alignment |
| Perceptual Hash (pHash + dHash + wHash) | 15% | Overall visual fingerprint |
| OCR Text Similarity | 20% | Matching text content (names, numbers, dates) |

**Verdict thresholds (combined score):**

| Score | Verdict |
|-------|---------|
| ≥ 85% | DUPLICATE |
| 70–84% | LIKELY DUPLICATE |
| 40–69% | INCONCLUSIVE |
| < 40% | NOT DUPLICATE |

The OCR signal is critical for distinguishing same-format different-content documents (e.g. two different ID cards that share the same layout but have different names and numbers).

---

## Document Detection

Before comparison, the system attempts to automatically detect the document boundary in each photo (handles desk/hand backgrounds), perspective-correct it to a flat top-down view, and crop it. If no clear boundary is found, the full image is used as a fallback.

---

## Project Structure

```
document-duplication-detector/
├── app.py                        # Streamlit web UI
├── config.py                     # Central configuration & thresholds
├── requirements.txt
├── generate_samples.py           # Generate synthetic test document pairs
│
├── modules/
│   ├── document_detector.py      # Boundary detection + perspective correction
│   ├── feature_matcher.py        # SIFT keypoint matching + RANSAC homography
│   ├── hash_comparator.py        # pHash / dHash / wHash comparison
│   ├── ocr_extractor.py          # EasyOCR text extraction + similarity
│   ├── duplication_scorer.py     # Combines all signals → DuplicationResult
│   ├── preprocessing.py          # Letterbox resize + CLAHE brightness normalisation
│   ├── ingestion.py              # Image loading from uploads / filesystem
│   ├── visualization.py          # Match-line drawing + score breakdown chart
│   ├── reporting.py              # JSON + text report export
│   └── utils.py                  # Shared image helpers
│
└── data/
    ├── sample_images/            # Generated test document pairs
    └── outputs/                  # Exported reports
```

---

## Sample Test Pairs

`generate_samples.py` creates three pairs for testing:

| Files | Expected verdict |
|-------|-----------------|
| `same_doc_A.jpg` / `same_doc_B.jpg` | DUPLICATE — same ID card, different camera captures |
| `diff_id_A.jpg` / `diff_id_B.jpg` | NOT DUPLICATE — two different ID cards, same format |
| `doc_contract.jpg` / `doc_invoice.jpg` | NOT DUPLICATE — entirely different document types |

---

## Export Formats

Results can be exported from the **Export** tab:

- **JSON** — structured report with all signal scores and metadata
- **Text** — human-readable summary
- **PNG** — feature match visualization image

---

## Configuration

All thresholds and weights are in `config.py`:

```python
COMPARISON_WEIGHTS = {"feature": 0.45, "ssim": 0.20, "ocr": 0.20, "hash": 0.15}
VERDICT_THRESHOLDS = {"duplicate": 0.85, "likely_duplicate": 0.70, "inconclusive": 0.40}
OCR_LANGUAGES = ["en", "ar"]   # English + Arabic
SIFT_N_FEATURES = 5000
```

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `streamlit` | Web UI |
| `opencv-python-headless` | SIFT, homography, image processing |
| `easyocr` | Text extraction |
| `imagehash` | Perceptual hashing |
| `scikit-image` | SSIM computation |
| `numpy`, `Pillow`, `matplotlib` | Core utilities |
