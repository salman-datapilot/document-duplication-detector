# ZATCA X-Ray Scan Analysis & Comparison System — POC

> **AI-powered X-ray image comparison for border inspection workflows**

## 🎯 Purpose

This Proof of Concept demonstrates how AI and computer vision can automate the comparison of truck and cargo X-ray images captured at different times or locations. The system identifies:

- Changes in truck structure
- Additions or removals in cargo
- Suspicious anomalies between historical and current scans

Built for **ZATCA** to evaluate technical feasibility before full enterprise deployment.

---

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- pip

### Installation

```bash
# Navigate to the project
cd zatca_xray_poc

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # macOS/Linux
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

### Generate Sample Images (Optional)

If you don't have real X-ray images, generate synthetic test images:

```bash
python generate_samples.py
```

### Run the Application

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`.

---

## 📁 Project Structure

```
zatca_xray_poc/
│
├── app.py                    # Main Streamlit application
├── config.py                 # Central configuration
├── requirements.txt          # Python dependencies
├── generate_samples.py       # Generate synthetic test images
├── README.md                 # This file
│
├── data/
│   ├── sample_images/        # Sample X-ray images
│   ├── metadata/
│   │   └── scans.csv         # Scan metadata database
│   └── outputs/              # Exported reports
│
├── modules/
│   ├── ingestion.py          # Image loading & validation
│   ├── matcher.py            # Plate-based scan matching
│   ├── preprocessing.py      # Normalisation & alignment
│   ├── comparison.py         # Diff & SSIM comparison engine
│   ├── anomaly_detection.py  # Contour & severity detection
│   ├── visualization.py      # Overlays, heatmaps, composites
│   ├── reporting.py          # JSON/CSV/text export
│   └── utils.py              # Shared utilities
│
└── assets/
    └── sample_ui_images/     # UI screenshots
```

---

## 🧪 Usage Guide

### Mode A — Manual Comparison

1. Select **Manual Upload** in the sidebar
2. Upload a **previous scan** and a **current scan**
3. Adjust sensitivity and method in the sidebar
4. Click **🚀 Run Comparison Analysis**
5. Review results and export

### Mode B — Metadata-Based Matching

1. Select **Metadata Matching** in the sidebar
2. Choose a plate number from the dropdown
3. The system retrieves the latest two scans automatically
4. Click **🚀 Run Comparison Analysis**

### Controls

| Control | Description |
|---------|-------------|
| **Comparison Method** | Absolute Diff, SSIM, or Combined |
| **Sensitivity** | Lower = more sensitive detection |
| **Min Anomaly Area** | Filter out small noise regions |
| **Denoising** | Non-local means noise reduction |
| **CLAHE** | Contrast-limited adaptive histogram equalisation |
| **Align (ORB)** | Feature-based image registration |

---

## 📊 Output Formats

### JSON Report

```json
{
  "report_generated_at": "2026-03-28T10:00:00+00:00",
  "comparison_method": "Combined (Diff + SSIM)",
  "ssim_score": 0.8234,
  "anomaly_summary": {
    "total_regions": 3,
    "anomaly_score": 0.45,
    "severity": "medium"
  },
  "regions": [
    {
      "id": 1,
      "bbox": {"x": 120, "y": 200, "w": 80, "h": 60},
      "confidence": 0.72,
      "severity": "high"
    }
  ]
}
```

### Annotated Image

PNG with colour-coded bounding boxes:
- 🟢 Green = Low severity
- 🟡 Orange = Medium severity
- 🔴 Red = High severity

### CSV Summary

One row per detected anomaly region with area, confidence, and location.

---

## ⚠️ Known Limitations

- **Demo-grade only** — not validated for production customs inspection
- No deep learning models; uses classical CV methods
- Image alignment may fail on very dissimilar images
- No GPU acceleration (not needed at POC scale)
- Metadata matching is file-based (no database)
- No authentication or multi-user support

---

## 🗺️ Future Roadmap

This POC is designed to evolve into an enterprise system:

| Phase | Enhancement |
|-------|-------------|
| **API Layer** | REST API for ingestion from border systems |
| **Database** | PostgreSQL/TimescaleDB for scan indexing |
| **Deep Learning** | Custom anomaly detection models trained on ZATCA data |
| **GPU** | CUDA acceleration for batch processing |
| **Containerisation** | Docker + Kubernetes for on-prem deployment |
| **Multi-user** | Role-based access control for operators |
| **Audit Trail** | Immutable logging of all comparisons |
| **Feedback Loop** | Operator labels improve model accuracy |
| **Device Support** | Adapters for multiple X-ray scanner manufacturers |
| **Batch Processing** | Queue-based processing for high throughput |

---

## 📄 License

Internal use — ZATCA Proof of Concept.
