"""
Generate Synthetic Sample Document Images
==========================================
Creates three pairs of document images for testing the duplication detector:

  Pair 1 — same_doc_A / same_doc_B
      Two photos of the same ID card (different lighting/angle) → DUPLICATE

  Pair 2 — diff_id_A / diff_id_B
      Two different ID cards with same layout but different content → NOT DUPLICATE

  Pair 3 — doc_contract / doc_invoice
      A contract and an invoice — completely different document types → NOT DUPLICATE

Run:  python generate_samples.py
"""

import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
import config

config.SAMPLE_IMAGES_DIR.mkdir(parents=True, exist_ok=True)


# ── Shared drawing helpers ────────────────────────────────────────────

def _blank(w: int, h: int, bg: tuple = (245, 240, 230)) -> Image.Image:
    return Image.new("RGB", (w, h), bg)


def _draw_logo_box(draw: ImageDraw.Draw, x: int, y: int, label: str, color: tuple):
    draw.rectangle([x, y, x + 80, y + 30], fill=color)
    draw.text((x + 5, y + 6), label, fill="white")


def _add_camera_noise(img_np: np.ndarray, sigma: float = 8.0) -> np.ndarray:
    noise = np.random.normal(0, sigma, img_np.shape).astype(np.int16)
    return np.clip(img_np.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _perspective_warp(img_np: np.ndarray, strength: float = 0.04) -> np.ndarray:
    h, w = img_np.shape[:2]
    d = int(min(h, w) * strength)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([
        [random.randint(0, d), random.randint(0, d)],
        [w - random.randint(0, d), random.randint(0, d)],
        [w - random.randint(0, d), h - random.randint(0, d)],
        [random.randint(0, d), h - random.randint(0, d)],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img_np, M, (w, h), borderValue=(200, 195, 185))


# ── ID Card builder ───────────────────────────────────────────────────

_ID_DATA = [
    {
        "name": "Ahmed Al-Rashidi",
        "id_no": "1092837465",
        "dob": "15/03/1988",
        "expiry": "14/03/2028",
        "photo_color": (180, 140, 110),
    },
    {
        "name": "Sara Mohammed",
        "id_no": "2038471965",
        "dob": "22/07/1995",
        "expiry": "21/07/2030",
        "photo_color": (160, 120, 100),
    },
]


def _make_id_card(data: dict, w: int = 640, h: int = 400) -> np.ndarray:
    img = _blank(w, h, (250, 248, 240))
    draw = ImageDraw.Draw(img)

    # Header bar
    draw.rectangle([0, 0, w, 55], fill=(0, 82, 147))
    draw.text((15, 10), "NATIONAL IDENTITY CARD", fill="white")
    draw.text((15, 30), "بطاقة الهوية الوطنية", fill=(200, 230, 255))

    # Logo box
    _draw_logo_box(draw, w - 100, 8, " GOV ", (200, 50, 50))

    # Photo placeholder
    draw.rectangle([20, 75, 150, 210], fill=data["photo_color"], outline=(100, 100, 100))
    draw.text((55, 135), "PHOTO", fill=(220, 220, 220))

    # Fields
    fields = [
        ("Full Name",   data["name"]),
        ("ID Number",   data["id_no"]),
        ("Date of Birth", data["dob"]),
        ("Expiry Date", data["expiry"]),
    ]
    y = 80
    for label, value in fields:
        draw.text((170, y),      label + ":",  fill=(80, 80, 80))
        draw.text((170, y + 18), value,        fill=(10, 10, 10))
        draw.line([(170, y + 36), (w - 20, y + 36)], fill=(200, 200, 200), width=1)
        y += 46

    # Barcode strip
    draw.rectangle([20, 330, w - 20, 370], fill=(30, 30, 30))
    for i in range(0, w - 40, 6):
        bw = random.randint(1, 4)
        draw.rectangle([20 + i, 332, 20 + i + bw, 368], fill=(255, 255, 255))

    # Footer
    draw.rectangle([0, h - 25, w, h], fill=(0, 82, 147))
    draw.text((15, h - 18), f"ID: {data['id_no']}   Valid until: {data['expiry']}", fill="white")

    return np.array(img)[:, :, ::-1]  # RGB→BGR


# ── Contract builder ──────────────────────────────────────────────────

def _make_contract(w: int = 640, h: int = 820) -> np.ndarray:
    img = _blank(w, h, (255, 255, 252))
    draw = ImageDraw.Draw(img)

    draw.text((w // 2 - 80, 20), "SERVICE AGREEMENT", fill=(20, 20, 20))
    draw.line([(40, 50), (w - 40, 50)], fill=(0, 0, 0), width=2)

    lines = [
        'This Service Agreement ("Agreement") is entered into as of',
        'January 1, 2025, between ACME Corp ("Service Provider") and',
        'the undersigned client ("Client").',
        "",
        "1. SERVICES",
        "The Service Provider agrees to provide consulting services",
        "as outlined in Schedule A attached hereto.",
        "",
        "2. PAYMENT TERMS",
        "Client agrees to pay monthly retainer of USD 5,000.",
        "",
        "3. TERM",
        "This Agreement commences on the date above and continues",
        "for twelve (12) months unless earlier terminated.",
        "",
        "4. CONFIDENTIALITY",
        "Both parties agree to maintain strict confidentiality",
        "regarding each other's proprietary information.",
        "",
        "5. GOVERNING LAW",
        "This Agreement shall be governed by the laws of",
        "the Kingdom of Saudi Arabia.",
        "",
        "Signed:",
        "",
        "________________________    ________________________",
        "Service Provider            Client",
    ]
    y = 70
    for line in lines:
        draw.text((40, y), line, fill=(30, 30, 30))
        y += 22

    return np.array(img)[:, :, ::-1]


# ── Invoice builder ───────────────────────────────────────────────────

def _make_invoice(w: int = 640, h: int = 820) -> np.ndarray:
    img = _blank(w, h, (255, 255, 252))
    draw = ImageDraw.Draw(img)

    draw.rectangle([0, 0, w, 80], fill=(40, 60, 100))
    draw.text((20, 15), "INVOICE", fill="white")
    draw.text((20, 40), "Invoice #: INV-2025-00482", fill=(200, 220, 255))

    draw.text((w - 200, 15), "Date: 2025-06-09", fill="white")
    draw.text((w - 200, 40), "Due:  2025-07-09", fill=(200, 220, 255))

    draw.text((20, 100), "Bill To:", fill=(60, 60, 60))
    draw.text((20, 118), "Global Trading LLC", fill=(10, 10, 10))
    draw.text((20, 136), "123 Business Park, Riyadh", fill=(10, 10, 10))

    # Table header
    draw.rectangle([20, 180, w - 20, 200], fill=(40, 60, 100))
    draw.text((25,  183), "Description",  fill="white")
    draw.text((360, 183), "Qty",          fill="white")
    draw.text((420, 183), "Unit Price",   fill="white")
    draw.text((530, 183), "Total",        fill="white")

    items = [
        ("Consulting Services — April", "10 hrs", "500.00", "5,000.00"),
        ("Software License",            "1",      "1,200.00", "1,200.00"),
        ("Support & Maintenance",       "1 mo",   "300.00",   "300.00"),
    ]
    y = 205
    for desc, qty, unit, total in items:
        draw.text((25,  y), desc,  fill=(20, 20, 20))
        draw.text((360, y), qty,   fill=(20, 20, 20))
        draw.text((420, y), unit,  fill=(20, 20, 20))
        draw.text((530, y), total, fill=(20, 20, 20))
        draw.line([(20, y + 18), (w - 20, y + 18)], fill=(200, 200, 200), width=1)
        y += 25

    draw.text((400, y + 15), "TOTAL DUE:  SAR 6,500.00", fill=(20, 20, 20))

    return np.array(img)[:, :, ::-1]


# ── Main ──────────────────────────────────────────────────────────────

def main():
    random.seed(42)
    np.random.seed(42)
    out = config.SAMPLE_IMAGES_DIR

    # Pair 1: Same ID card, two different camera captures → DUPLICATE
    id_card = _make_id_card(_ID_DATA[0])
    photo_a = _add_camera_noise(id_card, sigma=3)
    photo_b = _perspective_warp(_add_camera_noise(id_card, sigma=4), strength=0.015)
    cv2.imwrite(str(out / "same_doc_A.jpg"), photo_a)
    cv2.imwrite(str(out / "same_doc_B.jpg"), photo_b)
    print("Pair 1 (DUPLICATE):     same_doc_A.jpg / same_doc_B.jpg")

    # Pair 2: Two different ID cards (same format, different people) → NOT DUPLICATE
    card_1 = _make_id_card(_ID_DATA[0])
    card_2 = _make_id_card(_ID_DATA[1])
    cv2.imwrite(str(out / "diff_id_A.jpg"), _add_camera_noise(card_1, sigma=5))
    cv2.imwrite(str(out / "diff_id_B.jpg"), _add_camera_noise(card_2, sigma=5))
    print("Pair 2 (NOT DUPLICATE): diff_id_A.jpg / diff_id_B.jpg")

    # Pair 3: Contract vs invoice → NOT DUPLICATE
    contract = _make_contract()
    invoice  = _make_invoice()
    cv2.imwrite(str(out / "doc_contract.jpg"), _add_camera_noise(contract, sigma=4))
    cv2.imwrite(str(out / "doc_invoice.jpg"),  _add_camera_noise(invoice, sigma=4))
    print("Pair 3 (NOT DUPLICATE): doc_contract.jpg / doc_invoice.jpg")

    print(f"\nSample images written to: {out}")


if __name__ == "__main__":
    main()
