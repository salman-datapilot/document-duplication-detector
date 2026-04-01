"""
Generate Synthetic Sample X-Ray Images
=======================================

Creates pairs of fake "truck scan" images with deliberate
differences so the comparison pipeline has something to work with.

Run:  python generate_samples.py
"""

import os
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import config

OUTPUT_DIR = config.SAMPLE_IMAGES_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WIDTH, HEIGHT = 512, 512
RNG = np.random.default_rng(42)


def make_base_truck(seed: int = 0) -> np.ndarray:
    """
    Draw a simplified side-view truck silhouette resembling an X-ray scan.
    Uses random noise + geometric shapes.
    """
    rng = np.random.default_rng(seed)
    img = rng.integers(10, 35, size=(HEIGHT, WIDTH), dtype=np.uint8)

    # Ground line
    cv2.line(img, (0, HEIGHT - 40), (WIDTH, HEIGHT - 40), 60, 2)

    # Chassis / frame
    cv2.rectangle(img, (30, HEIGHT - 200), (WIDTH - 30, HEIGHT - 45), 55, -1)
    cv2.rectangle(img, (30, HEIGHT - 200), (WIDTH - 30, HEIGHT - 45), 90, 2)

    # Cab
    cv2.rectangle(img, (WIDTH - 130, HEIGHT - 300), (WIDTH - 30, HEIGHT - 195), 70, -1)
    cv2.rectangle(img, (WIDTH - 130, HEIGHT - 300), (WIDTH - 30, HEIGHT - 195), 110, 2)
    # Windshield
    cv2.rectangle(img, (WIDTH - 120, HEIGHT - 290), (WIDTH - 70, HEIGHT - 250), 40, -1)

    # Wheels
    for cx in [100, 200, WIDTH - 80]:
        cv2.circle(img, (cx, HEIGHT - 45), 30, 100, -1)
        cv2.circle(img, (cx, HEIGHT - 45), 30, 130, 2)
        cv2.circle(img, (cx, HEIGHT - 45), 12, 60, -1)

    # Cargo area — rectangular boxes
    cargo_y_base = HEIGHT - 195
    boxes = [
        (50, cargo_y_base - 80, 140, cargo_y_base - 10),
        (150, cargo_y_base - 100, 250, cargo_y_base - 10),
        (260, cargo_y_base - 70, 340, cargo_y_base - 10),
        (100, cargo_y_base - 150, 200, cargo_y_base - 85),
    ]
    for (x1, y1, x2, y2) in boxes:
        intensity = rng.integers(50, 90)
        cv2.rectangle(img, (x1, y1), (x2, y2), int(intensity), -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), int(intensity + 30), 1)

    # Add some internal detail lines
    for _ in range(15):
        x1 = rng.integers(40, WIDTH - 140)
        y1 = rng.integers(HEIGHT - 350, HEIGHT - 60)
        x2 = x1 + rng.integers(20, 80)
        y2 = y1 + rng.integers(-10, 10)
        cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), int(rng.integers(40, 80)), 1)

    # Add noise
    noise = rng.normal(0, 5, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return img


def add_anomaly_objects(img: np.ndarray, seed: int = 99) -> np.ndarray:
    """
    Add 'hidden' objects / cargo changes to simulate anomalies.
    """
    rng = np.random.default_rng(seed)
    modified = img.copy()

    # Add a new dense object (e.g. hidden contraband)
    cx, cy = 180, HEIGHT - 280
    cv2.ellipse(modified, (cx, cy), (35, 20), 30, 0, 360, 140, -1)
    cv2.ellipse(modified, (cx, cy), (35, 20), 30, 0, 360, 160, 2)

    # Add a rectangular package
    cv2.rectangle(modified, (300, HEIGHT - 320), (370, HEIGHT - 270), 120, -1)
    cv2.rectangle(modified, (300, HEIGHT - 320), (370, HEIGHT - 270), 150, 2)

    # Remove a cargo box (make area darker)
    cv2.rectangle(modified, (50, HEIGHT - 275), (140, HEIGHT - 205), 25, -1)

    # Shift a box slightly
    cv2.rectangle(modified, (270, HEIGHT - 265), (350, HEIGHT - 205), 75, -1)

    # Add dense circle (pipe-like)
    cv2.circle(modified, (400, HEIGHT - 250), 15, 160, -1)

    return modified


def generate_pair(
    pair_id: int,
    base_seed: int,
    anomaly_seed: int,
) -> None:
    """Generate a (previous, current) scan pair with differences."""
    base = make_base_truck(base_seed)
    modified = add_anomaly_objects(base, anomaly_seed)

    # Apply slight perspective to modified to simulate repositioning
    rng = np.random.default_rng(anomaly_seed + 1000)
    noise2 = rng.normal(0, 3, modified.shape).astype(np.int16)
    modified = np.clip(modified.astype(np.int16) + noise2, 0, 255).astype(np.uint8)

    prev_name = f"truck_scan_{pair_id * 2 - 1:02d}.png"
    curr_name = f"truck_scan_{pair_id * 2:02d}.png"

    cv2.imwrite(str(OUTPUT_DIR / prev_name), base)
    cv2.imwrite(str(OUTPUT_DIR / curr_name), modified)
    print(f"  ✅ Pair {pair_id}: {prev_name} / {curr_name}")


def main():
    print("Generating synthetic X-ray sample images...")
    print(f"Output directory: {OUTPUT_DIR}\n")

    pairs = [
        (1, 42, 99),
        (2, 77, 200),
        (3, 123, 456),
        (4, 314, 271),
    ]

    for pair_id, base_seed, anom_seed in pairs:
        generate_pair(pair_id, base_seed, anom_seed)

    print(f"\n🎉 Generated {len(pairs) * 2} images in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
