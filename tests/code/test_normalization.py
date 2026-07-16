"""Regression tests for the image-normalization stages (no docling/OCR).

The pipeline is deliberately rotation-only: quad/perspective correction
was removed after a mis-crop cost test_1 its entire header, and measured
extraction quality favored plain deskew (see step_2_normalization.py).
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

import step_2_normalization as norm

IMAGE_DIR = Path(__file__).parent.parent / "images"
IMAGE_PATHS = sorted(IMAGE_DIR.glob("*.jpg"))


def _load(path):
    return cv2.imread(str(path))


@pytest.mark.parametrize("angle", [5.0, 30.0], ids=lambda a: f"{a:g}deg")
def test_skew_estimation_and_rotation_cancel_out(angle):
    # page of horizontal lines, rotated a known amount (30deg exercises
    # the widened MAX_TEXT_SKEW_DEGREES range)
    img = np.full((800, 600), 255, np.uint8)
    for y in range(100, 700, 40):
        cv2.line(img, (50, y), (550, y), 0, 3)
    matrix = cv2.getRotationMatrix2D((300, 400), angle, 1.0)
    rotated = cv2.warpAffine(img, matrix, (600, 800), borderValue=255)
    bgr = cv2.cvtColor(rotated, cv2.COLOR_GRAY2BGR)

    corrected = norm._correct_text_skew(bgr)
    residual = norm._estimate_skew_angle(corrected)
    assert residual is not None and abs(residual) < 1.0


def test_rotate_small_angle_keeps_canvas_size():
    # below the clip threshold, any border fill is riskier than the tiny
    # corner loss (see _rotate_bgr)
    bgr = np.zeros((400, 300, 3), np.uint8)
    out = norm._rotate_bgr(bgr, 1.5)
    assert out.shape == bgr.shape


def test_rotate_large_angle_preserves_corner_content():
    # above the threshold the canvas expands so corner content survives:
    # a magenta marker at the extreme corner must still exist afterwards
    bgr = np.full((400, 300, 3), 200, np.uint8)
    bgr[:20, :20] = (255, 0, 255)
    out = norm._rotate_bgr(bgr, 20.0)
    assert out.shape[0] > 400 and out.shape[1] > 300
    marker = (out[:, :, 0] > 200) & (out[:, :, 1] < 50) & (out[:, :, 2] > 200)
    assert marker.sum() >= 200


def test_dewarp_grayscale_returns_image(capsys):
    pytest.importorskip("page_dewarp")
    bgr = _load(IMAGE_PATHS[0])
    out = norm._dewarp_page_grayscale(bgr)
    assert out is not None and out.ndim == 3 and out.size > 0


def test_lighting_preserves_colored_banner():
    # white page with a shadow gradient and a solid navy banner with text
    height, width = 600, 800
    shade = np.linspace(140, 235, width, dtype=np.uint8)
    bgr = np.dstack([np.tile(shade, (height, 1))] * 3)
    cv2.rectangle(bgr, (100, 250), (700, 330), (120, 50, 10), -1)  # navy banner
    cv2.putText(bgr, "PAYMENT DUE", (150, 305), cv2.FONT_HERSHEY_SIMPLEX,
                1.5, (255, 255, 255), 3)

    out = norm._normalize_lighting(bgr)

    banner = out[260:320, 400:600]
    hsv = cv2.cvtColor(banner, cv2.COLOR_BGR2HSV)
    # banner must stay saturated (not flattened to white)
    assert hsv[:, :, 1].mean() > 80
    # banner text must keep contrast against its background
    gray = cv2.cvtColor(out[250:330, 100:700], cv2.COLOR_BGR2GRAY)
    assert gray.max() - gray.min() > 60
    # the shadowed paper side must have been brightened
    assert out[:200, :150].mean() > bgr[:200, :150].mean() + 15
