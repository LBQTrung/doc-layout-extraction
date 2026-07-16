"""Clean up phone photos of paper documents (invoices, forms) into a flat,
well-lit, upright image ready for a downstream document parser: rotate text
back to horizontal, upright the page, and normalize lighting/glare without
destroying colored regions. Perspective is deliberately NOT corrected by
default: on photos where the page meets the frame edge there are no page
corners to warp from, and the measured extraction quality of rotation-only
preprocessing beats both quad-warping (which once cropped away a whole
header) and dewarping (docling extracts less from the flattened result -
see process_document_photo).

This module only normalizes the image; OCR/markdown extraction happens in a
later pipeline step (see tests/test_extraction_quality.py for the docling
configuration whose numbers are quoted throughout).

Besides `pip install -r requirements.txt`, this also needs the `tesseract`
binary on PATH (e.g. `brew install tesseract` / `apt install tesseract-ocr`)
for page-orientation detection.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np
import pytesseract
from jdeskew.estimator import get_angle
from PIL import Image

ImageInput = Union[str, Path, bytes, Image.Image]

# Fine text-line skew handled by jdeskew; _correct_page_orientation below
# handles the remaining 0/90/180/270 case. Measured on rotated copies of
# tests/images: jdeskew stays within +-0.4deg of the true angle up to
# 40deg on text-dense pages, and degrades to a harmless ~0 estimate (a
# no-op) on sparse/graphic-heavy ones - so 40 widens coverage without a
# misrotation risk.
MAX_TEXT_SKEW_DEGREES = 40.0

# Tesseract's OSD confidence has no fixed scale; empirically, both correct
# and incorrect reads can score low, so this only filters out near-zero
# "no real signal" cases rather than acting as a strict quality bar.
MIN_ORIENTATION_CONFIDENCE = 1.0


def process_document_photo(image: ImageInput, dewarp: bool = False) -> Image.Image:
    """Deskew, upright and relight a document photo; return the clean image.

    dewarp=True additionally flattens perspective/curvature with
    page-dewarp's cubic-sheet model (needs `pip install page-dewarp`)
    before the standard steps, producing a grayscale, scan-like image
    with every text line visually horizontal even when the page is cut
    off by the camera frame.

    Measured trade-off on tests/images (188 ground-truth facts, extracted
    with the docling config in tests/test_extraction_quality.py): visual
    geometry is clearly better with dewarp, but docling's layout model
    extracts LESS from the flattened result - 179 facts without dewarp
    vs 132 with (one entire bill got classified as a picture). Keep
    dewarp off when the output feeds text extraction; use it when the
    goal is a clean image for human eyes or archival.
    """
    bgr = _load_as_bgr(image)
    if dewarp:
        bgr = _dewarp_page_grayscale(bgr)
    bgr = _correct_text_skew(bgr)
    bgr = _correct_page_orientation(bgr)
    bgr = _normalize_lighting(bgr)
    return _bgr_to_pil(bgr)


# --------------------------------------------------------------------------
# Loading / conversion helpers
# --------------------------------------------------------------------------


def _load_as_pil(image: ImageInput) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    return Image.open(io.BytesIO(image)).convert("RGB")


def _load_as_bgr(image: ImageInput) -> np.ndarray:
    pil_image = _load_as_pil(image)
    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


def _bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


# --------------------------------------------------------------------------
# Optional step: dewarping (perspective + paper curvature)
# --------------------------------------------------------------------------


# Fraction of the short side added as white margin before dewarping.
# Without it (and with the library's default 50px page margins) the page
# boundary estimate cuts into content on close-up photos where the page
# meets the frame edge ("930 GRACELAND CT" -> "ACELAND CT").
DEWARP_PAD_FRACTION = 0.06


def _dewarp_page_grayscale(bgr: np.ndarray) -> np.ndarray:
    """Flatten the page with page-dewarp's cubic-sheet model (grayscale out).

    Opt-in via process_document_photo(dewarp=True); see the trade-off
    documented there. page-dewarp is imported lazily so the default
    pipeline works without it. The library only offers a file-based API,
    hence the temp directory. Falls back to the input unchanged when the
    model finds no text spans to fit.
    """
    try:
        from page_dewarp.image import WarpedImage
        from page_dewarp.options import Config
    except ImportError as e:
        raise ImportError(
            "dewarp=True needs: pip install page-dewarp"
        ) from e

    import tempfile

    pad = int(DEWARP_PAD_FRACTION * min(bgr.shape[:2]))
    padded = cv2.copyMakeBorder(
        bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        source_path = Path(tmpdir) / "page.png"
        cv2.imwrite(str(source_path), padded)
        config = Config(
            NO_BINARY=1, PAGE_MARGIN_X=0, PAGE_MARGIN_Y=0, OUTPUT_DIR=tmpdir
        )
        warped = WarpedImage(str(source_path), config=config)
        if not warped.written:
            return bgr
        result = cv2.imread(str(Path(tmpdir) / "page_thresh.png"))
    return result


# --------------------------------------------------------------------------
# Step 1: rotate text lines back to horizontal (the workhorse - measured
# more reliable end-to-end than any perspective/quad correction attempt)
# --------------------------------------------------------------------------


def _correct_text_skew(bgr: np.ndarray) -> np.ndarray:
    angle = _estimate_skew_angle(bgr)
    if angle is None or abs(angle) < 0.1:
        return bgr
    return _rotate_bgr(bgr, angle)


def _estimate_skew_angle(bgr: np.ndarray) -> Optional[float]:
    """Estimate page skew via jdeskew's Fourier-spectrum radial projection.

    Unlike a Hough-line median, this uses the whole text texture rather
    than a handful of long straight lines, so ruled tables and box borders
    cannot outvote the text. The returned angle follows the
    cv2.getRotationMatrix2D sign convention used by _rotate_bgr.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    angle = float(get_angle(gray, angle_max=MAX_TEXT_SKEW_DEGREES))
    if abs(angle) > MAX_TEXT_SKEW_DEGREES:
        return None
    return angle


# Corner-clip depth (sin(angle) x half-diagonal) below this fraction of
# the short side is accepted as harmless - those wedges hold background
# or page margin. The 4% cut sits between the measured outcomes on
# tests/images: at 2.3deg (clip ~40px) same-canvas beat reflect-expansion
# 43 vs 22 ground-truth facts, at 3.6deg (~63px) and 8.4deg (~150px)
# reflect-expansion won 23 vs 22 and 53 vs 52 while also keeping corner
# text like "Erica S. Gilmore" that same-canvas cut off.
ROTATION_MAX_CLIP_FRACTION = 0.04


def _rotate_bgr(bgr: np.ndarray, angle_degrees: float) -> np.ndarray:
    """Rotate about the center without losing meaningful corner content.

    Two regimes, both forced by docling's layout model (it reads a tilted
    rectangle floating in a uniform border as one big picture and drops
    every OCR cell inside - measured collapse: 139 elements to 4):

    - Small angles: keep the original canvas and accept sub-threshold
      corner clipping; any border fill at all is riskier than the loss.
    - Larger angles: expand the canvas and inpaint the border wedges from
      the surrounding image, leaving no content/border boundary for the
      layout model to key on. White and replicate fills both collapsed
      extraction; mirrored texture (BORDER_REFLECT) kept the score but
      leaked ~60 lines of reversed phantom text into the markdown, since
      OCR happily reads mirror-image writing. Inpainting diffuses only
      color, so there is nothing to read.
    """
    height, width = bgr.shape[:2]
    center = (width / 2, height / 2)
    matrix = cv2.getRotationMatrix2D(center, angle_degrees, 1.0)

    radians = np.radians(angle_degrees)
    clip_depth = abs(np.sin(radians)) * np.hypot(height, width) / 2
    if clip_depth <= ROTATION_MAX_CLIP_FRACTION * min(height, width):
        return cv2.warpAffine(
            bgr, matrix, (width, height), borderValue=(255, 255, 255)
        )

    cos, sin = abs(np.cos(radians)), abs(np.sin(radians))
    new_width = int(height * sin + width * cos)
    new_height = int(height * cos + width * sin)
    matrix[0, 2] += (new_width - width) / 2
    matrix[1, 2] += (new_height - height) / 2

    rotated = cv2.warpAffine(
        bgr, matrix, (new_width, new_height), borderValue=(255, 255, 255)
    )
    # analytic wedge mask: destination pixels that fall outside the source
    # frame; dilated a few px to also cover the warp's anti-aliased seam
    source_frame = np.full((height, width), 255, np.uint8)
    inside = cv2.warpAffine(source_frame, matrix, (new_width, new_height), borderValue=0)
    wedge_mask = cv2.dilate(
        np.uint8(inside < 128) * 255, np.ones((5, 5), np.uint8)
    )
    return cv2.inpaint(rotated, wedge_mask, 7, cv2.INPAINT_TELEA)


# --------------------------------------------------------------------------
# Step 2: correct 0/90/180/270 page orientation via Tesseract's OSD
#
# The fine deskew above only untangles the (-45, 45] residual; a photo
# taken sideways or upside down still reads as a wall of correctly
# recognized but out-of-order text once OCR'd, since a downstream OCR
# engine does not reorder for gross page rotation on its own.
# --------------------------------------------------------------------------


def _correct_page_orientation(bgr: np.ndarray) -> np.ndarray:
    """Rotate the page upright using Tesseract's orientation detection.

    OSD needs actual recognizable text, so this is best-effort: any failure
    or low-confidence read leaves the image unchanged rather than guessing.
    """
    try:
        osd = pytesseract.image_to_osd(_bgr_to_pil(bgr), output_type=pytesseract.Output.DICT)
    except pytesseract.TesseractError:
        return bgr

    if osd["orientation_conf"] < MIN_ORIENTATION_CONFIDENCE:
        return bgr

    rotation_by_degrees = {
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }
    rotate_code = rotation_by_degrees.get(osd["rotate"])
    return cv2.rotate(bgr, rotate_code) if rotate_code is not None else bgr


# --------------------------------------------------------------------------
# Step 3: lighting normalization (uneven shadow / mild glare + contrast)
# --------------------------------------------------------------------------


def _normalize_lighting(bgr: np.ndarray) -> np.ndarray:
    """Flatten shadows/glare by dividing out the illumination field.

    The field is estimated only from paper pixels (bright, low saturation,
    after a max-filter that erases thin dark text strokes) and interpolated
    across everything else via normalized convolution. Colored banners and
    solid dark bars are excluded from the estimate, so they inherit the
    illumination of the surrounding paper and keep their own color and
    printed text - subtract/normalize approaches instead flatten any large
    uniform region to white, erasing them. Division (a gain) preserves
    relative contrast; chroma channels are untouched.
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    saturation = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 1]

    text_free = cv2.dilate(l_channel, np.ones((9, 9), np.uint8)).astype(np.float32)
    paper_mask = (
        (saturation < 60) & (text_free > np.median(text_free) * 0.6)
    ).astype(np.float32)

    smoothing_kernel = (151, 151)
    masked_sum = cv2.blur(text_free * paper_mask, smoothing_kernel)
    mask_coverage = cv2.blur(paper_mask, smoothing_kernel)
    illumination = masked_sum / np.maximum(mask_coverage, 1e-4)
    illumination = np.maximum(illumination, 1.0)

    target_level = np.percentile(illumination, 90)
    gain = np.clip(target_level / illumination, 0.5, 2.5)
    l_corrected = np.clip(l_channel.astype(np.float32) * gain, 0, 255).astype(np.uint8)

    normalized_lab = cv2.merge((l_corrected, a_channel, b_channel))
    return cv2.cvtColor(normalized_lab, cv2.COLOR_LAB2BGR)


# --------------------------------------------------------------------------
# Demo: run against the sample photos in tests/images/
# --------------------------------------------------------------------------


def _run_demo() -> None:
    input_dir = Path(__file__).parent / "tests" / "images"
    output_dir = input_dir / "processed"
    output_dir.mkdir(exist_ok=True)

    for image_path in sorted(input_dir.glob("*.jpg")):
        print(f"Processing {image_path.name}...")
        processed_image = process_document_photo(image_path, dewarp=True)

        image_out = output_dir / f"{image_path.stem}_processed.png"
        processed_image.save(image_out)
        print(f"  -> {image_out.name}")


if __name__ == "__main__":
    _run_demo()
