"""Step 3: per-page text extraction + spatial layout grid (docling-based).

Every page hits a fork: does it carry USABLE native text?

- Yes (born-digital PDF): read the programmatic text directly — exact
  characters and coordinates, no OCR.
- No (scan / photo): OCR the page image and get words + coordinates back.

Docling's standard PDF pipeline already makes this decision per page (and
even per REGION, which covers hybrid pages that mix native text with
scanned stamps/signatures): it measures how much of the page is covered by
bitmaps, OCRs only bitmap regions above `bitmap_area_threshold`, switches
to full-page OCR above 75% coverage, and drops OCR cells that overlap
programmatic ones. Native words land in `parsed_page.word_cells`
(from_ocr=False); OCR cells land in `parsed_page.textline_cells`
(from_ocr=True, with a confidence score). This module rides that pipeline
instead of re-implementing the fork, and adds the two things docling does
not give us:

1. The fork can still be WRONG in one direction: a page can have native
   text that is garbage (broken encodings, symbol fonts with no unicode
   map). `_native_text_is_usable` catches that and the page is re-converted
   with `force_full_page_ocr=True`.
2. Everything downstream of the fork is positional HEURISTICS, no ML:
   words are clustered into lines by vertical-interval overlap, ordered by
   x, and finally rendered onto a character grid whose columns are derived
   from the real coordinates — so table columns line up even in plain text.

The docling config (egret-medium layout + RapidOCR) is the reference
configuration measured at 95.2% keyword extraction in
tests/code/test_extraction_quality.py; use ocr_langs=["latin"] for
Vietnamese or other accented-Latin documents. To route the OCR side to a
remote microservice instead of in-process RapidOCR, swap `ocr_options` for
docling's `KserveV2OcrOptions` (or any OcrOptions plugin) — the rest of
this module is agnostic to where the OCR cells came from.

Known limitation: docling's unified TextCell does not expose font names,
so `size` in the word list is the cell-box height in PDF points (the same
font-size proxy docling itself uses for heading detection); there is no
`font` field.

Input can be a PDF (native or scanned) or an image file (e.g. the output
of step 2's photo normalization).
"""

from __future__ import annotations

import json
import statistics
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from PIL import Image, ImageDraw

# Bounding-box overlay colors for the visualization PNG: blue = native text,
# red = OCR. Distinguishing the two on sight is the whole point of the
# overlay, since it's what shows whether the fork picked the right path.
NATIVE_BOX_COLOR = (0, 120, 255)
OCR_BOX_COLOR = (255, 40, 40)
BOX_LINE_WIDTH = 2

# Fraction of the shorter of two words' heights that their vertical
# intervals must overlap to be considered the same text line. 0.5 tolerates
# ascender/descender jitter and OCR box noise without merging adjacent rows.
LINE_OVERLAP_RATIO = 0.5

# A vertical gap larger than this many line pitches renders as a blank line
# in the spatial text (capped, so a half-empty page doesn't become one).
BLANK_LINE_PITCH_RATIO = 1.8
MAX_BLANK_LINES = 2

# Guard rail for the measured character width used to map x -> column.
MIN_CHAR_WIDTH_PT = 2.0

# Native text with more than this fraction of replacement/control/private-use
# characters, or with almost no alphanumerics, is declared unusable and the
# page goes down the OCR path instead.
MAX_BAD_CHAR_RATIO = 0.05
MIN_ALNUM_RATIO = 0.30


@dataclass
class Word:
    """One word with its box in PDF points, top-left origin."""

    text: str
    bbox: Tuple[float, float, float, float]  # (l, t, r, b)
    line: int = 0
    size: float = 0.0  # cell-box height: docling's font-size proxy
    conf: Optional[float] = None  # OCR confidence; None for native text
    from_ocr: bool = False

    def to_dict(self) -> dict:
        d = {
            "text": self.text,
            "bbox": [round(v, 1) for v in self.bbox],
            "line": self.line,
            "size": round(self.size, 1),
        }
        if self.from_ocr:
            d["conf"] = round(self.conf, 2) if self.conf is not None else None
        return d


@dataclass
class PageExtraction:
    page_no: int  # 1-based
    source: str  # "native" | "ocr" | "mixed" | "empty"
    width: float
    height: float
    words: List[Word] = field(default_factory=list)
    spatial_text: str = ""
    image: Optional[Image.Image] = None  # rendered page, for the bbox overlay

    def to_dict(self) -> dict:
        return {
            "page_no": self.page_no,
            "source": self.source,
            "width": round(self.width, 1),
            "height": round(self.height, 1),
            "words": [w.to_dict() for w in self.words],
            "spatial_text": self.spatial_text,
        }


# ---------------------------------------------------------------------------
# docling conversion
# ---------------------------------------------------------------------------


def _build_converter(ocr_langs: List[str], force_full_page_ocr: bool):
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.layout_model_specs import DOCLING_LAYOUT_EGRET_MEDIUM
    from docling.datamodel.pipeline_options import (
        LayoutOptions,
        PdfPipelineOptions,
        RapidOcrOptions,
    )
    from docling.document_converter import (
        DocumentConverter,
        ImageFormatOption,
        PdfFormatOption,
    )

    pipeline_options = PdfPipelineOptions(
        layout_options=LayoutOptions(model_spec=DOCLING_LAYOUT_EGRET_MEDIUM),
        ocr_options=RapidOcrOptions(
            backend="torch",
            lang=list(ocr_langs),
            force_full_page_ocr=force_full_page_ocr,
        ),
        # This step consumes raw text cells; docling's table-structure model
        # adds minutes of inference for output we rebuild positionally anyway.
        do_table_structure=False,
        # Exposes SegmentedPdfPage (word_cells / textline_cells) on each page.
        generate_parsed_pages=True,
    )
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
            InputFormat.IMAGE: ImageFormatOption(pipeline_options=pipeline_options),
        }
    )


def _render_page_images(source: Path, num_pages: int) -> Dict[int, Image.Image]:
    """Render each page as originally seen, for the bbox-overlay visualization.

    Rendered at scale=1.0 (one pixel per PDF point), matching the point-space
    coordinates in parsed_page exactly, so boxes need no extra scale factor.
    """
    if source.suffix.lower() == ".pdf":
        import pypdfium2 as pdfium

        images: Dict[int, Image.Image] = {}
        pdf = pdfium.PdfDocument(source)
        try:
            for i in range(min(num_pages, len(pdf))):
                images[i + 1] = pdf[i].render(scale=1.0).to_pil().convert("RGB")
        finally:
            pdf.close()
        return images
    return {1: Image.open(source).convert("RGB")}


def _draw_bbox_overlay(image: Image.Image, words: List[Word]) -> Image.Image:
    """Draw each word's box on a copy of the page image: blue = native text
    (exact PDF coordinates), red = OCR (measured from the recognized image)."""
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    for w in words:
        color = OCR_BOX_COLOR if w.from_ocr else NATIVE_BOX_COLOR
        draw.rectangle(w.bbox, outline=color, width=BOX_LINE_WIDTH)
    return overlay


def _cell_bbox_topleft(cell, page_height: float) -> Tuple[float, float, float, float]:
    from docling_core.types.doc import CoordOrigin

    bbox = cell.rect.to_bounding_box()
    if bbox.coord_origin == CoordOrigin.BOTTOMLEFT:
        bbox = bbox.to_top_left_origin(page_height)
    return (bbox.l, bbox.t, bbox.r, bbox.b)


# ---------------------------------------------------------------------------
# The fork's failure mode: native text that exists but is unusable
# ---------------------------------------------------------------------------


def _native_text_is_usable(cells) -> bool:
    """Heuristic screen for garbage programmatic text.

    PDFs only guarantee correct RENDERING; symbol-remapped fonts or broken
    ToUnicode tables produce text streams full of U+FFFD, control or
    private-use codepoints that would poison every downstream step.
    """
    text = "".join(c.text for c in cells)
    if not text.strip():
        return False
    n = len(text)
    bad = sum(
        1
        for ch in text
        if ch == "�"
        or (unicodedata.category(ch) in ("Co", "Cc") and ch not in "\t\n\r ")
    )
    alnum = sum(1 for ch in text if ch.isalnum())
    return bad / n <= MAX_BAD_CHAR_RATIO and alnum / n >= MIN_ALNUM_RATIO


# ---------------------------------------------------------------------------
# Cells -> words
# ---------------------------------------------------------------------------


def _split_ocr_line_cell(cell, page_height: float) -> List[Word]:
    """Split a line-level OCR cell into words by proportional x allocation.

    RapidOCR returns one cell per text line. True word boxes are unknown, so
    each word gets a slice of the line box proportional to its character
    count — consistent with this step's position-heuristic (not ML) design.
    Words inherit the line's confidence.
    """
    l, t, r, b = _cell_bbox_topleft(cell, page_height)
    tokens = cell.text.split()
    if not tokens:
        return []
    if len(tokens) == 1:
        return [
            Word(tokens[0], (l, t, r, b), size=b - t, conf=cell.confidence, from_ocr=True)
        ]
    # Character budget including single inter-word spaces.
    total_chars = sum(len(tok) for tok in tokens) + len(tokens) - 1
    char_w = (r - l) / max(total_chars, 1)
    words: List[Word] = []
    cursor = l
    for tok in tokens:
        w_r = cursor + len(tok) * char_w
        words.append(
            Word(tok, (cursor, t, w_r, b), size=b - t, conf=cell.confidence, from_ocr=True)
        )
        cursor = w_r + char_w  # skip the inter-word space
    return words


def _page_words(parsed_page) -> Tuple[List[Word], bool]:
    """Collect words from both sides of the fork for one page.

    Returns (words, native_unusable): native_unusable=True means the page
    HAS programmatic text but it failed the usability screen, so the caller
    should redo the page with forced OCR.
    """
    page_height = parsed_page.dimension.height

    native_cells = [
        c for c in parsed_page.word_cells if not c.from_ocr and c.text.strip()
    ]
    ocr_cells = [c for c in parsed_page.textline_cells if c.from_ocr and c.text.strip()]

    if native_cells and not _native_text_is_usable(native_cells):
        return [], True

    words: List[Word] = []
    for cell in native_cells:
        l, t, r, b = _cell_bbox_topleft(cell, page_height)
        words.append(Word(cell.text.strip(), (l, t, r, b), size=b - t))
    for cell in ocr_cells:
        words.extend(_split_ocr_line_cell(cell, page_height))
    return words, False


# ---------------------------------------------------------------------------
# Positional heuristics: words -> lines -> spatial grid
# ---------------------------------------------------------------------------


def _assign_lines(words: List[Word]) -> List[List[Word]]:
    """Cluster words into text lines by vertical-interval overlap.

    Native PDFs carry no reliable reading order (only draw order), so line
    membership is derived purely from geometry: a word joins the current
    line when its [top, bottom] interval overlaps the line's running
    interval by at least LINE_OVERLAP_RATIO of the smaller height.
    """
    if not words:
        return []
    ordered = sorted(words, key=lambda w: (w.bbox[1], w.bbox[0]))
    lines: List[List[Word]] = []
    line_t, line_b = ordered[0].bbox[1], ordered[0].bbox[3]
    current = [ordered[0]]
    for w in ordered[1:]:
        t, b = w.bbox[1], w.bbox[3]
        overlap = min(line_b, b) - max(line_t, t)
        min_h = max(min(line_b - line_t, b - t), 1e-6)
        if overlap / min_h >= LINE_OVERLAP_RATIO:
            current.append(w)
            # Running interval tracks the line's core band; averaging keeps
            # one outlier box from swallowing the next line.
            line_t = (line_t + t) / 2
            line_b = (line_b + b) / 2
        else:
            lines.append(current)
            current = [w]
            line_t, line_b = t, b
    lines.append(current)

    for i, line in enumerate(lines, start=1):
        line.sort(key=lambda w: w.bbox[0])
        for w in line:
            w.line = i
    return lines


def _median_char_width(words: List[Word]) -> float:
    widths = [(w.bbox[2] - w.bbox[0]) / len(w.text) for w in words if len(w.text) > 0]
    if not widths:
        return MIN_CHAR_WIDTH_PT
    return max(statistics.median(widths), MIN_CHAR_WIDTH_PT)


def _render_spatial_text(lines: List[List[Word]]) -> str:
    """Lay words onto a character grid measured from their real coordinates.

    Column = x offset from the leftmost word divided by the measured median
    character width, so columns and table cells stay aligned in plain text.
    """
    if not lines:
        return ""
    all_words = [w for line in lines for w in line]
    char_w = _median_char_width(all_words)
    left_origin = min(w.bbox[0] for w in all_words)

    # Median vertical pitch between consecutive lines, for blank-line gaps.
    tops = [min(w.bbox[1] for w in line) for line in lines]
    pitches = [b - a for a, b in zip(tops, tops[1:]) if b - a > 0]
    pitch = statistics.median(pitches) if pitches else 0.0

    out: List[str] = []
    prev_top: Optional[float] = None
    for line, top in zip(lines, tops):
        if prev_top is not None and pitch > 0:
            gap = (top - prev_top) / pitch
            if gap >= BLANK_LINE_PITCH_RATIO:
                out.extend([""] * min(int(gap) - 1, MAX_BLANK_LINES))
        prev_top = top

        row = ""
        for w in line:
            col = round((w.bbox[0] - left_origin) / char_w)
            if col <= len(row):
                col = len(row) + (1 if row else 0)
            row = row.ljust(col) + w.text
        out.append(row)
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def extract_text_layout(
    source: Union[str, Path],
    ocr_langs: Optional[List[str]] = None,
    force_ocr: bool = False,
) -> List[PageExtraction]:
    """Extract words + spatial text for every page of a PDF or image.

    ocr_langs: RapidOCR language pack names — ["english"] (default) or
    ["latin"] for Vietnamese/accented-Latin documents.
    force_ocr: skip the fork entirely and OCR every page (native text is
    discarded); also used internally to redo pages with unusable text.
    """
    langs = ocr_langs or ["english"]
    source = Path(source)
    converter = _build_converter(langs, force_full_page_ocr=force_ocr)
    result = converter.convert(source)

    pages: List[PageExtraction] = []
    redo: List[int] = []
    for page_no, page in enumerate(result.pages, start=1):
        parsed = page.parsed_page
        if parsed is None:
            pages.append(PageExtraction(page_no, "empty", 0.0, 0.0))
            continue
        words, native_unusable = _page_words(parsed)
        if native_unusable and not force_ocr:
            redo.append(page_no)
        pages.append(
            PageExtraction(
                page_no,
                _classify(words),
                parsed.dimension.width,
                parsed.dimension.height,
                words,
            )
        )

    # Second pass for pages whose native text failed the usability screen:
    # re-convert just those pages with full-page OCR forced.
    if redo:
        force_converter = _build_converter(langs, force_full_page_ocr=True)
        for page_no in redo:
            redo_result = force_converter.convert(source, page_range=(page_no, page_no))
            parsed = redo_result.pages[0].parsed_page
            if parsed is None:
                continue
            words, _ = _page_words(parsed)
            pages[page_no - 1] = PageExtraction(
                page_no,
                "ocr" if words else "empty",
                parsed.dimension.width,
                parsed.dimension.height,
                words,
            )

    page_images = _render_page_images(source, len(pages))
    for page in pages:
        page.image = page_images.get(page.page_no)
        lines = _assign_lines(page.words)
        page.spatial_text = _render_spatial_text(lines)
    return pages


def _classify(words: List[Word]) -> str:
    if not words:
        return "empty"
    ocr = sum(w.from_ocr for w in words)
    if ocr == 0:
        return "native"
    if ocr == len(words):
        return "ocr"
    return "mixed"


def save_extraction(
    pages: List[PageExtraction], out_dir: Union[str, Path], stem: str
) -> None:
    """Write <stem>.pageN.words.jsonl + <stem>.pageN.txt + <stem>.pageN.viz.png per page."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for page in pages:
        base = out_dir / f"{stem}.page{page.page_no}"
        with open(f"{base}.words.jsonl", "w", encoding="utf-8") as f:
            for w in page.words:
                f.write(json.dumps(w.to_dict(), ensure_ascii=False) + "\n")
        Path(f"{base}.txt").write_text(page.spatial_text, encoding="utf-8")
        if page.image is not None:
            _draw_bbox_overlay(page.image, page.words).save(f"{base}.viz.png")


if __name__ == "__main__":
    # PDF or image file to process; edit this path to point at your input.
    input_path = Path(
        "/Users/trung/test-project/doc-layout-extraction/tests/images/processed/test_1_processed.png"
    )
    out_dir = Path(__file__).parent / "extracted"

    extracted = extract_text_layout(input_path)
    save_extraction(extracted, out_dir, input_path.stem)
    for p in extracted:
        print(f"--- page {p.page_no} [{p.source}] {len(p.words)} words ---")
        print(p.spatial_text)
