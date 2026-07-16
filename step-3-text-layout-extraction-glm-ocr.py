"""Step 3 (GLM-OCR variant): per-page text extraction + spatial layout grid.

step-3-text-layout-extraction.py rides docling's per-page native-vs-OCR
fork. This module replaces that backend with Z.ai's hosted `glm-ocr`
layout-parsing endpoint (https://docs.z.ai/api-reference/tools/layout-parsing)
but keeps the same output contract: the same Word/PageExtraction shape, the
same .words.jsonl/.txt/.viz.png files via the same save_extraction(), so
callers don't need to know which backend produced them.

The API's granularity is coarser than docling's: instead of per-word boxes,
`layout_parsing` returns one box per BLOCK (paragraph, table, or formula)
plus a reading-order index, with the block's text/HTML/LaTeX in `content`
and a bbox_2d in ABSOLUTE PIXELS of glm-ocr's own per-page raster
(data_info.pages[i].width/height) - not normalized to [0, 1] as the docs'
prose suggested; confirmed by inspecting a real response (label "image"
carries no text and is skipped, same as docling never producing words for
pure figures). Recovering
per-word boxes is therefore a two-level version of the docling module's
_split_ocr_line_cell heuristic: a block's height is split evenly into one
band per '\\n'-separated line (or per HTML table row), and each line's words
get a slice of its band proportional to character count. There is no
per-word confidence (the endpoint reports only token usage), so every word
has conf=None; from_ocr is always True since everything here comes from a
VLM, not a native-text fork.

Every document is sent whole: a single image, or a PDF up to
MAX_PAGES_PER_REQUEST pages, costs exactly one HTTP call; longer PDFs are
split into the fewest calls that respect the endpoint's per-request page
ceiling (start_page_id/end_page_id) rather than one call per page.

Requires the ZAI_API_KEY environment variable (never hardcode the key in
source - ZaiClient() reads it from the environment automatically). A local
.env file with ZAI_API_KEY=... is picked up too, via load_dotenv() below.

Known limitations (beyond the coarser block-level source geometry):
- Word boxes are in the LOCAL RENDERED IMAGE's pixel space (top-left
  origin), not PDF points. For a plain image input this is a 1:1 pass
  through of bbox_2d (we upload and render the same file, so the scale
  factor is 1.0); for a PDF, bbox_2d is scaled from glm-ocr's own
  data_info.pages[i].width/height onto our local pypdfium2 render, since
  the two rasters generally use different DPIs.
- Table cell positions are an even-split approximation (no colspan/rowspan
  handling); layout_parsing gives one box for the whole table.
- "text"/"formula" content comes back markdown-decorated (headings,
  emphasis, stray code fences, container tags like <div>), confirmed by
  running this module against a real document; _clean_markdown() strips
  that decoration before words are split out.
"""

from __future__ import annotations

import base64
import json
import re
import statistics
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Union

from dotenv import load_dotenv
from PIL import Image, ImageDraw

if TYPE_CHECKING:
    from zai import ZaiClient

# Populates os.environ from a local .env file (if present) so ZaiClient()'s
# default lookup of ZAI_API_KEY finds it without the caller having to
# export it into the shell first.
load_dotenv()

# Bounding-box overlay colors by block label - not part of the serialized
# .words.jsonl schema (see Word.label), just the visualization PNG.
LABEL_BOX_COLORS = {
    "text": (0, 120, 255),
    "table": (40, 200, 80),
    "formula": (255, 140, 0),
}
BOX_LINE_WIDTH = 2

# Local render resolution for the bbox-overlay PNG. bbox_2d comes back in
# glm-ocr's own per-page raster (data_info.pages), which extract_text_layout
# rescales onto whatever resolution pypdfium2 renders here - so unlike the
# docling module, RENDER_SCALE just picks a legible pixel resolution and
# never has to match a specific DPI/point space.
RENDER_SCALE = 2.0

# A vertical gap larger than this many line pitches renders as a blank line
# in the spatial text (capped, so a half-empty page doesn't become one).
BLANK_LINE_PITCH_RATIO = 1.8
MAX_BLANK_LINES = 2

# Guard rail for the measured character width used to map x -> column.
MIN_CHAR_WIDTH_PT = 2.0

# https://docs.z.ai/api-reference/tools/layout-parsing size/page limits.
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_PDF_BYTES = 50 * 1024 * 1024
MAX_PAGES_PER_REQUEST = 30


@dataclass
class Word:
    """One word with its box in local rendered-image pixels, top-left origin.

    label ("text"/"table"/"formula") is kept only to color the bbox overlay
    and is NOT part of to_dict(), so .words.jsonl stays schema-identical to
    the docling version.
    """

    text: str
    bbox: Tuple[float, float, float, float]  # (l, t, r, b)
    line: int = 0
    size: float = 0.0  # line-band height in local pixels
    conf: Optional[float] = None  # always None: the endpoint has no per-word score
    from_ocr: bool = True  # always True: every word comes from the glm-ocr VLM
    label: str = "text"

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
    source: str  # "ocr" | "empty"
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
# GLM-OCR API call
# ---------------------------------------------------------------------------


def _mime_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return "application/pdf"
    if suffix in (".jpg", ".jpeg"):
        return "image/jpeg"
    if suffix == ".png":
        return "image/png"
    raise ValueError(f"Unsupported file type for GLM-OCR: {suffix}")


def _encode_data_uri(path: Path) -> str:
    mime = _mime_type(path)
    data = path.read_bytes()
    limit = MAX_PDF_BYTES if mime == "application/pdf" else MAX_IMAGE_BYTES
    if len(data) > limit:
        raise ValueError(
            f"{path.name} is {len(data) / 1e6:.1f} MB, over GLM-OCR's "
            f"{limit / 1e6:.0f} MB limit for {mime}"
        )
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def _pdf_page_count(path: Path) -> int:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(path)
    try:
        return len(pdf)
    finally:
        pdf.close()


def _pages_from_response(resp) -> List[Tuple[list, Tuple[float, float]]]:
    """Pair each page's layout elements with the (width, height) glm-ocr
    measured that page's raster at (data_info.pages) - bbox_2d is in that
    raster's absolute pixel space, so callers need this to rescale it."""
    details = resp.layout_details or []
    sizes = (resp.data_info.pages if resp.data_info else None) or []
    return [(d, (float(s.width), float(s.height))) for d, s in zip(details, sizes)]


def _call_layout_parsing(
    client: "ZaiClient", source: Path
) -> List[Tuple[list, Tuple[float, float]]]:
    """Send the whole document to glm-ocr and return, per page, its layout
    elements plus glm-ocr's own page raster size, chunking PDFs over
    MAX_PAGES_PER_REQUEST into the fewest calls that respect the endpoint's
    per-request page ceiling - not one call per page.
    """
    data_uri = _encode_data_uri(source)

    if source.suffix.lower() != ".pdf":
        resp = client.layout_parsing.create(model="glm-ocr", file=data_uri)
        return _pages_from_response(resp)

    num_pages = _pdf_page_count(source)
    pages: List[Tuple[list, Tuple[float, float]]] = []
    for start in range(1, num_pages + 1, MAX_PAGES_PER_REQUEST):
        end = min(start + MAX_PAGES_PER_REQUEST - 1, num_pages)
        resp = client.layout_parsing.create(
            model="glm-ocr", file=data_uri, start_page_id=start, end_page_id=end
        )
        pages.extend(_pages_from_response(resp))
    return pages


def _render_page_images(source: Path, num_pages: int) -> Dict[int, Image.Image]:
    """Render each page locally for the bbox-overlay PNG. extract_text_layout
    rescales bbox_2d from glm-ocr's own page raster onto whatever resolution
    this renders at, so RENDER_SCALE is free to pick anything legible."""
    if source.suffix.lower() == ".pdf":
        import pypdfium2 as pdfium

        images: Dict[int, Image.Image] = {}
        pdf = pdfium.PdfDocument(source)
        try:
            for i in range(min(num_pages, len(pdf))):
                images[i + 1] = pdf[i].render(scale=RENDER_SCALE).to_pil().convert("RGB")
        finally:
            pdf.close()
        return images
    return {1: Image.open(source).convert("RGB")}


def _draw_bbox_overlay(image: Image.Image, words: List[Word]) -> Image.Image:
    """Draw each word's box on a copy of the page image, colored by the
    source block's layout label (LABEL_BOX_COLORS)."""
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    for w in words:
        color = LABEL_BOX_COLORS.get(w.label, (128, 128, 128))
        draw.rectangle(w.bbox, outline=color, width=BOX_LINE_WIDTH)
    return overlay


# ---------------------------------------------------------------------------
# Layout blocks -> words (one level deeper than step-3's OCR-line splitting)
# ---------------------------------------------------------------------------


class _TableHTMLParser(HTMLParser):
    """Minimal <tr>/<td>/<th> text extractor - no colspan/rowspan handling,
    since layout_parsing gives one box for the whole table and cell
    positions are re-derived by even split in _block_to_lines."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: List[List[str]] = []
        self._cell: Optional[List[str]] = None

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            self._cell = []

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th") and self._cell is not None:
            if self.rows:
                self.rows[-1].append("".join(self._cell).strip())
            self._cell = None

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)


def _table_html_to_rows(html: str) -> List[str]:
    parser = _TableHTMLParser()
    parser.feed(html)
    return ["  ".join(cell for cell in row if cell) for row in parser.rows if any(row)]


_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CODE_FENCE_RE = re.compile(r"^```\w*$")
_HEADING_RE = re.compile(r"^#{1,6}\s+")


def _clean_markdown(text: str) -> str:
    """Strip the markdown/HTML decoration glm-ocr wraps "text"/"formula"
    content in (container tags, code fences, heading markers, emphasis)
    so extracted words match the underlying document text rather than the
    model's markdown rendering of it - confirmed present by running this
    module against a real document (e.g. "*Pursuant to State Law...*",
    "## ENTER AMOUNT PAID", stray ```markdown``` fences)."""
    text = _HTML_TAG_RE.sub("", text)
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line or _CODE_FENCE_RE.match(line):
            continue
        line = _HEADING_RE.sub("", line)
        line = line.replace("**", "").replace("__", "").strip("*_")
        if line:
            lines.append(line)
    return "\n".join(lines)


def _line_words_from_span(
    text: str, bbox: Tuple[float, float, float, float], line_no: int, label: str
) -> List[Word]:
    """Distribute one text line across its box by proportional char width.

    Mirrors step-3-text-layout-extraction.py's _split_ocr_line_cell: true
    word boxes are unknown, so each word gets a slice of the line box
    proportional to its character count.
    """
    l, t, r, b = bbox
    tokens = text.split()
    if not tokens:
        return []
    if len(tokens) == 1:
        return [Word(tokens[0], (l, t, r, b), line=line_no, size=b - t, label=label)]
    total_chars = sum(len(tok) for tok in tokens) + len(tokens) - 1
    char_w = (r - l) / max(total_chars, 1)
    words: List[Word] = []
    cursor = l
    for tok in tokens:
        w_r = cursor + len(tok) * char_w
        words.append(Word(tok, (cursor, t, w_r, b), line=line_no, size=b - t, label=label))
        cursor = w_r + char_w  # skip the inter-word space
    return words


def _block_to_lines(
    detail, scale_x: float, scale_y: float, line_no_start: int
) -> Tuple[List[List[Word]], int]:
    """Turn one layout block into 1+ word lines.

    layout_parsing's granularity stops at the block (paragraph / table /
    formula), so multi-line content is re-split evenly across the block's
    height - one band per row - and each row's words are distributed
    across the block's width by character count. "image" blocks (figures)
    carry no extractable text and are skipped.

    scale_x/scale_y map bbox_2d from glm-ocr's own page raster onto the
    caller's local rendered image (1.0 for a directly-uploaded image, since
    it's the same raster; a DPI ratio for a PDF page).
    """
    if detail.bbox_2d is None or len(detail.bbox_2d) != 4 or not detail.content:
        return [], line_no_start

    x1, y1, x2, y2 = detail.bbox_2d
    l, t, r, b = x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y

    if detail.label == "table":
        rows = _table_html_to_rows(detail.content)
    elif detail.label in ("text", "formula"):
        rows = [ln for ln in _clean_markdown(detail.content).splitlines() if ln.strip()]
    else:  # "image" or any future label: no extractable text
        return [], line_no_start

    if not rows:
        return [], line_no_start

    row_h = (b - t) / len(rows)
    lines: List[List[Word]] = []
    line_no = line_no_start
    for i, row_text in enumerate(rows):
        row_t, row_b = t + i * row_h, t + (i + 1) * row_h
        words = _line_words_from_span(row_text, (l, row_t, r, row_b), line_no, detail.label)
        if words:
            lines.append(words)
            line_no += 1
    return lines, line_no


def _page_words_and_lines(
    details: list, scale_x: float, scale_y: float
) -> Tuple[List[Word], List[List[Word]]]:
    lines: List[List[Word]] = []
    line_no = 1
    for detail in sorted(details, key=lambda d: d.index):
        new_lines, line_no = _block_to_lines(detail, scale_x, scale_y, line_no)
        lines.extend(new_lines)
    words = [w for line in lines for w in line]
    return words, lines


# ---------------------------------------------------------------------------
# Lines -> spatial grid (identical heuristic to step-3-text-layout-extraction.py)
# ---------------------------------------------------------------------------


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
    source: Union[str, Path], client: Optional["ZaiClient"] = None
) -> List[PageExtraction]:
    """Extract words + spatial text for every page via glm-ocr's layout_parsing.

    client: reuse a ZaiClient across calls; defaults to a fresh one reading
    ZAI_API_KEY from the environment (never hardcode the key in source).
    """
    from zai import ZaiClient

    source = Path(source)
    client = client or ZaiClient()
    pages_raw = _call_layout_parsing(client, source)
    page_images = _render_page_images(source, len(pages_raw))

    pages: List[PageExtraction] = []
    for page_no, (details, (api_w, api_h)) in enumerate(pages_raw, start=1):
        image = page_images.get(page_no)
        img_w, img_h = (float(image.width), float(image.height)) if image else (0.0, 0.0)
        # 1.0 when glm-ocr measured the same raster we're rendering (e.g. a
        # directly-uploaded image); a DPI ratio when it's a separately
        # rendered PDF page.
        scale_x = img_w / api_w if api_w else 1.0
        scale_y = img_h / api_h if api_h else 1.0
        words, lines = _page_words_and_lines(details, scale_x, scale_y)
        pages.append(
            PageExtraction(
                page_no,
                "ocr" if words else "empty",
                img_w,
                img_h,
                words,
                _render_spatial_text(lines),
                image,
            )
        )
    return pages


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
    # PNG/JPG/PDF to process; edit this path to point at your input. Requires
    # the ZAI_API_KEY environment variable to be set (never hardcode it here).
    input_path = Path(
        "/Users/trung/test-project/doc-layout-extraction/tests/images/processed/test_3_processed.png"
    )
    out_dir = Path(__file__).parent / "extracted"

    extracted = extract_text_layout(input_path)
    # "_glm_ocr" suffix keeps this alongside the docling run's
    # test_3_processed.page1.* files in extracted/ for a direct comparison.
    save_extraction(extracted, out_dir, f"{input_path.stem}_glm_ocr")
    for p in extracted:
        print(f"--- page {p.page_no} [{p.source}] {len(p.words)} words ---")
        print(p.spatial_text)
