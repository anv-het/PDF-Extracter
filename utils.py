"""
utils.py - Shared utilities, configuration, and helper functions for the PDF parser.

Provides:
- ExtractionConfig: Centralized configuration for all extraction modules
- Tesseract/OCR setup and image preprocessing
- Progress tracking (save/load/resume)
- Timeout wrappers for camelot and page rendering
- Rectangle merging, region filtering, and bounding-box helpers
- Logging setup
"""

import os
import io
import re
import json
import time
import shutil
import logging
import subprocess
import threading
import warnings
from pathlib import Path
from collections import defaultdict

import fitz  # PyMuPDF
from PIL import Image, ImageEnhance

# ---------------------------------------------------------------------------
# Optional dependency: pytesseract
# ---------------------------------------------------------------------------
try:
    import pytesseract
    OCR_AVAILABLE = True
except ImportError:
    pytesseract = None
    OCR_AVAILABLE = False

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger("pdf_parser")


def setup_logging(level=logging.INFO, log_file=None):
    """Configure the shared logger for the entire project."""
    fmt = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger.setLevel(level)

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(level)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # Optional file handler
    if log_file:
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(level)
        fh.setFormatter(fmt)
        logger.addHandler(fh)


# ---------------------------------------------------------------------------
# Tesseract auto-detection
# ---------------------------------------------------------------------------
def locate_tesseract():
    """Try to find the tesseract executable on the system."""
    # 1. Environment variable
    env_cmd = os.environ.get("TESSERACT_CMD") or os.environ.get("TESSERACT_PATH")
    if env_cmd and os.path.exists(env_cmd):
        return env_cmd

    # 2. System PATH
    which = shutil.which("tesseract")
    if which:
        return which

    # 3. Common Windows locations
    common_paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files\Tesseract\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract\tesseract.exe",
    ]
    for p in common_paths:
        if os.path.exists(p):
            return p

    return None


def configure_tesseract():
    """Locate tesseract and configure pytesseract if available."""
    if not OCR_AVAILABLE:
        logger.warning("pytesseract not installed – OCR features disabled.")
        return False

    path = locate_tesseract()
    if path:
        try:
            pytesseract.pytesseract.tesseract_cmd = path
            ver = subprocess.run(
                [path, "--version"], capture_output=True, text=True, timeout=5
            )
            logger.info("Tesseract found: %s -> %s", path, ver.stdout.splitlines()[0])
            return True
        except Exception:
            logger.info("Tesseract found at %s (version check skipped)", path)
            return True
    else:
        logger.warning(
            "tesseract binary not found in PATH or common locations – OCR will fail."
        )
        return False


# ---------------------------------------------------------------------------
# ExtractionConfig
# ---------------------------------------------------------------------------
class ExtractionConfig:
    """
    Centralised, non-hardcoded configuration for every extraction module.

    Instantiate with ``fast_mode=True`` for speed-optimised defaults.
    All thresholds are tuneable after construction.
    """

    def __init__(self, fast_mode=False):
        self.fast_mode = fast_mode

        # --- Layout detection ---
        self.enable_layout_detection = True
        self.layout_confidence_threshold = 0.7

        # --- Table extraction ---
        self.enable_table_extraction = True
        self.table_export_formats = ["markdown"] if fast_mode else ["csv", "json", "markdown"]
        self.handle_merged_cells = not fast_mode

        # --- Chart extraction ---
        self.enable_chart_extraction = True
        self.extract_chart_data = True
        self.generate_chart_description = not fast_mode

        # --- Image extraction ---
        self.enable_image_extraction = True
        self.apply_ocr = not fast_mode
        self.save_images = True

        # --- Text extraction ---
        self.preserve_formatting = True
        self.handle_multicolumn = True
        self.remove_duplicates = not fast_mode
        self.min_text_length = 5

        # --- Multi-column detection ---
        self.column_detection_threshold = 20
        self.min_column_width = 60

        # --- Chart/graph detection thresholds ---
        self.min_chart_size = 50
        self.min_chart_area_ratio = 0.003 if not fast_mode else 0.012
        self.min_vector_area_ratio = 0.005 if not fast_mode else 0.015
        self.min_graphical_block_ratio = 0.02
        self.chart_merge_threshold = 20
        self.page_render_threshold = 0.30 if not fast_mode else 0.10
        self.enable_page_render = True
        self.page_render_zoom = 5

        # --- Vector chart detection ---
        self.chart_grid_size = 20 if fast_mode else 15
        self.chart_min_drawings_per_cell = 2
        self.chart_min_width = 70
        self.chart_max_width = 850
        self.chart_min_height = 60
        self.chart_max_height = 750
        self.chart_merge_distance = 15

        # --- Performance ---
        self.max_concurrent_pages = 3 if fast_mode else 1
        self.skip_complex_chart_detection = fast_mode
        self.skip_text_ocr_fallback = fast_mode
        self.batch_file_operations = fast_mode
        self.chart_extraction_zoom = 3 if fast_mode else 4

        # --- Aggressive speed optimisations ---
        self.skip_small_images = fast_mode
        self.limit_ocr_operations = fast_mode
        self.skip_duplicate_text_detection = fast_mode
        self.use_fast_table_detection = fast_mode
        self.skip_image_preprocessing = fast_mode
        self.batch_size = 50 if fast_mode else 10
        self.memory_limit_mb = 100 if fast_mode else 500

        # --- Timeouts ---
        self.camelot_timeout = 8 if fast_mode else 30
        self.page_render_timeout = 3 if fast_mode else 15
        self.ocr_timeout = 1 if fast_mode else 10


# ---------------------------------------------------------------------------
# Progress tracking
# ---------------------------------------------------------------------------
def load_progress(progress_file="progress.json"):
    """Load processing progress from a JSON file."""
    if os.path.exists(progress_file):
        try:
            with open(progress_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {"processed_pdfs": [], "current": None}
    return {"processed_pdfs": [], "current": None}


def save_progress(progress, progress_file="progress.json"):
    """Persist processing progress to a JSON file."""
    try:
        with open(progress_file, "w", encoding="utf-8", newline="\n") as f:
            json.dump(progress, f, indent=2, ensure_ascii=False)
    except Exception as e:
        logger.warning("Could not save progress: %s", e)


def is_pdf_processed(pdf_name, progress):
    """Return True if *pdf_name* has already been processed."""
    return pdf_name in progress.get("processed_pdfs", [])


def set_current_pdf(pdf_name, progress, progress_file="progress.json"):
    """Mark *pdf_name* as the currently-processing PDF."""
    progress["current"] = pdf_name
    save_progress(progress, progress_file)


def clear_current_pdf(progress, progress_file="progress.json"):
    """Remove the currently-processing marker."""
    progress.pop("current", None)
    save_progress(progress, progress_file)


# ---------------------------------------------------------------------------
# Timeout helpers
# ---------------------------------------------------------------------------
def timeout_camelot_read(pdf_path, pages, flavor="lattice", timeout=30, config=None):
    """
    Run ``camelot.read_pdf`` inside a thread with a timeout.

    Returns the TableList on success, or *None* on timeout / error.
    """
    import camelot

    if config:
        timeout = config.camelot_timeout

    result = {"tables": None, "error": None}

    def _worker():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    tables = camelot.read_pdf(
                        pdf_path, pages=pages, flavor=flavor, backend="ghostscript"
                    )
                except Exception:
                    tables = camelot.read_pdf(
                        pdf_path, pages=pages, flavor=flavor, backend="pdfium"
                    )
            result["tables"] = tables
        except Exception as e:
            result["error"] = str(e)

    thread = threading.Thread(target=_worker)
    thread.start()
    thread.join(timeout)

    if thread.is_alive():
        result["error"] = "Timeout: Table extraction took too long"
        return None
    if result["error"]:
        return None
    return result["tables"]


def timeout_page_render(fitz_page, timeout=10, zoom=1, config=None):
    """
    Render a PyMuPDF page as PNG bytes inside a thread with a timeout.

    Returns raw PNG bytes on success, or *None* on timeout / error.
    """
    if config:
        timeout = config.page_render_timeout

    result = {"bytes": None, "error": None}

    def _worker():
        try:
            pix = fitz_page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
            result["bytes"] = pix.tobytes("png")
        except Exception as e:
            result["error"] = str(e)

    thread = threading.Thread(target=_worker)
    thread.start()
    thread.join(timeout)

    if thread.is_alive():
        return None
    if result["error"]:
        return None
    return result["bytes"]


# ---------------------------------------------------------------------------
# OCR helpers
# ---------------------------------------------------------------------------
def preprocess_image_for_ocr(img, img_width, img_height):
    """Up-scale small images and enhance contrast/sharpness for better OCR."""
    try:
        if max(img_width, img_height) < 300:
            scale = 300 / max(img_width, img_height)
            img = img.resize(
                (int(img_width * scale), int(img_height * scale)),
                Image.Resampling.LANCZOS,
            )
        if img.mode != "RGB":
            img = img.convert("RGB")
        img = ImageEnhance.Contrast(img).enhance(1.5)
        img = ImageEnhance.Sharpness(img).enhance(1.3)
        return img
    except Exception:
        return img


def extract_text_from_image_ocr(
    image_bytes, img_width=0, img_height=0, is_chart=False, config=None
):
    """
    Run OCR on raw image bytes and return the extracted text string.

    Respects *config.fast_mode* to skip expensive preprocessing.
    """
    if not OCR_AVAILABLE:
        return "OCR not available"

    if config and config.fast_mode:
        if img_width > 0 and img_height > 0:
            if max(img_width, img_height) < 100:
                return "[Too small – skipped for speed]"
            if img_width * img_height > 1_000_000:
                return "[Too large – skipped for speed]"

    try:
        img = Image.open(io.BytesIO(image_bytes))

        if config and config.skip_image_preprocessing:
            pass  # use as-is
        elif is_chart or (img_width > 0 and (img_width >= 80 or img_height >= 60)):
            img = preprocess_image_for_ocr(img, img.width, img.height)

        max_attempts = 1 if (config and config.fast_mode) else 3
        for attempt in range(max_attempts):
            try:
                text = pytesseract.image_to_string(img)
                return text.strip() if text and text.strip() else "No text detected"
            except (FileNotFoundError, PermissionError, OSError) as exc:
                if attempt == max_attempts - 1:
                    return f"OCR failed: {exc}"
                time.sleep(0.1)
            except Exception as exc:
                return f"OCR failed: {exc}"
    except Exception as exc:
        return f"Image processing failed: {exc}"

    return "OCR failed: unknown error"


# ---------------------------------------------------------------------------
# Rectangle / region utilities
# ---------------------------------------------------------------------------
def merge_rectangles(rects, threshold=20):
    """Merge overlapping or nearby ``fitz.Rect`` objects."""
    if not rects:
        return []

    merged = []
    for rect in rects:
        merged_flag = False
        for i, m in enumerate(merged):
            if (
                rect.intersects(m)
                or abs(rect.x0 - m.x1) < threshold
                or abs(m.x0 - rect.x1) < threshold
                or abs(rect.y0 - m.y1) < threshold
                or abs(m.y0 - rect.y1) < threshold
            ):
                merged[i] = fitz.Rect(
                    min(rect.x0, m.x0),
                    min(rect.y0, m.y0),
                    max(rect.x1, m.x1),
                    max(rect.y1, m.y1),
                )
                merged_flag = True
                break
        if not merged_flag:
            merged.append(rect)
    return merged


def filter_table_regions(chart_regions, table_regions, overlap_threshold=0.6):
    """
    Remove chart regions that significantly overlap with known table regions.

    Both inputs are lists of ``(x0, y0, x1, y1)`` tuples.
    """
    if not table_regions or not chart_regions:
        return chart_regions

    filtered = []
    for cx0, cy0, cx1, cy1 in chart_regions:
        chart_area = (cx1 - cx0) * (cy1 - cy0)
        if chart_area <= 0:
            continue

        overlaps_table = False
        for tx0, ty0, tx1, ty1 in table_regions:
            ix0 = max(cx0, tx0)
            iy0 = max(cy0, ty0)
            ix1 = min(cx1, tx1)
            iy1 = min(cy1, ty1)
            if ix1 > ix0 and iy1 > iy0:
                if (ix1 - ix0) * (iy1 - iy0) / chart_area > overlap_threshold:
                    overlaps_table = True
                    break

        if not overlaps_table:
            filtered.append((cx0, cy0, cx1, cy1))
    return filtered


def get_cell_bbox(rects):
    """Return the bounding box ``(x0, y0, x1, y1)`` for a list of ``fitz.Rect``."""
    if not rects:
        return None
    return (
        min(r.x0 for r in rects),
        min(r.y0 for r in rects),
        max(r.x1 for r in rects),
        max(r.y1 for r in rects),
    )


def regions_should_merge(bbox1, bbox2, max_gap):
    """Return True if two bounding boxes are close enough to be merged."""
    if bbox1 is None or bbox2 is None:
        return False
    x1_min, y1_min, x1_max, y1_max = bbox1
    x2_min, y2_min, x2_max, y2_max = bbox2
    x_gap = max(x1_min - x2_max, x2_min - x1_max, 0)
    y_gap = max(y1_min - y2_max, y2_min - y1_max, 0)
    return x_gap <= max_gap * 1.2 and y_gap <= max_gap * 1.2


def split_overlapping_chart_regions(regions, config, fitz_page=None):
    """
    Split chart regions that contain multiple distinct charts using dynamic
    whitespace analysis. Also deduplicates fully-contained regions.
    """
    if not regions:
        return regions

    # --- deduplicate contained regions ---
    unique = []
    for i, r1 in enumerate(regions):
        contained = False
        for j, r2 in enumerate(regions):
            if i != j:
                if r2[0] <= r1[0] and r2[1] <= r1[1] and r2[2] >= r1[2] and r2[3] >= r1[3]:
                    if not (
                        abs(r1[0] - r2[0]) < 10
                        and abs(r1[1] - r2[1]) < 10
                        and abs(r1[2] - r2[2]) < 10
                        and abs(r1[3] - r2[3]) < 10
                    ):
                        contained = True
                        break
        if not contained:
            unique.append(r1)

    split_regions = []
    for region in unique:
        x0, y0, x1, y1 = region
        width = x1 - x0
        height = y1 - y0

        if fitz_page and height > 250:
            try:
                drawings = fitz_page.get_drawings()
                region_rect = fitz.Rect(x0, y0, x1, y1)

                y_histogram = {}
                for drawing in drawings:
                    draw_rect = drawing.get("rect")
                    if draw_rect and region_rect.intersects(draw_rect):
                        y_start = int(max(draw_rect.y0, y0))
                        y_end = int(min(draw_rect.y1, y1))
                        for y in range(y_start, y_end + 1):
                            y_histogram[y] = y_histogram.get(y, 0) + 1

                if y_histogram:
                    densities = list(y_histogram.values())
                    avg_density = sum(densities) / len(densities)
                    low_thresh = max(1, avg_density * 0.2)
                    min_gap = max(20, height * 0.05)

                    gap_start = None
                    gaps = []
                    for y in range(int(y0), int(y1)):
                        if y_histogram.get(y, 0) <= low_thresh:
                            if gap_start is None:
                                gap_start = y
                        else:
                            if gap_start is not None:
                                if y - gap_start >= min_gap:
                                    gaps.append((gap_start + y) / 2)
                                gap_start = None
                    if gap_start is not None and int(y1) - gap_start >= min_gap:
                        gaps.append((gap_start + y1) / 2)

                    if gaps:
                        gaps.sort()
                        prev = y0
                        for gy in gaps:
                            if gy - prev > 50:
                                split_regions.append((x0, prev, x1, gy))
                                prev = gy
                        if y1 - prev > 50:
                            split_regions.append((x0, prev, x1, y1))
                    else:
                        split_regions.append(region)
                else:
                    split_regions.append(region)
            except Exception:
                if height > 400:
                    n = max(2, int(height / 250))
                    sh = height / n
                    for k in range(n):
                        sy0 = y0 + k * sh
                        sy1 = y0 + (k + 1) * sh
                        if sy1 - sy0 > 50:
                            split_regions.append((x0, sy0, x1, sy1))
                else:
                    split_regions.append(region)
        elif width > 400 and width > height * 1.8:
            mid = x0 + width / 2
            split_regions.append((x0, y0, mid, y1))
            split_regions.append((mid, y0, x1, y1))
        else:
            split_regions.append(region)

    return split_regions


# ---------------------------------------------------------------------------
# Text formatting helpers
# ---------------------------------------------------------------------------
def format_text_content(text, fast_mode=False):
    """Clean and structure extracted text for final output."""
    if not text or not text.strip():
        return "No text content found on this page."

    if fast_mode:
        text = text.replace("**:**", ":").replace("**: **", ": ").replace("**", "")
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    lines = text.split("\n")
    cleaned = []
    prev_empty = False

    for line in lines:
        line = line.strip()

        if not line:
            if not prev_empty:
                cleaned.append("")
                prev_empty = True
            continue

        prev_empty = False
        line = line.replace("**:**", ":").replace("**: **", ": ").replace("**", "")

        if line.startswith("=") and len(set(line)) == 1:
            cleaned.append(line)
            continue

        if line.startswith("[COLUMN") and line.endswith("]"):
            cleaned.append("")
            cleaned.append(line)
            cleaned.append("")
            continue

        if line.isupper() or line.endswith(":"):
            if cleaned and cleaned[-1] != "":
                cleaned.append("")
            cleaned.append(line)
            cleaned.append("")
            continue

        if (
            len(line) < 100
            and line[0].isupper()
            and not any(
                line.startswith(p)
                for p in [
                    "The ",
                    "This ",
                    "It ",
                    "As ",
                    "In ",
                    "On ",
                    "At ",
                    "To ",
                    "For ",
                ]
            )
        ):
            if cleaned and cleaned[-1] != "" and not cleaned[-1].endswith(":"):
                cleaned.append("")

        cleaned.append(line)

    result = "\n".join(cleaned)
    while "\n\n\n" in result:
        result = result.replace("\n\n\n", "\n\n")
    return result.strip()
