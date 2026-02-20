"""
image_parser.py - Embedded image extraction and classification module.

Responsibilities:
- Extract all embedded (raster) images from each page via PyMuPDF
- Classify images (Icon, Diagram, Photo, Chart/Graph) using pixel analysis
- Run OCR on extracted images when enabled
- Preserve bounding boxes, dimensions, and page numbers
- Avoid duplicate extraction across strategies
"""

import io
import logging

import fitz  # PyMuPDF
from PIL import Image

from utils import (
    ExtractionConfig,
    OCR_AVAILABLE,
    extract_text_from_image_ocr,
)

logger = logging.getLogger("pdf_parser.image")


# ============================================================================
# Image type classification
# ============================================================================

def analyze_image_type(image_bytes, ext="png", config=None):
    """
    Classify an image as *Icon/Small Image*, *Diagram*, *Chart/Graph*, or *Photo*
    using size and colour-distribution heuristics.
    """
    if config is None:
        config = ExtractionConfig()

    try:
        img = Image.open(io.BytesIO(image_bytes))
        width, height = img.size
        max_dim = max(width, height)
        aspect = width / height if height else 1

        if width > 600 or height > 400:
            return "Chart/Graph"
        if max_dim < 70 or (width < 80 and height < 70):
            return "Icon/Small Image"
        if width >= 150 or height >= 100:
            return "Chart/Graph"

        # Detailed pixel analysis for mid-size images (70-150 px)
        if width >= 100 or height >= 90:
            try:
                rgb = img.convert("RGB")
                pixels = list(rgb.getdata())
                sample_step = max(1, len(pixels) // 5000)
                sample = pixels[::sample_step][:5000]

                white = sum(
                    1 for p in sample if p[0] > 200 and p[1] > 200 and p[2] > 200
                )
                colored = sum(
                    1
                    for p in sample
                    if not (p[0] > 200 and p[1] > 200 and p[2] > 200)
                    and not (abs(p[0] - p[1]) < 20 and abs(p[1] - p[2]) < 20)
                )
                black = sum(
                    1 for p in sample if p[0] < 50 and p[1] < 50 and p[2] < 50
                )
                n = len(sample)
                wr = white / n
                cr = colored / n
                br = black / n

                is_chart_aspect = (1.2 <= aspect <= 4.0) or (0.5 <= aspect <= 0.85)
                is_circular = 0.8 <= aspect <= 1.25
                has_colors = cr > 0.08
                has_bg = wr > 0.15 or (br > 0.03 and wr > 0.10)
                has_grid = 0.02 < br < 0.15 and wr > 0.30

                indicators = [is_chart_aspect, has_colors, has_bg, has_grid]
                if is_circular:
                    indicators.append(True)

                score = sum(indicators)
                if score >= 2:
                    return "Chart/Graph"
                if score >= 1 and (width >= 100 or height >= 80):
                    return "Chart/Graph"
                if width >= 100 or height >= 80:
                    return "Diagram"
                return "Icon/Small Image"
            except Exception:
                return "Diagram" if (width >= 120 or height >= 90) else "Icon/Small Image"

        return "Icon/Small Image"
    except Exception:
        return "Image"


# ============================================================================
# ImageParser (main façade)
# ============================================================================

class ImageParser:
    """
    Extract embedded raster images from a PDF page, classify them, and
    optionally run OCR.

    Returns a list of image dicts per page.
    """

    def __init__(self, config: ExtractionConfig = None):
        self.config = config or ExtractionConfig()

    # ------------------------------------------------------------------
    def extract(self, fitz_page, doc):
        """
        Extract all embedded images from *fitz_page*.

        Returns::

            [
                {
                    "index": int,
                    "page_number": int,
                    "type": str,            # e.g. "Chart/Graph", "Icon/Small Image"
                    "bytes": bytes,
                    "ext": str,
                    "width": int,
                    "height": int,
                    "bbox": [x0,y0,x1,y1] | None,
                    "ocr_text": str | None,
                },
                ...
            ]
        """
        if not self.config.enable_image_extraction:
            return []

        page_num = fitz_page.number + 1
        images_out = []
        seen_xrefs = set()

        images_list = fitz_page.get_images(full=True)
        for img_idx, img_info in enumerate(images_list):
            xref = img_info[0]
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)

            try:
                base = doc.extract_image(xref)
                img_bytes = base["image"]
                img_ext = base["ext"]
                pil_img = Image.open(io.BytesIO(img_bytes))
                w, h = pil_img.size

                img_type = analyze_image_type(img_bytes, img_ext, self.config)

                # Bounding box on the page
                bbox = None
                try:
                    rects = fitz_page.get_image_rects(xref)
                    if rects:
                        r = rects[0]
                        bbox = [r.x0, r.y0, r.x1, r.y1]
                except Exception:
                    pass

                # Optional OCR
                ocr_text = None
                if self.config.apply_ocr and OCR_AVAILABLE:
                    is_chart = "Chart" in img_type or "Graph" in img_type
                    ocr_text = extract_text_from_image_ocr(
                        img_bytes, w, h, is_chart=is_chart, config=self.config
                    )

                images_out.append(
                    {
                        "index": img_idx,
                        "page_number": page_num,
                        "type": img_type,
                        "image_type": None,      # set below
                        "description": None,      # set below
                        "bytes": img_bytes,
                        "ext": img_ext,
                        "width": w,
                        "height": h,
                        "bbox": bbox,
                        "ocr_text": ocr_text,
                    }
                )
            except Exception as exc:
                logger.debug("Image %d on page %d failed: %s", img_idx, page_num, exc)

        if images_out:
            # --- Position-based image classification ---
            page_rect = fitz_page.rect
            pw, ph = page_rect.width, page_rect.height
            for img in images_out:
                img["image_type"], img["description"] = self._classify_image(
                    img, pw, ph
                )
            logger.debug("Page %d: extracted %d embedded image(s)", page_num, len(images_out))
        return images_out

    # ------------------------------------------------------------------
    # Position + size based image classification
    # ------------------------------------------------------------------
    @staticmethod
    def _classify_image(img_dict, page_width, page_height):
        """
        Classify an extracted image into a semantic type and generate a
        short description.

        Returns ``(image_type, description)``.

        Types: hero_banner, logo, header_banner, icon, decorative, photo, diagram
        """
        w = img_dict.get("width", 0)
        h = img_dict.get("height", 0)
        bbox = img_dict.get("bbox")
        base_type = img_dict.get("type", "")

        # Bounding-box relative metrics
        rel_w = (bbox[2] - bbox[0]) / page_width if bbox and page_width else 0
        rel_h = (bbox[3] - bbox[1]) / page_height if bbox and page_height else 0
        y_center = ((bbox[1] + bbox[3]) / 2) / page_height if bbox and page_height else 0.5

        # --- Classification rules ---
        if w < 80 and h < 80:
            return "icon", f"Small icon ({w}x{h}px)"

        if rel_w > 0.5 and rel_h > 0.25:
            return "hero_banner", f"Large banner image ({w}x{h}px)"

        if rel_w > 0.35 and rel_h < 0.12 and y_center < 0.15:
            return "header_banner", f"Header banner ({w}x{h}px)"

        if y_center < 0.1 and max(w, h) < 200:
            return "logo", f"Logo image ({w}x{h}px)"

        if base_type == "Diagram":
            return "diagram", f"Diagram ({w}x{h}px)"

        if rel_w < 0.15 and rel_h < 0.10:
            return "decorative", f"Decorative element ({w}x{h}px)"

        if w > 300 and h > 200:
            return "photo", f"Photograph / illustration ({w}x{h}px)"

        return "decorative", f"Image ({w}x{h}px)"
