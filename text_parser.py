"""
text_parser.py - Layout-aware text extraction module.

Responsibilities:
- Page structure analysis (layout type, column count, elements)
- Multi-column text extraction with proper reading order
- Single-column and fallback text extraction
- Font / heading detection
- Bounding-box preservation for every text block
"""

import re
import logging

import fitz  # PyMuPDF

from utils import ExtractionConfig, format_text_content

logger = logging.getLogger("pdf_parser.text")


# ============================================================================
# PageStructureAnalyzer
# ============================================================================
class PageStructureAnalyzer:
    """
    Analyse a single page to determine layout type, column boundaries,
    element locations, and reading order.
    """

    def __init__(self, config: ExtractionConfig = None):
        self.config = config or ExtractionConfig()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def analyze_page(self, fitz_page, plumber_page=None):
        """
        Return a dict describing the page structure:
        ``layout_type``, ``column_count``, ``column_configs``, ``elements``,
        ``table_regions``, ``has_table``, ``has_chart``, ``has_image``,
        ``text_density``, ``reading_order``, ``dimensions``.
        """
        page_rect = fitz_page.rect
        pw, ph = page_rect.width, page_rect.height

        analysis = {
            "page_num": fitz_page.number,
            "dimensions": {"width": pw, "height": ph},
            "layout_type": "unknown",
            "column_count": 1,
            "column_configs": [],
            "has_table": False,
            "has_chart": False,
            "has_image": False,
            "elements": [],
            "table_regions": [],
            "reading_order": [],
            "text_density": 0.0,
        }

        # Columns
        col_info = self._detect_columns(fitz_page)
        analysis["column_count"] = col_info["count"]
        analysis["column_configs"] = col_info["configs"]
        analysis["layout_type"] = (
            "multi_column" if col_info["count"] > 1 else "single_column"
        )

        # Elements
        elements, table_regions = self._detect_elements(fitz_page, plumber_page)
        analysis["elements"] = elements
        analysis["table_regions"] = table_regions
        analysis["has_table"] = any(e["type"] == "table" for e in elements)
        analysis["has_chart"] = any(e["type"] == "chart" for e in elements)
        analysis["has_image"] = any(e["type"] == "image" for e in elements)

        # Text density
        text_blocks = fitz_page.get_text("blocks")
        total_text_area = sum(
            (b[2] - b[0]) * (b[3] - b[1]) for b in text_blocks if b[6] == 0
        )
        page_area = pw * ph
        analysis["text_density"] = total_text_area / page_area if page_area else 0

        # Reading order
        analysis["reading_order"] = self._reading_order(elements, col_info)

        # Refine layout_type
        table_count = sum(1 for e in elements if e["type"] == "table")
        if analysis["has_table"] and analysis["has_chart"]:
            analysis["layout_type"] = "mixed"
        elif analysis["has_table"] and table_count > 2:
            analysis["layout_type"] = "table_heavy"
        elif analysis["has_chart"]:
            analysis["layout_type"] = "chart_heavy"

        return analysis

    # ------------------------------------------------------------------
    # Column detection
    # ------------------------------------------------------------------
    def _detect_columns(self, fitz_page):
        text_blocks = fitz_page.get_text("blocks")
        if not text_blocks:
            return {"count": 1, "configs": []}

        text_only = [b for b in text_blocks if b[6] == 0]
        if not text_only:
            return {"count": 1, "configs": []}

        pw = fitz_page.rect.width
        ph = fitz_page.rect.height

        header_thresh = ph * 0.10
        footer_thresh = ph * 0.95
        main = [b for b in text_only if header_thresh < b[1] < footer_thresh]
        if len(main) < 3:
            main = text_only

        centers = [((b[0] + b[2]) / 2, b[2] - b[0]) for b in main]
        centers.sort(key=lambda x: x[0])

        gaps = []
        for i in range(1, len(centers)):
            gap = centers[i][0] - centers[i - 1][0]
            if (
                gap > self.config.column_detection_threshold
                and centers[i - 1][1] > 20
                and centers[i][1] > 20
            ):
                gaps.append((centers[i][0] + centers[i - 1][0]) / 2)

        # Remove close duplicates
        if len(gaps) > 1:
            filtered = [gaps[0]]
            for g in gaps[1:]:
                if g - filtered[-1] > 50:
                    filtered.append(g)
            gaps = filtered

        if 0 < len(gaps) <= 3:
            columns = []
            # first column
            col_blocks = [b for b in main if (b[0] + b[2]) / 2 < gaps[0]]
            if col_blocks:
                columns.append(
                    {"x1": min(b[0] for b in col_blocks), "x2": max(b[2] for b in col_blocks)}
                )
            # middle columns
            for i in range(len(gaps) - 1):
                col_blocks = [
                    b
                    for b in main
                    if gaps[i] <= (b[0] + b[2]) / 2 < gaps[i + 1]
                ]
                if col_blocks:
                    columns.append(
                        {"x1": min(b[0] for b in col_blocks), "x2": max(b[2] for b in col_blocks)}
                    )
            # last column
            col_blocks = [b for b in main if (b[0] + b[2]) / 2 >= gaps[-1]]
            if col_blocks:
                columns.append(
                    {"x1": min(b[0] for b in col_blocks), "x2": max(b[2] for b in col_blocks)}
                )
        else:
            columns = [
                {"x1": min(b[0] for b in main), "x2": max(b[2] for b in main)}
            ]

        # Filter narrow columns
        columns = [c for c in columns if c["x2"] - c["x1"] >= self.config.min_column_width]

        # Remove overlapping
        if len(columns) > 1:
            kept = []
            for col in sorted(columns, key=lambda c: c["x2"] - c["x1"], reverse=True):
                overlap = False
                for k in kept:
                    ov_start = max(col["x1"], k["x1"])
                    ov_end = min(col["x2"], k["x2"])
                    ov_w = max(0, ov_end - ov_start)
                    if ov_w > 0.7 * (col["x2"] - col["x1"]):
                        overlap = True
                        break
                if not overlap:
                    kept.append(col)
            columns = kept

        columns.sort(key=lambda c: c["x1"])

        configs = [
            {"id": idx, "x1": c["x1"], "x2": c["x2"], "width": c["x2"] - c["x1"]}
            for idx, c in enumerate(columns)
        ]
        return {"count": len(columns), "configs": configs}

    # ------------------------------------------------------------------
    # Element detection
    # ------------------------------------------------------------------
    def _detect_elements(self, fitz_page, plumber_page):
        elements = []
        table_regions = []

        # Images
        for idx, img in enumerate(fitz_page.get_images(full=True)):
            try:
                img_rect = fitz_page.get_image_bbox(img[7]) if len(img) > 7 else None
                if img_rect:
                    elements.append(
                        {
                            "type": "image",
                            "bbox": [img_rect.x0, img_rect.y0, img_rect.x1, img_rect.y1],
                            "index": idx,
                        }
                    )
            except Exception:
                pass

        # Tables via pdfplumber
        if plumber_page and self.config.enable_table_extraction:
            try:
                tables = plumber_page.find_tables()
                for tidx, t in enumerate(tables):
                    elements.append(
                        {"type": "table", "bbox": list(t.bbox), "index": tidx}
                    )
                    table_regions.append(list(t.bbox))
            except Exception:
                pass

        # Classify large images as charts
        for elem in elements:
            if elem["type"] == "image":
                w = elem["bbox"][2] - elem["bbox"][0]
                h = elem["bbox"][3] - elem["bbox"][1]
                if w > 300 and h > 200:
                    elem["type"] = "chart"

        # Text blocks
        for bidx, blk in enumerate(fitz_page.get_text("blocks")):
            if blk[6] == 0:
                elements.append(
                    {
                        "type": "text",
                        "bbox": [blk[0], blk[1], blk[2], blk[3]],
                        "index": bidx,
                    }
                )

        return elements, table_regions

    # ------------------------------------------------------------------
    # Reading order
    # ------------------------------------------------------------------
    def _reading_order(self, elements, col_info):
        if col_info["count"] <= 1:
            return sorted(range(len(elements)), key=lambda i: elements[i]["bbox"][1])

        order = []
        for cfg in col_info["configs"]:
            col_elems = []
            for idx, e in enumerate(elements):
                cx = (e["bbox"][0] + e["bbox"][2]) / 2
                if cfg["x1"] <= cx <= cfg["x2"]:
                    col_elems.append((idx, e["bbox"][1]))
            col_elems.sort(key=lambda x: x[1])
            order.extend(idx for idx, _ in col_elems)
        return order


# ============================================================================
# MultiColumnExtractor
# ============================================================================
class MultiColumnExtractor:
    """
    Extract and merge text from multi-column layouts while filtering
    text that overlaps chart regions (spatial analysis, no hardcoded keywords).
    """

    def __init__(self, config: ExtractionConfig = None):
        self.config = config or ExtractionConfig()

    def extract_columns(self, fitz_page, column_configs, chart_regions=None):
        """
        Return ``{'merged_text': str, 'segments': list, 'column_count': int}``.
        """
        if not column_configs:
            return {
                "merged_text": fitz_page.get_text(),
                "segments": [],
                "column_count": 1,
            }

        pw = fitz_page.rect.width
        ph = fitz_page.rect.height
        page_area = pw * ph

        # Build chart rects for spatial filtering
        chart_rects = []
        total_chart_area = 0
        for region in chart_regions or []:
            if isinstance(region, fitz.Rect):
                r = region
            elif isinstance(region, (list, tuple)) and len(region) == 4:
                r = fitz.Rect(*region)
            else:
                continue
            chart_rects.append(r)
            total_chart_area += r.width * r.height

        enable_chart_filter = (total_chart_area / page_area < 0.80) if page_area else True

        text_blocks = fitz_page.get_text("dict")["blocks"]
        full_width_blocks = []
        column_texts = {c["id"]: [] for c in column_configs}

        all_col_x1 = min(c["x1"] for c in column_configs)
        all_col_x2 = max(c["x2"] for c in column_configs)
        total_col_width = all_col_x2 - all_col_x1

        for block in text_blocks:
            if block.get("type") != 0:
                continue

            bbox = block["bbox"]
            bw = bbox[2] - bbox[0]
            bcx = (bbox[0] + bbox[2]) / 2

            # Assemble text
            block_text = ""
            for line in block.get("lines", []):
                lt = ""
                for span in line.get("spans", []):
                    lt += span.get("text", "")
                if lt.strip():
                    block_text += lt + "\n"
            block_text = block_text.strip()
            if not block_text:
                continue

            # Spatial chart overlap filter
            if chart_rects and enable_chart_filter:
                block_rect = fitz.Rect(*bbox)
                skip = False
                for cr in chart_rects:
                    if block_rect.intersects(cr):
                        inter = block_rect & cr
                        if inter:
                            ba = block_rect.width * block_rect.height
                            if ba > 0 and (inter.width * inter.height) / ba > 0.30:
                                skip = True
                                break
                if skip:
                    continue

            # Full-width block?
            if bw > total_col_width * 0.7:
                full_width_blocks.append({"text": block_text, "y": bbox[1], "y_end": bbox[3]})
                continue

            # Assign to column
            assigned = False
            for col in column_configs:
                margin = (col["x2"] - col["x1"]) * 0.15
                if (col["x1"] - margin) <= bcx <= (col["x2"] + margin):
                    column_texts[col["id"]].append(
                        {"text": block_text, "y": bbox[1], "y_end": bbox[3]}
                    )
                    assigned = True
                    break
            if not assigned:
                nearest = min(
                    column_configs, key=lambda c: abs(bcx - (c["x1"] + c["x2"]) / 2)
                )
                column_texts[nearest["id"]].append(
                    {"text": block_text, "y": bbox[1], "y_end": bbox[3]}
                )

        # Sort by y
        full_width_blocks.sort(key=lambda x: x["y"])
        for cid in column_texts:
            column_texts[cid].sort(key=lambda x: x["y"])

        # Build merged output
        merged = ""
        segments = []

        # Top full-width
        first_col_y = float("inf")
        for cid in column_texts:
            if column_texts[cid]:
                first_col_y = min(first_col_y, column_texts[cid][0]["y"])
        top = [fb["text"] for fb in full_width_blocks if fb["y"] < first_col_y + 10]
        if top:
            merged += "\n".join(top) + "\n\n"

        # Columns
        for idx, col in enumerate(column_configs):
            items = column_texts[col["id"]]
            if not items:
                continue
            col_text = "\n\n".join(it["text"] for it in items)
            if col_text.strip():
                segments.append({"column": col["id"], "text": col_text, "order": idx})
                merged += f"\n{'=' * 70}\n[COLUMN {idx + 1}]\n{'=' * 70}\n\n{col_text}\n"

        # Bottom full-width
        last_col_y = 0
        for cid in column_texts:
            if column_texts[cid]:
                last_col_y = max(last_col_y, column_texts[cid][-1]["y_end"])
        bot = [
            fb["text"]
            for fb in full_width_blocks
            if fb["y"] > last_col_y - 10 and fb["text"] not in top
        ]
        if bot:
            merged += f"\n{'=' * 70}\n[FOOTER]\n{'=' * 70}\n\n" + "\n".join(bot) + "\n"

        return {
            "merged_text": merged.strip(),
            "segments": segments,
            "column_count": len(column_configs),
        }


# ============================================================================
# TextParser  (main façade)
# ============================================================================
class TextParser:
    """
    High-level text extraction that auto-selects the best strategy
    (multi-column, pdfplumber layout, PyMuPDF blocks, OCR fallback).

    Returns a list of structured text blocks with page number, bounding boxes,
    font info where available, and the final formatted string.
    """

    def __init__(self, config: ExtractionConfig = None):
        self.config = config or ExtractionConfig()
        self.analyzer = PageStructureAnalyzer(self.config)
        self.multi_col_extractor = MultiColumnExtractor(self.config)

    # ------------------------------------------------------------------
    def extract(self, fitz_page, plumber_page=None, doc=None, chart_regions=None):
        """
        Extract text from a single page.

        Returns::

            {
                "page_number": int,
                "raw_text": str,
                "formatted_text": str,
                "extraction_strategy": str,
                "layout_analysis": dict,
                "text_blocks": [
                    {
                        "text": str,
                        "bbox": [x0, y0, x1, y1],
                        "font": str | None,
                        "size": float | None,
                        "flags": int | None,      # bold/italic etc
                    }, ...
                ]
            }
        """
        page_num = fitz_page.number + 1
        result = {
            "page_number": page_num,
            "raw_text": "",
            "formatted_text": "",
            "extraction_strategy": "unknown",
            "layout_analysis": {},
            "text_blocks": [],
        }

        # --- Phase 1: layout analysis ---
        layout = {"layout_type": "single_column", "column_count": 1, "column_configs": []}
        if self.config.enable_layout_detection:
            try:
                layout = self.analyzer.analyze_page(fitz_page, plumber_page)
                result["layout_analysis"] = layout
                logger.debug(
                    "Page %d layout: %s, columns: %d",
                    page_num,
                    layout["layout_type"],
                    layout["column_count"],
                )
            except Exception as exc:
                logger.warning("Layout analysis failed on page %d: %s", page_num, exc)
        result["layout_analysis"] = layout

        detected_cols = layout.get("column_count", 1)
        col_configs = layout.get("column_configs", [])

        # --- Phase 1b: refined column auto-detection ---
        if detected_cols <= 1 and self.config.handle_multicolumn:
            refined = self._refine_columns(fitz_page)
            if refined:
                detected_cols, col_configs = refined

        raw_text = ""
        strategy = "unknown"

        # --- Phase 2a: multi-column ---
        if self.config.handle_multicolumn and detected_cols > 1:
            try:
                cr = chart_regions or []
                col_result = self.multi_col_extractor.extract_columns(
                    fitz_page, col_configs, chart_regions=cr
                )
                raw_text = col_result["merged_text"]
                strategy = "multi_column"
                logger.debug("Page %d: multi-column extraction OK", page_num)
            except Exception as exc:
                logger.warning("Multi-column failed on page %d: %s", page_num, exc)
                raw_text = ""

        # --- Phase 2b: pdfplumber ---
        if not raw_text and plumber_page:
            try:
                layout_params = {
                    "layout": True,
                    "x_tolerance": 3,
                    "y_tolerance": 3,
                    "x_density": 7.25,
                    "y_density": 13,
                }
                try:
                    raw_text = plumber_page.extract_text(**layout_params)
                except Exception:
                    raw_text = plumber_page.extract_text()
                if raw_text:
                    raw_text = raw_text.strip()
                    if self._is_garbled(raw_text):
                        logger.debug("Garbled pdfplumber text on page %d – falling back", page_num)
                        raw_text = ""
                    else:
                        strategy = "pdfplumber_layout"
            except Exception:
                raw_text = ""

        # --- Phase 2c: PyMuPDF blocks ---
        if not raw_text or len(raw_text) < 10:
            try:
                blocks = fitz_page.get_text("blocks")
                blocks.sort(key=lambda b: (int(b[1] / 20), b[0]))
                parts = []
                prev_y = -1
                for blk in blocks:
                    if len(blk) < 7 or blk[5] != 0:
                        continue
                    txt = blk[4].strip()
                    if not txt:
                        continue
                    if prev_y > 0 and blk[1] - prev_y > 15:
                        parts.append("\n")
                    parts.append(txt)
                    prev_y = blk[3]
                raw_text = "\n".join(parts).strip()
                if raw_text:
                    strategy = "pymupdf_blocks"
            except Exception:
                try:
                    raw_text = fitz_page.get_text("text")
                    strategy = "pymupdf_text"
                except Exception:
                    raw_text = ""
                    strategy = "failed"

        # --- Phase 2d: OCR fallback ---
        if (not raw_text or len(raw_text) < 50) and not self.config.skip_text_ocr_fallback:
            ocr_text = self._ocr_fallback(fitz_page)
            if ocr_text:
                raw_text = f"[OCR Extracted Text]\n{ocr_text}"
                strategy = "ocr"

        result["raw_text"] = raw_text
        result["extraction_strategy"] = strategy
        result["formatted_text"] = (
            format_text_content(raw_text, self.config.fast_mode)
            if raw_text and len(raw_text) > 10
            else f"[Page {page_num}: No text content found]"
        )

        # --- Phase 3: detailed text blocks with font info ---
        result["text_blocks"] = self._extract_detailed_blocks(fitz_page)

        # --- Phase 4: classified text blocks (heading / subheading / …) ---
        result["classified_blocks"] = self._classify_text_blocks(
            fitz_page, result["text_blocks"]
        )

        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    def _refine_columns(self, fitz_page):
        """
        Secondary column detection using left-edge clustering when the primary
        detector returns a single column.
        """
        try:
            text_blocks = fitz_page.get_text("blocks")
            text_only = [b for b in text_blocks if len(b) >= 7 and b[6] == 0]
            if len(text_only) <= 8:
                return None

            pw = fitz_page.rect.width
            ph = fitz_page.rect.height

            mid = [
                b
                for b in text_only
                if ph * 0.08 < b[1] < ph * 0.88
                and (b[2] - b[0]) > 25
                and (b[2] - b[0]) < pw * 0.55
            ]
            if len(mid) <= 6:
                return None

            # Group by consistent left-edge x0
            groups = []
            for b in mid:
                placed = False
                for g in groups:
                    if abs(b[0] - g["x0_avg"]) < 12:
                        g["blocks"].append(b)
                        g["count"] += 1
                        g["x0_avg"] = sum(bb[0] for bb in g["blocks"]) / g["count"]
                        placed = True
                        break
                if not placed:
                    groups.append({"x0_avg": b[0], "blocks": [b], "count": 1})

            groups.sort(key=lambda g: -g["count"])

            for i in range(len(groups)):
                if groups[i]["count"] < 3:
                    break
                for j in range(i + 1, len(groups)):
                    if groups[j]["count"] < 3:
                        break
                    gap = abs(groups[j]["x0_avg"] - groups[i]["x0_avg"])
                    if gap > pw * 0.3:
                        left_g = (
                            groups[i]
                            if groups[i]["x0_avg"] < groups[j]["x0_avg"]
                            else groups[j]
                        )
                        right_g = (
                            groups[j]
                            if groups[i]["x0_avg"] < groups[j]["x0_avg"]
                            else groups[i]
                        )
                        right_min = min(b[0] for b in right_g["blocks"])
                        divider = right_min - 8
                        left_x1 = min(b[0] for b in left_g["blocks"])
                        right_x2 = max(b[2] for b in right_g["blocks"])
                        configs = [
                            {"id": 0, "x1": left_x1, "x2": divider, "width": divider - left_x1},
                            {"id": 1, "x1": divider, "x2": right_x2, "width": right_x2 - divider},
                        ]
                        logger.debug(
                            "Refined 2-column detection: left@%.0f, right@%.0f",
                            left_g["x0_avg"],
                            right_g["x0_avg"],
                        )
                        return 2, configs
        except Exception:
            pass
        return None

    @staticmethod
    def _is_garbled(text):
        if not text or len(text) < 100:
            return False
        common_short = {
            "a", "i", "in", "is", "it", "of", "on", "or", "to", "an",
            "at", "be", "by", "do", "go", "he", "if", "me", "my", "no",
            "so", "up", "us", "we", "&", "-", "%", "₹",
        }
        lines = text.split("\n")
        garbled = checked = 0
        for line in lines:
            line = line.strip()
            if len(line) < 30:
                continue
            checked += 1
            words = line.split()
            if len(words) < 8:
                continue
            short = sum(1 for w in words if len(w) <= 2 and w.lower() not in common_short)
            if short / len(words) > 0.4:
                garbled += 1
        return checked > 0 and garbled / checked > 0.1

    def _ocr_fallback(self, fitz_page):
        """Render page and run OCR as a last resort."""
        try:
            from utils import OCR_AVAILABLE as _ocr
            if not _ocr:
                return None
            import pytesseract as _pyt
            from PIL import Image as _Img
            import io as _io

            pix = fitz_page.get_pixmap(matrix=fitz.Matrix(2, 2))
            img = _Img.open(_io.BytesIO(pix.tobytes("png")))
            text = _pyt.image_to_string(img)
            return text.strip() if text and text.strip() else None
        except Exception as exc:
            logger.debug("OCR fallback failed: %s", exc)
            return None

    @staticmethod
    def _extract_detailed_blocks(fitz_page):
        """
        Return a list of dicts – one per text span – with bbox, font, size.
        """
        blocks = []
        try:
            page_dict = fitz_page.get_text("dict")
            for blk in page_dict.get("blocks", []):
                if blk.get("type") != 0:
                    continue
                for line in blk.get("lines", []):
                    for span in line.get("spans", []):
                        text = span.get("text", "").strip()
                        if not text:
                            continue
                        blocks.append(
                            {
                                "text": text,
                                "bbox": list(span.get("bbox", blk.get("bbox", []))),
                                "font": span.get("font"),
                                "size": span.get("size"),
                                "flags": span.get("flags"),
                            }
                        )
        except Exception:
            pass
        return blocks

    # ------------------------------------------------------------------
    # Semantic text-block classification
    # ------------------------------------------------------------------
    def _classify_text_blocks(self, fitz_page, detailed_blocks):
        """
        Group raw text spans into semantic blocks and classify each one.

        Types produced:
            heading, subheading, section_title, normal_text,
            highlight_box, bullet_point, footer

        Returns::

            [
                {
                    "type": str,
                    "content": str,
                    "font_size": float,
                    "bbox": [x0, y0, x1, y1],
                },
                …
            ]
        """
        if not detailed_blocks:
            return []

        page_rect = fitz_page.rect
        page_height = page_rect.height
        page_width = page_rect.width

        # --- font-size statistics across the page ---
        sizes = [b["size"] for b in detailed_blocks if b.get("size")]
        if not sizes:
            return []
        sorted_sizes = sorted(sizes)
        median_size = sorted_sizes[len(sorted_sizes) // 2]
        max_size = max(sizes)

        # --- Step 1: group spans into lines (same y-position) ---
        lines = []
        for span in detailed_blocks:
            bbox = span.get("bbox", [0, 0, 0, 0])
            y_mid = (bbox[1] + bbox[3]) / 2
            placed = False
            for line in lines:
                if abs(y_mid - line["y_mid"]) < 4:
                    line["spans"].append(span)
                    line["x0"] = min(line["x0"], bbox[0])
                    line["x1"] = max(line["x1"], bbox[2])
                    line["y0"] = min(line["y0"], bbox[1])
                    line["y1"] = max(line["y1"], bbox[3])
                    line["y_mid"] = (line["y0"] + line["y1"]) / 2
                    placed = True
                    break
            if not placed:
                lines.append({
                    "spans": [span],
                    "x0": bbox[0], "y0": bbox[1],
                    "x1": bbox[2], "y1": bbox[3],
                    "y_mid": y_mid,
                })

        lines.sort(key=lambda l: l["y0"])

        # --- Step 2: group lines into paragraphs (small vertical gap) ---
        paragraphs = []
        cur = None
        for line in lines:
            line_max_size = max(
                (s.get("size", median_size) for s in line["spans"]), default=median_size
            )
            if cur is None:
                cur = {
                    "lines": [line],
                    "x0": line["x0"], "y0": line["y0"],
                    "x1": line["x1"], "y1": line["y1"],
                    "max_size": line_max_size,
                }
            else:
                gap = line["y0"] - cur["y1"]
                size_similar = abs(line_max_size - cur["max_size"]) < 2
                if gap < 8 and size_similar:
                    cur["lines"].append(line)
                    cur["x0"] = min(cur["x0"], line["x0"])
                    cur["x1"] = max(cur["x1"], line["x1"])
                    cur["y1"] = line["y1"]
                    cur["max_size"] = max(cur["max_size"], line_max_size)
                else:
                    paragraphs.append(cur)
                    cur = {
                        "lines": [line],
                        "x0": line["x0"], "y0": line["y0"],
                        "x1": line["x1"], "y1": line["y1"],
                        "max_size": line_max_size,
                    }
        if cur:
            paragraphs.append(cur)

        # --- Step 3: classify each paragraph ---
        classified = []
        for para in paragraphs:
            content_parts = []
            for line in para["lines"]:
                line_text = " ".join(s["text"] for s in line["spans"])
                content_parts.append(line_text)
            content = " ".join(content_parts).strip()
            if not content:
                continue
            # Remove excessive internal whitespace
            content = re.sub(r"[ \t]{2,}", " ", content)

            all_sizes = [
                s["size"]
                for ln in para["lines"]
                for s in ln["spans"]
                if s.get("size")
            ]
            all_flags = [
                s.get("flags", 0)
                for ln in para["lines"]
                for s in ln["spans"]
            ]
            max_font = max(all_sizes) if all_sizes else median_size
            is_bold = any(f & 16 for f in all_flags)  # bit-4 = bold

            bbox = [para["x0"], para["y0"], para["x1"], para["y1"]]

            # ---- Classification rules (most specific → least specific) ----
            block_type = "normal_text"

            # Highlight-box patterns (NFO dates, offer periods, etc.)
            _highlight_pats = [
                r"NFO\s+Open",
                r"NFO\s+Close",
                r"Offer\s+(?:Open|Close|Period)",
                r"Launch\s+Date",
                r"Allotment\s+Date",
            ]
            is_highlight = (
                len(content) < 80
                and any(
                    re.search(p, content, re.IGNORECASE) for p in _highlight_pats
                )
            )

            if is_highlight:
                block_type = "highlight_box"
            elif (
                max_font >= max_size * 0.85
                and max_font > median_size * 1.6
                and len(content) < 120
            ):
                block_type = "heading"
            elif max_font > median_size * 1.3 and len(content) < 150:
                block_type = "subheading" if not is_bold else "section_title"
            elif is_bold and len(content) < 100 and max_font >= median_size:
                block_type = "section_title"
            elif content.lstrip().startswith(("•", "●", "‣", "➤", "- ")):
                block_type = "bullet_point"
            elif bbox[1] > page_height * 0.92:
                block_type = "footer"
            elif content.isupper() and len(content) < 80:
                block_type = "section_title"

            classified.append({
                "type": block_type,
                "content": content,
                "font_size": round(max_font, 1),
                "bbox": [round(v, 1) for v in bbox],
            })

        return classified
