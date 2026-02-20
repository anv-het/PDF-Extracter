"""
graph_parser.py - Chart / graph detection and extraction module.

Responsibilities:
- Detect chart regions from embedded images (large raster images)
- Detect chart regions from vector drawing commands (PDF path operators)
- Density-based clustering of drawing primitives to locate chart boundaries
- Region splitting, deduplication, and table-region filtering
- High-resolution rendering of detected chart regions
- OCR on rendered chart images for data extraction
- Text-pattern analysis (%, axis labels, legends) as supporting signal
- Preserve bounding boxes and page numbers
"""

import io
import re
import logging
from collections import defaultdict

import fitz  # PyMuPDF
from PIL import Image

from utils import (
    ExtractionConfig,
    OCR_AVAILABLE,
    extract_text_from_image_ocr,
    merge_rectangles,
    filter_table_regions,
    get_cell_bbox,
    regions_should_merge,
    split_overlapping_chart_regions,
    timeout_page_render,
)
from image_parser import analyze_image_type

logger = logging.getLogger("pdf_parser.graph")


# ============================================================================
# Low-level chart region detection
# ============================================================================

def detect_chart_regions_simple(fitz_page, config):
    """
    Quick chart detection via embedded-image sizes and filled vector drawing
    clusters. Returns a list of ``fitz.Rect``.
    """
    regions = []
    page_rect = fitz_page.rect
    page_area = page_rect.width * page_rect.height

    # 1. Embedded images whose area exceeds the threshold
    for img in fitz_page.get_images(full=True):
        xref = img[0]
        for rect in fitz_page.get_image_rects(xref):
            if (rect.width * rect.height) / page_area > config.min_chart_area_ratio:
                regions.append(rect)

    # 2. Vector drawings – density-based clustering
    drawings = fitz_page.get_drawings()
    pw, ph = page_rect.width, page_rect.height
    candidates = []

    for d in drawings:
        r = d["rect"]
        w, h = r.width, r.height
        if w > pw * 0.9 and h > ph * 0.9:
            continue
        if w < 3 or h < 3:
            continue
        if w > pw * 0.85 and h < 20:
            continue
        if h > ph * 0.85 and w < 20:
            continue
        area_ratio = (w * h) / page_area
        if area_ratio > 0.001 and w > 10 and h > 10:
            if d.get("fill") is not None or d.get("color") is not None:
                candidates.append(r)

    if candidates:
        cell_size = 30
        density_map = defaultdict(int)
        rect_cells = {}

        for rect in candidates:
            cells = []
            for cx in range(int(rect.x0 / cell_size), int(rect.x1 / cell_size) + 1):
                for cy in range(int(rect.y0 / cell_size), int(rect.y1 / cell_size) + 1):
                    density_map[(cx, cy)] += 1
                    cells.append((cx, cy))
            rect_cells[id(rect)] = cells

        high_density = {c for c, cnt in density_map.items() if cnt >= 2}

        processed = set()
        clustered = []
        for rect in candidates:
            if id(rect) in processed:
                continue
            cluster = rect
            cluster_cells = set(rect_cells[id(rect)]) & high_density
            processed.add(id(rect))

            changed = True
            while changed:
                changed = False
                for other in candidates:
                    if id(other) in processed:
                        continue
                    ocells = set(rect_cells[id(other)]) & high_density
                    if cluster_cells & ocells:
                        vgap = (
                            abs(other.y0 - cluster.y1)
                            if other.y0 > cluster.y1
                            else abs(cluster.y0 - other.y1)
                        )
                        if vgap < 100:
                            cluster = fitz.Rect(
                                min(cluster.x0, other.x0),
                                min(cluster.y0, other.y0),
                                max(cluster.x1, other.x1),
                                max(cluster.y1, other.y1),
                            )
                            cluster_cells |= ocells
                            processed.add(id(other))
                            changed = True
            clustered.append(cluster)

        for c in clustered:
            ar = (c.width * c.height) / page_area
            if (
                0.01 < ar < 0.4
                and config.chart_min_width < c.width < config.chart_max_width
                and config.chart_min_height < c.height < config.chart_max_height
            ):
                regions.append(c)

    return merge_rectangles(regions)


def detect_chart_regions(fitz_page, config, table_regions=None):
    """
    Full chart-region detection combining simple + complex (grid-density) methods.

    Returns a list of ``(x0, y0, x1, y1)`` tuples.
    """
    if table_regions is None:
        table_regions = []

    simple = detect_chart_regions_simple(fitz_page, config)
    chart_regions = [(r.x0, r.y0, r.x1, r.y1) for r in simple]

    if config.skip_complex_chart_detection or len(chart_regions) >= 3:
        return filter_table_regions(chart_regions, table_regions)

    # Complex grid-density supplementary detection
    try:
        drawings = fitz_page.get_drawings()
        if drawings and len(drawings) >= 5:
            page_rect = fitz_page.rect
            grid_size = config.chart_grid_size
            grid = defaultdict(list)
            dtypes = defaultdict(lambda: {"lines": 0, "curves": 0, "rects": 0, "fills": 0})

            for d in drawings:
                r = d.get("rect")
                if not r:
                    continue
                gx = int(r.x0 // grid_size)
                gy = int(r.y0 // grid_size)
                grid[(gx, gy)].append(r)
                key = (gx, gy)
                if d.get("type") == "l":
                    dtypes[key]["lines"] += 1
                elif d.get("type") in ("c", "qu"):
                    dtypes[key]["curves"] += 1
                elif d.get("type") == "re":
                    dtypes[key]["rects"] += 1
                if d.get("fill"):
                    dtypes[key]["fills"] += 1

            dense = [(c, rs) for c, rs in grid.items() if len(rs) >= config.chart_min_drawings_per_cell]
            if dense:
                processed = set()
                for cell, rects in dense:
                    if cell in processed:
                        continue
                    region_cells = [cell]
                    region_rects = list(rects)
                    queue = [cell]
                    processed.add(cell)

                    while queue:
                        cur = queue.pop(0)
                        for nb in [
                            (cur[0] + 1, cur[1]),
                            (cur[0] - 1, cur[1]),
                            (cur[0], cur[1] + 1),
                            (cur[0], cur[1] - 1),
                        ]:
                            if nb in dict(dense) and nb not in processed:
                                cb = get_cell_bbox(grid[cur])
                                nb_b = get_cell_bbox(grid[nb])
                                if regions_should_merge(cb, nb_b, grid_size):
                                    region_cells.append(nb)
                                    region_rects.extend(grid[nb])
                                    queue.append(nb)
                                    processed.add(nb)

                    if region_rects:
                        min_x = min(r.x0 for r in region_rects)
                        min_y = min(r.y0 for r in region_rects)
                        max_x = max(r.x1 for r in region_rects)
                        max_y = max(r.y1 for r in region_rects)
                        w = max_x - min_x
                        h = max_y - min_y

                        if (
                            config.chart_min_width <= w <= config.chart_max_width
                            and config.chart_min_height <= h <= config.chart_max_height
                        ):
                            tl = sum(dtypes[c]["lines"] for c in region_cells)
                            tc = sum(dtypes[c]["curves"] for c in region_cells)
                            tr = sum(dtypes[c]["rects"] for c in region_cells)
                            tf = sum(dtypes[c]["fills"] for c in region_cells)

                            is_table = (
                                tl > tc * 5
                                and tr > 8
                                and tf < tr * 0.25
                                and tc < 3
                                and w > h * 1.2
                            )
                            if not is_table:
                                pad = 5
                                chart_regions.append((
                                    max(0, min_x - pad),
                                    max(0, min_y - pad),
                                    min(page_rect.width, max_x + pad),
                                    min(page_rect.height, max_y + pad),
                                ))

        if chart_regions:
            chart_regions = split_overlapping_chart_regions(chart_regions, config, fitz_page)
            chart_regions = filter_table_regions(chart_regions, table_regions)

        return chart_regions
    except Exception:
        return chart_regions


# ============================================================================
# Chart-region image extraction
# ============================================================================

def extract_chart_region_images(fitz_page, chart_regions, config):
    """
    Render each chart region at high resolution and return image dicts.
    """
    zoom = config.chart_extraction_zoom
    out = []
    for idx, region in enumerate(chart_regions):
        try:
            clip = fitz.Rect(*region)
            pix = fitz_page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip)
            out.append({
                "index": idx,
                "type": "Chart/Graph (Vector)",
                "bytes": pix.tobytes("png"),
                "ext": "png",
                "width": pix.width,
                "height": pix.height,
                "bbox": list(region),
                "is_vector_chart": True,
            })
        except Exception:
            continue
    return out


# ============================================================================
# GraphParser (main façade)
# ============================================================================

class GraphParser:
    """
    Detect, extract, and describe charts / graphs embedded in each page.

    Detection signals:
    - Large raster images (size heuristic)
    - Clustered filled vector drawing primitives
    - Text patterns: ``%``, axis-label patterns, legend keywords

    Returns a list of graph dicts per page.
    """

    def __init__(self, config: ExtractionConfig = None):
        self.config = config or ExtractionConfig()

    # ------------------------------------------------------------------
    def extract(self, fitz_page, doc, plumber_page=None, table_regions=None):
        """
        Detect and extract all charts/graphs from a single page.

        Returns::

            [
                {
                    "index": int,
                    "page_number": int,
                    "type": str,
                    "bytes": bytes,
                    "ext": str,
                    "width": int,
                    "height": int,
                    "bbox": [x0,y0,x1,y1],
                    "ocr_text": str | None,
                    "is_vector_chart": bool,
                    "text_signals": list[str],
                },
                ...
            ]
        """
        if not self.config.enable_chart_extraction:
            return []

        page_num = fitz_page.number + 1
        graphs_out = []

        # --- 1. Classify already-embedded raster images as charts ---
        for img_info in fitz_page.get_images(full=True):
            xref = img_info[0]
            try:
                base = doc.extract_image(xref)
                img_bytes = base["image"]
                img_type = analyze_image_type(img_bytes, base["ext"], self.config)
                if "Chart" not in img_type and "Graph" not in img_type:
                    continue

                pil = Image.open(io.BytesIO(img_bytes))
                w, h = pil.size

                bbox = None
                try:
                    rects = fitz_page.get_image_rects(xref)
                    if rects:
                        r = rects[0]
                        bbox = [r.x0, r.y0, r.x1, r.y1]
                except Exception:
                    pass

                ocr_text = None
                if self.config.apply_ocr and OCR_AVAILABLE:
                    ocr_text = extract_text_from_image_ocr(
                        img_bytes, w, h, is_chart=True, config=self.config
                    )

                graphs_out.append({
                    "index": len(graphs_out),
                    "page_number": page_num,
                    "type": img_type,
                    "bytes": img_bytes,
                    "ext": base["ext"],
                    "width": w,
                    "height": h,
                    "bbox": bbox,
                    "ocr_text": ocr_text,
                    "is_vector_chart": False,
                    "text_signals": [],
                })
            except Exception as exc:
                logger.debug("Raster-chart extraction failed (xref %d): %s", xref, exc)

        # --- 2. Detect and render vector chart regions ---
        tr = table_regions or []
        if plumber_page and self.config.enable_table_extraction:
            try:
                for t in plumber_page.find_tables():
                    tr.append(list(t.bbox))
            except Exception:
                pass

        chart_regions = detect_chart_regions(fitz_page, self.config, table_regions=tr)
        if chart_regions:
            vector_charts = extract_chart_region_images(fitz_page, chart_regions, self.config)
            for vc in vector_charts:
                ocr_text = None
                if self.config.apply_ocr and OCR_AVAILABLE:
                    ocr_text = extract_text_from_image_ocr(
                        vc["bytes"], vc["width"], vc["height"],
                        is_chart=True, config=self.config,
                    )
                vc["page_number"] = page_num
                vc["index"] = len(graphs_out)
                vc["ocr_text"] = ocr_text
                vc["text_signals"] = self._detect_text_signals(fitz_page, vc["bbox"])
                graphs_out.append(vc)

        # --- 3. Full-page render fallback for pages with no other visuals ---
        if (
            self.config.enable_page_render
            and not graphs_out
            and not fitz_page.get_images(full=True)
        ):
            rendered = self._page_render_fallback(fitz_page)
            if rendered:
                rendered["page_number"] = page_num
                rendered["index"] = len(graphs_out)
                rendered["text_signals"] = []
                graphs_out.append(rendered)

        if graphs_out:
            # --- Classify each graph ---
            for g in graphs_out:
                g["graph_type"], g["description"] = self._classify_graph(
                    fitz_page, g
                )
            logger.debug(
                "Page %d: detected %d chart(s)/graph(s) [vector: %d]",
                page_num,
                len(graphs_out),
                sum(1 for g in graphs_out if g.get("is_vector_chart")),
            )
        return graphs_out

    # ------------------------------------------------------------------
    # Graph type + description classification
    # ------------------------------------------------------------------
    @staticmethod
    def _classify_graph(fitz_page, graph_dict):
        """
        Determine the semantic type of a detected chart/graph.

        Returns ``(graph_type, description)``.

        Types: riskometer, bar_chart, line_chart, pie_chart, gauge,
               area_chart, mixed_chart, page_render, general_chart
        """
        signals = graph_dict.get("text_signals", [])
        bbox = graph_dict.get("bbox")
        is_vector = graph_dict.get("is_vector_chart", False)
        is_render = graph_dict.get("is_page_render", False)
        w = graph_dict.get("width", 0)
        h = graph_dict.get("height", 0)

        # Grab text near the graph for keyword analysis
        nearby_text = ""
        if bbox and fitz_page:
            try:
                clip = fitz.Rect(*bbox)
                clip.x0 = max(0, clip.x0 - 30)
                clip.y0 = max(0, clip.y0 - 30)
                clip.x1 += 30
                clip.y1 += 30
                nearby_text = fitz_page.get_text("text", clip=clip) or ""
            except Exception:
                pass
        ocr_text = graph_dict.get("ocr_text") or ""
        all_text = (nearby_text + " " + ocr_text).lower()

        if is_render:
            return "page_render", "Full page render (contains all visual elements)"

        # --- Riskometer detection ---
        if re.search(r"risk[\s_-]?o[\s_-]?meter", all_text):
            risk_cat = "Unknown"
            for cat in ["very high", "high", "moderately high", "moderate", "moderately low", "low"]:
                if cat in all_text:
                    risk_cat = cat.title()
                    break
            label = "Scheme" if "scheme" in all_text else (
                "Benchmark" if "benchmark" in all_text else ""
            )
            desc = f"{label} Risk-o-meter".strip() if label else "Risk-o-meter"
            graph_dict["risk_category"] = risk_cat
            return "riskometer", desc

        # --- Drawing-based heuristics (vector charts) ---
        if is_vector and bbox:
            try:
                drawings = fitz_page.get_drawings()
                clip_rect = fitz.Rect(*bbox)
                curves = lines = rects_count = fills = 0
                for d in drawings:
                    dr = d.get("rect")
                    if dr and clip_rect.intersects(dr):
                        for item in d.get("items", []):
                            if item[0] == "c":
                                curves += 1
                            elif item[0] == "l":
                                lines += 1
                            elif item[0] == "re":
                                rects_count += 1
                        if d.get("fill"):
                            fills += 1
                if curves > lines * 2 and curves > 5:
                    if abs(w - h) < max(w, h) * 0.25:
                        return "pie_chart", f"Pie / donut chart ({w}x{h}px)"
                    return "line_chart", f"Line chart ({w}x{h}px)"
                if rects_count > 5 and fills > 3:
                    return "bar_chart", f"Bar chart ({w}x{h}px)"
            except Exception:
                pass

        # --- Keyword-based fallbacks ---
        if "bar" in all_text or "histogram" in all_text:
            return "bar_chart", f"Bar chart ({w}x{h}px)"
        if re.search(r"line|trend|growth.*chart", all_text):
            return "line_chart", f"Line chart ({w}x{h}px)"
        if "pie" in all_text or "donut" in all_text:
            return "pie_chart", f"Pie chart ({w}x{h}px)"
        if "gauge" in all_text or "meter" in all_text:
            return "gauge", f"Gauge chart ({w}x{h}px)"

        # Aspect-ratio heuristic
        if w and h:
            aspect = w / h if h else 1
            if 0.85 <= aspect <= 1.18:
                return "pie_chart", f"Circular chart ({w}x{h}px)"

        return "general_chart", f"Chart / graph ({w}x{h}px)"

    # ------------------------------------------------------------------
    # Text-signal detection
    # ------------------------------------------------------------------
    @staticmethod
    def _detect_text_signals(fitz_page, bbox):
        """
        Look for text patterns near *bbox* that reinforce chart classification:
        ``%``, axis-like labels (numbers along edges), legend keywords.
        """
        signals = []
        if not bbox:
            return signals
        try:
            clip = fitz.Rect(*bbox)
            # Expand clip slightly to catch nearby labels
            clip.x0 -= 20
            clip.y0 -= 20
            clip.x1 += 20
            clip.y1 += 20
            text = fitz_page.get_text("text", clip=clip)
            if not text:
                return signals
            if "%" in text:
                signals.append("percentage_symbol")
            if re.search(r"\b\d{4}\b", text):
                signals.append("year_label")
            if re.search(r"(?i)(legend|axis|series|growth|return|nav)", text):
                signals.append("chart_keyword")
            # Numeric sequences (axis ticks)
            nums = re.findall(r"\b\d+\.?\d*\b", text)
            if len(nums) >= 4:
                signals.append("numeric_axis")
        except Exception:
            pass
        return signals

    # ------------------------------------------------------------------
    # Full-page render fallback
    # ------------------------------------------------------------------
    def _page_render_fallback(self, fitz_page):
        """Render the entire page as an image when no other graphics found."""
        try:
            page_rect = fitz_page.rect
            page_area = page_rect.width * page_rect.height
            text_blocks = fitz_page.get_text("blocks")
            text_area = sum(
                (b[2] - b[0]) * (b[3] - b[1]) for b in text_blocks if b[6] == 0
            )
            if page_area and text_area / page_area > 0.3:
                return None  # mostly text – skip

            img_bytes = timeout_page_render(
                fitz_page, zoom=self.config.page_render_zoom, config=self.config
            )
            if not img_bytes:
                return None

            pil = Image.open(io.BytesIO(img_bytes))
            w, h = pil.size
            if w <= 400 or h <= 300:
                return None

            ocr_text = None
            if self.config.apply_ocr and OCR_AVAILABLE:
                ocr_text = extract_text_from_image_ocr(
                    img_bytes, w, h, is_chart=True, config=self.config
                )

            return {
                "index": 0,
                "page_number": 0,
                "type": "Page Render (contains all visuals)",
                "bytes": img_bytes,
                "ext": "png",
                "width": w,
                "height": h,
                "bbox": [0, 0, fitz_page.rect.width, fitz_page.rect.height],
                "ocr_text": ocr_text,
                "is_vector_chart": False,
                "is_page_render": True,
                "text_signals": [],
            }
        except Exception as exc:
            logger.debug("Page-render fallback failed: %s", exc)
            return None
