"""
table_parser.py - Table extraction module with multi-strategy approach.

Responsibilities:
- Extract tables via pdfplumber (line-based and text-based strategies)
- Extract tables via Camelot (lattice and stream flavours)
- Detect text-based tables from raw text
- Validate tables (filter out pie-chart artefacts, single-row headers, etc.)
- Deduplicate and merge split tables
- Export to Markdown, CSV, and raw list-of-lists
- Preserve bounding boxes and page numbers
"""

import re
import logging
from pathlib import Path

import fitz  # PyMuPDF
import pandas as pd

from utils import ExtractionConfig, timeout_camelot_read

logger = logging.getLogger("pdf_parser.table")


# ============================================================================
# Table validation helpers
# ============================================================================

def _get_table_signature(table_data):
    """Create a simple fingerprint to detect duplicate tables."""
    try:
        if isinstance(table_data, list) and table_data:
            first_row = str(table_data[0]) if table_data else ""
            cols = len(table_data[0]) if table_data else 0
            return f"{len(table_data)}x{cols}:{first_row[:50]}"
        return str(table_data)[:100]
    except Exception:
        return str(table_data)[:100]


def _get_table_cells_set(table_data):
    """Return a set of normalised non-empty cell values for similarity comparison."""
    cells = set()
    try:
        for row in table_data:
            for cell in row:
                s = str(cell).strip().replace("\n", " ")
                if s and s != "None" and len(s) > 1:
                    cells.add(s[:40].lower())
    except Exception:
        pass
    return cells


def _is_duplicate_table(table_data, existing_cell_sets, threshold=0.7):
    """Return True if *table_data* overlaps >threshold with any existing set."""
    new_cells = _get_table_cells_set(table_data)
    if len(new_cells) < 2:
        return False
    for existing in existing_cell_sets:
        if not existing:
            continue
        overlap = len(new_cells & existing)
        smaller = min(len(new_cells), len(existing))
        if smaller > 0 and overlap / smaller > threshold:
            return True
    return False


def _is_valid_table(table_data, fitz_page=None, bbox=None):
    """
    Structural validation – filters out graphics mis-detected as tables.

    Returns ``(is_valid: bool, reason: str)``.
    """
    if not table_data or len(table_data) == 0:
        return False, "empty_table"

    rows = len(table_data)
    cols = len(table_data[0]) if table_data else 0

    # Single-row: use font-analysis / content heuristics
    if rows == 1:
        first_text = " ".join(str(c) for c in table_data[0]).strip()
        if fitz_page and bbox:
            try:
                if not isinstance(bbox, fitz.Rect):
                    bbox = fitz.Rect(bbox)
                td = fitz_page.get_text("dict", clip=bbox)
                large = bold = total = 0
                for blk in td.get("blocks", []):
                    if blk.get("type") != 0:
                        continue
                    for ln in blk.get("lines", []):
                        for sp in ln.get("spans", []):
                            total += 1
                            if sp.get("size", 0) > 12:
                                large += 1
                            if "bold" in sp.get("font", "").lower() or sp.get("size", 0) > 14:
                                bold += 1
                if total and (large / total > 0.6 or bold / total > 0.6):
                    return False, "section_header_by_font_analysis"
            except Exception:
                pass
        if not any(c.isdigit() for c in first_text):
            return False, "text_only_header"
        if len(first_text) < 10:
            return False, "too_short_single_row"

    if cols > 20 or (rows < 3 and cols > 15):
        return False, "irregular_structure"

    total_cells = rows * cols
    if total_cells == 0:
        return False, "no_cells"

    none_count = sum(
        1 for row in table_data for cell in row if cell is None or str(cell).strip() == ""
    )
    if none_count / total_cells > 0.7:
        return False, "too_many_empty_cells"

    # Numeric content check (financial tables always contain numbers)
    numeric = 0
    sample_rows = min(5, rows)
    for row in table_data[:sample_rows]:
        for cell in row:
            s = str(cell).strip().replace(",", "").replace("%", "")
            if s and (s.replace(".", "").replace("-", "").isdigit() or any(c.isdigit() for c in s)):
                numeric += 1
    sr_cells = sample_rows * cols
    if sr_cells > 0 and numeric / sr_cells > 0.3:
        return True, "numeric_financial_table"

    # Drawing-density check (pie charts → many curves)
    if fitz_page and bbox:
        try:
            drawings = fitz_page.get_drawings()
            if not isinstance(bbox, fitz.Rect):
                bbox = fitz.Rect(bbox)
            overlap = sum(1 for d in drawings if d.get("rect") and bbox.intersects(d["rect"]))
            if overlap > 25:
                return False, "too_many_drawings_pie_chart"
        except Exception:
            pass

    return True, "valid"


# ============================================================================
# Single-column table unwrapping
# ============================================================================

_PURE_NUM_RE = re.compile(r'^-?\d[\d,]*\.?\d*$')
_SKIP_LINE_RE = re.compile(
    r'^(Source[:\s]|Data\s+as\s+of|Past\s+performance|Investors\s+should|#\s*$)',
    re.IGNORECASE,
)


def _classify_line(line):
    """Classify a single text line into (label, values_list, type).

    Types: 'data'   – label followed by ≥2 pure-numeric values
           'single' – label + 1 numeric value
           'mixed'  – label + tokens that are not all numeric (e.g. header "Index 2026 1M 3M")
           'text'   – no numeric token found
           'skip'   – boilerplate (source notes, disclaimers)
    """
    if _SKIP_LINE_RE.match(line):
        return line, [], 'skip'
    tokens = line.split()
    if not tokens:
        return '', [], 'text'
    # Find first purely-numeric token
    idx = None
    for i, t in enumerate(tokens):
        if _PURE_NUM_RE.match(t.replace(',', '')):
            idx = i
            break
    if idx is None:
        return line, [], 'text'
    label = ' '.join(tokens[:idx])
    rest = tokens[idx:]
    pure = [t.replace(',', '') for t in rest if _PURE_NUM_RE.match(t.replace(',', ''))]
    if len(pure) == len(rest) and len(pure) >= 2:
        return label, pure, 'data'
    if len(pure) == len(rest) and len(pure) == 1:
        return label, pure, 'single'
    return label, rest, 'mixed'


def _build_unwrap_header(raw_lines, target_cols):
    """Best-effort header row from pre-data classified lines."""
    # 1) Look for a 'mixed' line whose tokens match target_cols
    for label, vals, typ in raw_lines:
        if typ == 'mixed':
            toks = ([label] if label else []) + vals
            if len(toks) == target_cols:
                return toks
            if len(toks) == target_cols - 1:
                col0 = 'Index'
                for l, _, t in raw_lines:
                    if t == 'text' and len(l.split()) == 1 and l and l[0].isupper():
                        col0 = l
                        break
                return [col0] + toks

    # 2) Look for a numeric-only line that has exactly target_cols-1 values
    for label, vals, typ in raw_lines:
        if typ in ('data', 'single') and len(vals) == target_cols - 1:
            col0 = 'Index'
            for l, _, t in raw_lines:
                if t == 'text' and len(l.split()) == 1 and l and l[0].isupper():
                    col0 = l
                    break
            return [col0] + vals

    # 2b) Combine a data line (empty label, e.g. year headers) with
    #     compound tokens from a mixed line to reach target_cols.
    data_vals_line = None
    mixed_vals_line = None
    for label, vals, typ in raw_lines:
        if typ in ('data', 'single') and not label.strip() and vals:
            data_vals_line = vals
        elif typ == 'mixed' and vals:
            mixed_vals_line = (label, vals)
    if data_vals_line and mixed_vals_line:
        m_label, m_vals = mixed_vals_line
        compound = ' '.join(m_vals)  # e.g. ["1", "Year"] → "1 Year"
        col0 = 'Index'
        for l, _, t in raw_lines:
            if t == 'text' and len(l.split()) == 1 and l and l[0].isupper():
                col0 = l
                break
        candidate = [col0, compound] + data_vals_line
        if len(candidate) == target_cols:
            return candidate
        # Try without the compound if the data line alone needs just col0
        if len(data_vals_line) == target_cols - 1:
            return [col0] + data_vals_line

    # 3) Gather all tokens and take the last target_cols
    combined = []
    for label, vals, typ in raw_lines:
        if typ != 'skip':
            combined.extend(label.split() if label else [])
            combined.extend(vals)
    if len(combined) >= target_cols:
        return combined[-target_cols:]

    # 4) Generic fallback
    return ['Index'] + [f'Col{i}' for i in range(1, target_cols)]


def _unwrap_single_column_table(table_data):
    """
    Restructure 1-column tables where cells embed ``\\n``-separated data rows.

    Financial PDF tables often have thin or coloured grid lines that
    pdfplumber / camelot fail to detect, producing a single-column table
    whose cells contain newline-separated rows like::

        "10Y GSEC CMT 6.59 0.08 0.01 0.26 -0.17 -0.74 0.72\\n
         10Y AAA CMT 7.30 0.08 0.01 0.20 0.06 -0.42 0.71"

    This function splits those cells back into proper rows and columns.

    Returns ``(restructured_data, True)`` on success,
    ``(table_data, False)`` unchanged otherwise.
    """
    if not table_data or not table_data[0]:
        return table_data, False

    max_cols = max((len(r) for r in table_data if r), default=0)
    if max_cols > 2:
        return table_data, False

    # Quick check – any cell with \n ?
    if not any('\n' in str(c) for r in table_data if r for c in r if c):
        return table_data, False

    # --- flatten cells → individual lines ---
    lines = []
    for row in table_data:
        for cell in row:
            text = str(cell).strip() if cell else ''
            for ln in text.split('\n'):
                ln = ln.strip()
                if ln:
                    lines.append(ln)

    if len(lines) < 3:
        return table_data, False

    # --- classify each line ---
    classified = [_classify_line(ln) for ln in lines]

    # --- need ≥2 'data' lines (label + ≥2 pure-numeric values) ---
    data_items = [(l, n) for l, n, t in classified if t == 'data']
    if len(data_items) < 2:
        return table_data, False

    # --- robust target_n determination ---
    # For each data line, compute ALL valid n values (lengths of trailing
    # all-numeric token sequences at every possible split point).
    # The correct target_n is the largest n supported by ≥95% of data lines.
    # This handles index names containing numbers (e.g. "Nifty 50").
    #
    # Lines with EMPTY labels (purely numeric, like "2024 2023 2022 ...")
    # are likely sub-header / year-header rows, not data.  Exclude them
    # from the vote so they don't drag target_n down.
    from collections import Counter
    valid_per_line = []
    for label, nums, typ in classified:
        if typ != 'data':
            continue
        if not label.strip():
            continue  # skip label-less lines (likely header/year rows)
        tokens = (label.split() if label else []) + nums
        ns_set = set()
        for sp in range(len(tokens)):
            rest = tokens[sp:]
            if len(rest) < 2:
                break
            if all(_PURE_NUM_RE.match(t.replace(',', '')) for t in rest):
                ns_set.add(len(rest))
        valid_per_line.append(ns_set)

    # If excluding empty-label lines left nothing, retry with all data lines
    if not valid_per_line:
        for label, nums, typ in classified:
            if typ != 'data':
                continue
            tokens = (label.split() if label else []) + nums
            ns_set = set()
            for sp in range(len(tokens)):
                rest = tokens[sp:]
                if len(rest) < 2:
                    break
                if all(_PURE_NUM_RE.match(t.replace(',', '')) for t in rest):
                    ns_set.add(len(rest))
            valid_per_line.append(ns_set)

    if not valid_per_line:
        return table_data, False

    # Build candidate_ns: n → number of data lines that support it
    candidate_ns = {}
    for ns_set in valid_per_line:
        for n in ns_set:
            candidate_ns[n] = candidate_ns.get(n, 0) + 1

    # Pick largest n supported by ≥95% of data lines
    total_lines = len(valid_per_line)
    threshold = total_lines * 0.95
    target_n = None
    for n in sorted(candidate_ns.keys(), reverse=True):
        if candidate_ns[n] >= threshold:
            target_n = n
            break

    if target_n is None:
        # Fallback: use most common from first pass
        target_n = Counter(len(n) for _, n in data_items).most_common(1)[0][0]

    target_cols = target_n + 1  # label column + N value columns
    # --- second pass: re-classify with target_n guidance ---
    # This handles labels like "Nifty 50" where "50" is not a value.
    def _reclassify(line, target_n):
        if _SKIP_LINE_RE.match(line):
            return line, [], 'skip'
        tokens = line.split()
        if not tokens:
            return '', [], 'text'
        # Try every possible split point and pick the one giving target_n values
        for sp in range(len(tokens)):
            rest = tokens[sp:]
            if len(rest) != target_n:
                continue
            if all(_PURE_NUM_RE.match(t.replace(',', '')) for t in rest):
                label = ' '.join(tokens[:sp])
                return label, [t.replace(',', '') for t in rest], 'data'
        # No exact match – fall back to original classification
        return _classify_line(line)

    classified = [_reclassify(ln, target_n) for ln in lines]
    # --- separate header vs. data ---
    hdr_raw = []
    result = []
    started = False

    for label, vals, typ in classified:
        if typ == 'skip':
            continue
        if not started:
            if typ == 'data' and len(vals) == target_n:
                hdr = _build_unwrap_header(hdr_raw, target_cols)
                result.append(hdr)
                result.append([label] + vals)
                started = True
            else:
                hdr_raw.append((label, vals, typ))
        else:
            if typ == 'data':
                if len(vals) == target_n:
                    result.append([label] + vals)
                elif len(vals) > target_n:
                    ex = len(vals) - target_n
                    lbl = (label + ' ' + ' '.join(vals[:ex])).strip()
                    result.append([lbl] + vals[ex:])
                elif len(vals) >= target_n - 1:
                    row = [label] + vals
                    row += [''] * (target_cols - len(row))
                    result.append(row)
            # text / mixed / single lines in data section are skipped
            # (sub-headers, source notes, etc.)

    if len(result) < 3:  # header + ≥2 data rows
        return table_data, False

    return result, True


# ============================================================================
# Header cleaning / column splitting
# ============================================================================

def clean_table_headers(table_data):
    """
    Fix tables extracted as a single merged column by splitting space-separated
    values into proper columns.
    """
    if not table_data or not table_data[0]:
        return table_data

    if len(table_data[0]) == 1:
        first_cell = str(table_data[0][0]).strip()
        if len(first_cell.split()) > 3:
            split_data = []
            for ridx, row in enumerate(table_data):
                if not (row and row[0]):
                    split_data.append(row)
                    continue
                content = " ".join(str(row[0]).split("\n"))
                if ridx == 0:
                    split_row = content.split()
                else:
                    numbers = re.findall(r"(?:^|\s)(-?\d+\.?\d*)(?=\s|$)", content)
                    numbers = [n.strip() for n in numbers]
                    if numbers:
                        first_num = numbers[0]
                        pat = r"(?:^|\s)" + re.escape(first_num) + r"(?=\s|$)"
                        m = re.search(pat, content)
                        if m:
                            label = content[: m.start()].strip()
                        else:
                            label = content
                            for n in numbers:
                                idx = content.find(" " + n + " ")
                                if idx == -1:
                                    idx = content.find(" " + n)
                                if idx != -1:
                                    label = content[:idx].strip()
                                    break
                        split_row = [label] + numbers
                    else:
                        split_row = [content]
                split_data.append(split_row)

            if split_data:
                max_cols = max(len(r) for r in split_data)
                for r in split_data:
                    while len(r) < max_cols:
                        r.append("")
                table_data = split_data

    # Clean each cell
    cleaned = []
    for row in table_data:
        cleaned.append([str(c).strip() if c else "" for c in row])
    return cleaned


# ============================================================================
# Markdown export
# ============================================================================

def table_to_markdown(table_data):
    """Convert list-of-lists *table_data* to a Markdown table string."""
    if not table_data or not table_data[0]:
        return None
    try:
        table_data = clean_table_headers(table_data)
        rows = [r for r in table_data if r and any(str(c).strip() for c in r)]
        if not rows:
            return None

        if len(rows) > 1:
            try:
                df = pd.DataFrame(rows[1:], columns=rows[0])
            except Exception:
                df = pd.DataFrame(rows)
        else:
            df = pd.DataFrame(rows)

        df = df.fillna("")
        try:
            df = df.applymap(lambda x: str(x).strip() if x else "")
        except AttributeError:
            df = df.map(lambda x: str(x).strip() if x else "")

        df = df.loc[:, (df != "").any(axis=0)]
        if df.shape[0] < 1 or df.shape[1] < 1:
            return None
        return df.to_markdown(index=False)
    except Exception:
        try:
            lines = []
            for row in table_data[:10]:
                if row:
                    lines.append("| " + " | ".join(str(c) if c else "" for c in row) + " |")
            if len(lines) > 1:
                sep = "| " + " | ".join(["---"] * len(table_data[0])) + " |"
                lines.insert(1, sep)
            return "\n".join(lines) if lines else None
        except Exception:
            return None


# ============================================================================
# Text-based table detection
# ============================================================================

def detect_tables_in_text(text):
    """Detect table-like structures inside plain text (tab / multi-space separated)."""
    if not text:
        return []
    lines = text.split("\n")
    buf = []
    tables = []
    for line in lines:
        if "\t" in line or "  " in line:
            buf.append(line)
        elif buf and len(buf) >= 3:
            tables.append("\n".join(buf))
            buf = []
    if buf and len(buf) >= 3:
        tables.append("\n".join(buf))
    return tables


# ============================================================================
# TableParser (main façade)
# ============================================================================

class TableParser:
    """
    High-level table extraction that combines multiple strategies, validates,
    deduplicates, and merges split tables.

    Returns a list of table dicts per page.
    """

    # Keywords / patterns used for automatic table-type classification
    _TYPE_PATTERNS = {
        "product_labelling": [
            r"(?i)risk[\s_-]?o[\s_-]?meter",
            r"(?i)benchmark",
            r"(?i)suitable\s+for",
            r"(?i)product\s+labelling",
            r"(?i)riskometer",
        ],
        "index_table": [
            r"(?i)page\s*no",
            r"(?i)^index$",
            r"(?i)table\s+of\s+contents",
        ],
        "performance_table": [
            r"(?i)\breturn",
            r"(?i)\bnav\b",
            r"(?i)\bcagr\b",
            r"(?i)\bsince\s+inception",
            r"(?i)annuali[sz]ed",
        ],
        "holdings_table": [
            r"(?i)\bholding",
            r"(?i)\bportfolio",
            r"(?i)\bsector\b.*%",
            r"(?i)\bweight\b",
            r"(?i)\basset\s+allocation",
        ],
        "fund_info_table": [
            r"(?i)\baum\b",
            r"(?i)\bexpense\s+ratio",
            r"(?i)\bfund\s+manager",
            r"(?i)\binception\s+date",
            r"(?i)\bscheme\s+type",
        ],
        "sip_table": [
            r"(?i)\bsip\b",
            r"(?i)systematic\s+investment",
        ],
        "dividend_table": [
            r"(?i)\bdividend",
            r"(?i)\bIDCW",
            r"(?i)\bincome\s+distribution",
        ],
    }

    def __init__(self, config: ExtractionConfig = None):
        self.config = config or ExtractionConfig()

    # ------------------------------------------------------------------
    def extract(self, fitz_page, plumber_page=None, pdf_path=None, page_text=""):
        """
        Extract all tables from a single page.

        Returns::

            [
                {
                    "index": int,
                    "page_number": int,
                    "markdown": str,
                    "data": [[...], ...],
                    "bbox": [x0,y0,x1,y1] | None,
                    "source": str,
                },
                ...
            ]
        """
        page_num = fitz_page.number + 1
        tables_out = []
        sigs = set()
        cell_sets = []

        if not self.config.enable_table_extraction:
            return tables_out

        # ---- Strategy 1: pdfplumber ----
        if plumber_page:
            self._extract_pdfplumber(
                plumber_page, fitz_page, tables_out, sigs, cell_sets, page_num
            )

        # ---- Strategy 2: Camelot ----
        if pdf_path:
            self._extract_camelot(
                pdf_path, fitz_page, tables_out, sigs, cell_sets, page_num
            )

        # ---- Strategy 3: text-based detection ----
        if len(tables_out) < 5 and page_text:
            for tt in detect_tables_in_text(page_text):
                sig = _get_table_signature(tt)
                if sig not in sigs:
                    tables_out.append(
                        {
                            "index": len(tables_out) + 1,
                            "page_number": page_num,
                            "markdown": tt,
                            "data": None,
                            "bbox": None,
                            "source": "text",
                        }
                    )
                    sigs.add(sig)

        # ---- Post-processing: merge adjacent tables with same structure ----
        tables_out = self._merge_adjacent(tables_out)

        # Re-index and classify
        for idx, t in enumerate(tables_out):
            t["index"] = idx + 1
            t["table_type"] = self._classify_table_type(t)

        if tables_out:
            logger.debug(
                "Page %d: extracted %d table(s) [%s]",
                page_num,
                len(tables_out),
                ", ".join(set(t["source"] for t in tables_out)),
            )
        return tables_out

    # ------------------------------------------------------------------
    # Strategy implementations
    # ------------------------------------------------------------------
    def _extract_pdfplumber(self, plumber_page, fitz_page, out, sigs, cell_sets, page_num):
        try:
            settings_lines = {
                "vertical_strategy": "lines",
                "horizontal_strategy": "lines",
                "snap_tolerance": 6,
                "join_tolerance": 6,
            }
            settings_text = {
                "vertical_strategy": "text",
                "horizontal_strategy": "text",
                "snap_tolerance": 6,
                "join_tolerance": 6,
            }

            tbl_lines = plumber_page.extract_tables(table_settings=settings_lines) or []
            tbl_text = plumber_page.extract_tables(table_settings=settings_text) or []

            tables = tbl_lines if len(tbl_lines) >= len(tbl_text) else tbl_text
            if tbl_lines and tbl_text:
                avg_l = (
                    sum(len(r) for t in tbl_lines for r in t if r)
                    / max(sum(len(t) for t in tbl_lines), 1)
                )
                avg_t = (
                    sum(len(r) for t in tbl_text for r in t if r)
                    / max(sum(len(t) for t in tbl_text), 1)
                )
                # Only prefer text strategy if it also found a comparable
                # number of tables.  Lines-strategy often produces more
                # individual tables that simply need unwrapping.
                if avg_t > avg_l and len(tbl_text) >= len(tbl_lines) * 0.5:
                    tables = tbl_text

            # Get bounding boxes
            try:
                table_objs = plumber_page.find_tables()
                bboxes = [t.bbox for t in table_objs] if table_objs else []
            except Exception:
                bboxes = []

            logger.debug("pdfplumber: lines=%d, text=%d, selected=%d tables",
                         len(tbl_lines), len(tbl_text), len(tables))

            for tidx, table in enumerate(tables):
                if not table:
                    logger.debug("  table %d: skipped (empty)", tidx)
                    continue
                non_empty = sum(1 for r in table for c in r if c and str(c).strip())
                if non_empty < 2:
                    logger.debug("  table %d: skipped (non_empty=%d)", tidx, non_empty)
                    continue

                bbox = bboxes[tidx] if tidx < len(bboxes) else None
                valid, reason = _is_valid_table(table, fitz_page, bbox)
                if not valid:
                    logger.debug("  table %d: invalid (%s)", tidx, reason)
                    continue

                # Try to unwrap single-column tables with \n-separated rows
                unwrapped, did_unwrap = _unwrap_single_column_table(table)
                if did_unwrap:
                    cleaned = unwrapped
                    logger.debug("  table %d: unwrapped to %dx%d",
                                 tidx, len(cleaned), len(cleaned[0]) if cleaned else 0)
                else:
                    needs_clean = False
                    if len(table[0]) <= 2:
                        for r in table[:3]:
                            if r and r[0] and len(str(r[0]).split()) > 4:
                                needs_clean = True
                                break
                    cleaned = clean_table_headers(table) if needs_clean else table
                md = table_to_markdown(cleaned)
                if not md:
                    logger.debug("  table %d: skipped (no markdown)", tidx)
                    continue

                sig = _get_table_signature(table)
                if sig in sigs or _is_duplicate_table(table, cell_sets):
                    logger.debug("  table %d: skipped (duplicate)", tidx)
                    continue
                sigs.add(sig)
                cell_sets.append(_get_table_cells_set(table))

                out.append(
                    {
                        "index": len(out) + 1,
                        "page_number": page_num,
                        "markdown": md,
                        "data": cleaned,
                        "bbox": list(bbox) if bbox else None,
                        "source": "pdfplumber",
                    }
                )
        except Exception as exc:
            logger.debug("pdfplumber table extraction failed: %s", exc)

    def _extract_camelot(self, pdf_path, fitz_page, out, sigs, cell_sets, page_num):
        flavours = (
            ["lattice"]
            if self.config.use_fast_table_detection
            else ["lattice", "stream"]
        )
        for flavour in flavours:
            if flavour == "stream" and len(out) >= 3:
                break
            try:
                cam_tables = timeout_camelot_read(
                    str(pdf_path),
                    str(page_num),
                    flavor=flavour,
                    config=self.config,
                )
                if not cam_tables:
                    continue
                for ct in cam_tables:
                    try:
                        df = ct.df
                        if df.empty or (df.shape[0] < 2 and df.shape[1] < 2):
                            continue
                        td = [df.iloc[0].tolist()] + df.iloc[1:].values.tolist()
                        valid, _ = _is_valid_table(td, fitz_page)
                        if not valid:
                            continue
                        # Try to unwrap single-column tables with \n-separated rows
                        unwrapped, did_unwrap = _unwrap_single_column_table(td)
                        if did_unwrap:
                            cleaned = unwrapped
                        else:
                            cleaned = clean_table_headers(td) if len(df.columns) == 1 else td
                        # Skip garbled single-column tables that expanded to too many columns
                        if cleaned and cleaned[0] and len(cleaned[0]) > 15:
                            continue
                        sig = _get_table_signature(td)
                        if sig in sigs or _is_duplicate_table(td, cell_sets):
                            continue
                        sigs.add(sig)
                        cell_sets.append(_get_table_cells_set(td))

                        if cleaned and len(cleaned) > 1:
                            mdf = pd.DataFrame(cleaned[1:], columns=cleaned[0])
                        else:
                            mdf = pd.DataFrame(df.iloc[1:].values, columns=df.iloc[0].tolist())

                        out.append(
                            {
                                "index": len(out) + 1,
                                "page_number": page_num,
                                "markdown": mdf.to_markdown(index=False),
                                "data": cleaned or td,
                                "bbox": list(ct._bbox) if hasattr(ct, "_bbox") else None,
                                "source": f"camelot_{flavour}",
                            }
                        )
                    except Exception:
                        continue
            except Exception:
                continue

    # ------------------------------------------------------------------
    # Table type classification
    # ------------------------------------------------------------------
    @classmethod
    def _classify_table_type(cls, table_dict):
        """
        Determine the semantic type of a table by scanning its content
        against known keyword patterns.

        Returns one of: product_labelling, index_table, performance_table,
        holdings_table, fund_info_table, sip_table, dividend_table, general.
        """
        # Build a single searchable string from markdown + first rows
        searchable = (table_dict.get("markdown") or "")[:600]
        data = table_dict.get("data")
        if data:
            for row in data[:5]:
                if row:
                    searchable += " " + " ".join(str(c) for c in row if c)

        best_type = "general"
        best_hits = 0
        for ttype, patterns in cls._TYPE_PATTERNS.items():
            hits = sum(1 for p in patterns if re.search(p, searchable))
            if hits > best_hits:
                best_hits = hits
                best_type = ttype

        # Heuristic: if only 2 columns with string + page-number, likely index
        if best_type == "general" and data and len(data) > 3:
            if data[0] and len(data[0]) == 2:
                num_rows = sum(
                    1 for r in data[1:]
                    if r and len(r) >= 2 and str(r[-1]).strip().isdigit()
                )
                if num_rows / max(len(data) - 1, 1) > 0.6:
                    best_type = "index_table"

        return best_type

    # ------------------------------------------------------------------
    # Merge adjacent tables with identical column structure
    # ------------------------------------------------------------------
    @staticmethod
    def _can_merge(t1, t2):
        d1, d2 = t1.get("data"), t2.get("data")
        if not d1 or not d2 or not d1[0] or not d2[0]:
            return False
        if len(d1[0]) != len(d2[0]) or len(d1[0]) < 2:
            return False
        # 2-column holdings tables
        if len(d1[0]) == 2:
            try:
                s = str(d2[0][1]).strip()
                if "%" in s or s.replace(".", "").replace(",", "").isdigit():
                    return True
            except Exception:
                pass
        first = str(d2[0][0]).strip().lower()
        if any(w in first for w in ["name", "period", "scheme", "benchmark", "returns", "index"]):
            return False
        # If t2's first row is mostly non-numeric text → it's a header → don't merge
        try:
            first_row = d2[0]
            text_cells = sum(
                1 for c in first_row
                if c and not _PURE_NUM_RE.match(str(c).replace(',', '').strip())
            )
            if text_cells > len(first_row) * 0.5:
                return False
        except Exception:
            pass
        return True

    def _merge_adjacent(self, tables):
        if len(tables) < 2:
            return tables
        merged = []
        skip = set()
        for i in range(len(tables)):
            if i in skip:
                continue
            cur = tables[i]
            mdata = list(cur["data"]) if cur.get("data") else None
            j = i + 1
            while j < len(tables):
                nxt = tables[j]
                if self._can_merge(cur, nxt):
                    nd = nxt.get("data", [])
                    if mdata and nd:
                        mdata.extend(nd[1:] if len(nd) > 1 else nd)
                        skip.add(j)
                        j += 1
                    else:
                        break
                else:
                    break

            if mdata and cur.get("data") and len(mdata) > len(cur["data"]):
                try:
                    df2 = pd.DataFrame(mdata[1:], columns=mdata[0])
                    merged.append(
                        {
                            "index": len(merged) + 1,
                            "page_number": cur.get("page_number"),
                            "markdown": df2.to_markdown(index=False),
                            "data": mdata,
                            "bbox": cur.get("bbox"),
                            "source": cur.get("source", "merged"),
                        }
                    )
                except Exception:
                    merged.append(cur)
            else:
                merged.append(cur)
        return merged
