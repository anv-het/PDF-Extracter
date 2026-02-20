"""
pdf_parser.py - Main controller for the modular PDF parser.

Orchestrates text, table, image, and graph extraction across all pages of a
PDF document and assembles the results into a structured JSON output.

Usage
-----
CLI::

    python pdf_parser.py --input document.pdf --output output_dir
    python pdf_parser.py --input all_pdf/ --output output/ --fast
    python pdf_parser.py --input all_pdf/ --output output/ --resume

Library::

    from pdf_parser import PDFParser
    parser = PDFParser(config=ExtractionConfig(fast_mode=True))
    result = parser.parse("document.pdf", output_dir="output/document")
"""

import os
import csv
import json
import logging
import argparse
from pathlib import Path

import fitz  # PyMuPDF
import pdfplumber
import pandas as pd

from utils import (
    ExtractionConfig,
    setup_logging,
    configure_tesseract,
    load_progress,
    save_progress,
    is_pdf_processed,
    set_current_pdf,
    clear_current_pdf,
    OCR_AVAILABLE,
    extract_text_from_image_ocr,
)
from text_parser import TextParser
from table_parser import TableParser
from image_parser import ImageParser
from graph_parser import GraphParser, detect_chart_regions

logger = logging.getLogger("pdf_parser")


# ============================================================================
# PDFParser – main orchestrator
# ============================================================================

class PDFParser:
    """
    Production-level PDF parser that coordinates four extraction modules and
    writes structured output per page.

    Parameters
    ----------
    config : ExtractionConfig, optional
        Shared configuration object. Created automatically if omitted.
    """

    def __init__(self, config: ExtractionConfig = None):
        self.config = config or ExtractionConfig()
        self.text_parser = TextParser(self.config)
        self.table_parser = TableParser(self.config)
        self.image_parser = ImageParser(self.config)
        self.graph_parser = GraphParser(self.config)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def parse(self, pdf_path, output_dir="output"):
        """
        Parse a single PDF and write results to *output_dir*.

        Returns a ``dict`` with per-page data and overall statistics.
        """
        pdf_path = str(pdf_path)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        doc = fitz.open(pdf_path)
        plumber_pdf = self._open_pdfplumber(pdf_path)

        total_pages = len(doc)
        logger.info("Processing PDF: %s (%d pages)", pdf_path, total_pages)

        stats = {
            "total_pages": total_pages,
            "pages_with_text": 0,
            "pages_with_images": 0,
            "pages_with_tables": 0,
            "pages_with_graphs": 0,
            "failed_pages": 0,
        }

        all_pages = []

        for page_num in range(total_pages):
            logger.info("Processing page %d/%d", page_num + 1, total_pages)
            try:
                fitz_page = doc[page_num]
                plumber_page = (
                    plumber_pdf.pages[page_num] if plumber_pdf else None
                )

                page_result = self._process_page(
                    fitz_page, plumber_page, doc, pdf_path
                )
                all_pages.append(page_result)

                # Write per-page output
                page_folder = output_path / f"page_{page_num + 1}"
                page_folder.mkdir(exist_ok=True)
                self._write_page_output(page_result, page_folder)

                # Update stats
                if page_result["text"] and len(page_result["text"].get("formatted_text", "")) > 50:
                    stats["pages_with_text"] += 1
                if page_result["images"]:
                    stats["pages_with_images"] += 1
                if page_result["tables"]:
                    stats["pages_with_tables"] += 1
                if page_result["graphs"]:
                    stats["pages_with_graphs"] += 1

            except Exception as exc:
                logger.error("Page %d failed: %s", page_num + 1, exc)
                stats["failed_pages"] += 1
                all_pages.append({"page_number": page_num + 1, "error": str(exc)})

        # Write combined JSON
        self._write_combined_json(all_pages, output_path, pdf_path=pdf_path)

        doc.close()
        if plumber_pdf:
            plumber_pdf.close()

        logger.info(
            "Complete: %d pages processed, %d failed",
            total_pages - stats["failed_pages"],
            stats["failed_pages"],
        )
        return {"pages": all_pages, "stats": stats}

    # ------------------------------------------------------------------
    # Per-page processing
    # ------------------------------------------------------------------
    def _process_page(self, fitz_page, plumber_page, doc, pdf_path):
        """Run all four extraction modules on a single page."""
        page_num = fitz_page.number + 1

        # 1. Text (includes layout analysis)
        text_result = self.text_parser.extract(
            fitz_page, plumber_page=plumber_page, doc=doc
        )
        layout = text_result.get("layout_analysis", {})
        table_regions = layout.get("table_regions", [])

        # Detect chart regions early so text parser can exclude chart-overlapping text
        chart_regions = []
        try:
            chart_regions = detect_chart_regions(
                fitz_page, self.config, table_regions=table_regions
            )
        except Exception:
            pass

        # Re-run text with chart regions if multi-column
        if chart_regions and layout.get("column_count", 1) > 1:
            text_result = self.text_parser.extract(
                fitz_page, plumber_page=plumber_page, doc=doc,
                chart_regions=chart_regions,
            )

        # 2. Tables
        tables_result = self.table_parser.extract(
            fitz_page,
            plumber_page=plumber_page,
            pdf_path=pdf_path,
            page_text=text_result.get("formatted_text", ""),
        )

        # 3. Images (non-chart embedded images)
        images_result = self.image_parser.extract(fitz_page, doc)
        # Filter out images already captured as graphs
        images_result = [
            img for img in images_result
            if "Chart" not in img.get("type", "") and "Graph" not in img.get("type", "")
        ]

        # 4. Graphs / Charts
        graphs_result = self.graph_parser.extract(
            fitz_page, doc,
            plumber_page=plumber_page,
            table_regions=table_regions,
        )

        return {
            "page_number": page_num,
            "text": text_result,
            "tables": tables_result,
            "images": images_result,
            "graphs": graphs_result,
        }

    # ------------------------------------------------------------------
    # Output writers
    # ------------------------------------------------------------------
    def _write_page_output(self, page_data, page_folder):
        """Write structured per-page output to disk."""
        page_num = page_data["page_number"]

        # --- Text ---
        txt_folder = page_folder / "txt"
        txt_folder.mkdir(exist_ok=True)
        text_data = page_data.get("text", {})
        with open(txt_folder / "text_content.txt", "w", encoding="utf-8", newline="\n") as f:
            f.write(f"{'=' * 80}\nPAGE {page_num} - TEXT CONTENT\n{'=' * 80}\n\n")
            f.write(text_data.get("formatted_text", ""))

        # --- Images ---
        images = page_data.get("images", [])
        if images:
            img_folder = page_folder / "images"
            img_folder.mkdir(exist_ok=True)
            with open(img_folder / "image_descriptions.txt", "w", encoding="utf-8", newline="\n") as f:
                f.write(f"{'=' * 80}\nPAGE {page_num} - IMAGES\n{'=' * 80}\n\n")
                for img in images:
                    fname = f"image_{img['index'] + 1}.{img['ext']}"
                    with open(img_folder / fname, "wb") as bf:
                        bf.write(img["bytes"])
                    img["_saved_file"] = f"images/{fname}"
                    f.write(f"Image {img['index'] + 1}: {img.get('image_type', img['type'])}\n")
                    f.write(f"  Description: {img.get('description', '')}\n")
                    f.write(f"  Size: {img['width']}x{img['height']}px\n")
                    if img.get("bbox"):
                        f.write(f"  BBox: {img['bbox']}\n")
                    f.write(f"  File: {fname}\n")
                    if img.get("ocr_text"):
                        f.write(f"  OCR: {img['ocr_text'][:200]}\n")
                    f.write("\n")

        # --- Graphs ---
        graphs = page_data.get("graphs", [])
        if graphs:
            graph_folder = page_folder / "graphs"
            graph_folder.mkdir(exist_ok=True)
            with open(graph_folder / "graph_data.txt", "w", encoding="utf-8", newline="\n") as f:
                f.write(f"{'=' * 80}\nPAGE {page_num} - CHARTS / GRAPHS\n{'=' * 80}\n\n")
                f.write(f"Found {len(graphs)} chart(s)/graph(s)\n\n")
                for idx, g in enumerate(graphs):
                    gname = f"graph_{idx + 1}.{g['ext']}"
                    with open(graph_folder / gname, "wb") as bf:
                        bf.write(g["bytes"])
                    g["_saved_file"] = f"graphs/{gname}"
                    f.write(f"--- GRAPH {idx + 1} ---\n")
                    f.write(f"Graph Type: {g.get('graph_type', 'general_chart')}\n")
                    f.write(f"Description: {g.get('description', '')}\n")
                    f.write(f"File: {gname}\n")
                    f.write(f"Size: {g['width']}x{g['height']}px\n")
                    if g.get("bbox"):
                        f.write(f"BBox: {g['bbox']}\n")
                    if g.get("risk_category"):
                        f.write(f"Risk Category: {g['risk_category']}\n")
                    if g.get("text_signals"):
                        f.write(f"Signals: {', '.join(g['text_signals'])}\n")
                    if g.get("is_page_render"):
                        f.write("** Full page render – includes all visual elements **\n")
                    if g.get("ocr_text"):
                        f.write(f"\nExtracted text (OCR):\n{'-' * 40}\n{g['ocr_text']}\n")
                    f.write("\n")

        # --- Tables ---
        tables = page_data.get("tables", [])
        if tables:
            tbl_folder = page_folder / "tables"
            tbl_folder.mkdir(exist_ok=True)

            for tbl in tables:
                base = f"table_{tbl['index']}"
                tbl["_saved_csv"] = f"tables/{base}.csv"
                tbl["_saved_md"] = f"tables/{base}.md"

                # Markdown
                with open(tbl_folder / f"{base}.md", "w", encoding="utf-8", newline="\n") as f:
                    f.write(f"# Table {tbl['index']}\n\n")
                    if tbl.get("table_type"):
                        f.write(f"**Type:** {tbl['table_type']}\n\n")
                    if tbl.get("source"):
                        f.write(f"*Extracted using: {tbl['source']}*\n\n")
                    f.write(tbl["markdown"])

                # Individual CSV
                if tbl.get("data"):
                    try:
                        td = tbl["data"]
                        if td and len(td) > 1:
                            df = pd.DataFrame(td[1:], columns=td[0])
                        else:
                            df = pd.DataFrame(td)
                        df.to_csv(
                            tbl_folder / f"{base}.csv",
                            index=False,
                            encoding="utf-8",
                            lineterminator="\n",
                        )
                    except Exception:
                        pass
                elif tbl.get("markdown"):
                    # Fallback: parse markdown table into CSV
                    try:
                        rows = []
                        for line in tbl["markdown"].split("\n"):
                            line = line.strip()
                            if not line or line.startswith("|:") or line.startswith("|-"):
                                continue
                            if line.startswith("|") and line.endswith("|"):
                                cells = [c.strip() for c in line.strip("|").split("|")]
                                rows.append(cells)
                            elif line:
                                rows.append([line])
                        if rows:
                            with open(tbl_folder / f"{base}.csv", "w",
                                      encoding="utf-8", newline="") as cf:
                                csv.writer(cf).writerows(rows)
                    except Exception:
                        pass

                # TXT
                with open(tbl_folder / f"{base}.txt", "w", encoding="utf-8", newline="\n") as f:
                    f.write(f"Table {tbl['index']} ({tbl.get('table_type', 'general')})\n{'=' * 80}\n\n")
                    f.write(tbl["markdown"])

            # --- Consolidated tables.csv ---
            self._write_consolidated_csv(tables, tbl_folder / "tables.csv")

        # --- Page summary ---
        self._write_page_summary(page_data, page_folder)

        # --- Layout JSON ---
        layout = text_data.get("layout_analysis", {})
        if layout:
            try:
                with open(page_folder / "layout_analysis.json", "w", encoding="utf-8", newline="\n") as f:
                    json.dump(layout, f, indent=2, default=str, ensure_ascii=False)
            except Exception:
                pass

        # --- Per-page structured JSON (matches combined output format) ---
        structured_page = {
            "page_number": page_num,
            "text": text_data.get("classified_blocks", []),
            "tables": [
                {
                    "table_type": t.get("table_type", "general"),
                    "source": t.get("source"),
                    "bbox": t.get("bbox"),
                    "data": t.get("data"),
                    "markdown": t.get("markdown"),
                    "file": t.get("_saved_csv"),
                }
                for t in tables
            ],
            "images": [
                {
                    "image_type": img.get("image_type", img.get("type", "unknown")),
                    "description": img.get("description", ""),
                    "width": img.get("width"),
                    "height": img.get("height"),
                    "bbox": img.get("bbox"),
                    "file": img.get("_saved_file"),
                }
                for img in images
            ],
            "graphs": [
                {
                    "graph_type": g.get("graph_type", "general_chart"),
                    "description": g.get("description", ""),
                    "width": g.get("width"),
                    "height": g.get("height"),
                    "bbox": g.get("bbox"),
                    "file": g.get("_saved_file"),
                    **( {"risk_category": g["risk_category"]}
                        if g.get("risk_category") else {}),
                }
                for g in graphs
            ],
        }
        try:
            with open(page_folder / "structured_data.json", "w", encoding="utf-8", newline="\n") as f:
                json.dump(structured_page, f, indent=2, ensure_ascii=False, default=str)
        except Exception:
            pass

    def _write_page_summary(self, page_data, page_folder):
        page_num = page_data["page_number"]
        text_data = page_data.get("text", {})
        layout = text_data.get("layout_analysis", {})

        with open(page_folder / "page_summary.txt", "w", encoding="utf-8", newline="\n") as f:
            f.write(f"{'=' * 80}\nPAGE {page_num} - SUMMARY\n{'=' * 80}\n\n")
            f.write("Layout Analysis:\n")
            f.write(f"  Type: {layout.get('layout_type', 'unknown')}\n")
            f.write(f"  Columns: {layout.get('column_count', 1)}\n")
            dims = layout.get("dimensions", {})
            f.write(f"  Dimensions: {dims.get('width', 0):.1f} x {dims.get('height', 0):.1f}\n")
            f.write(f"  Text density: {layout.get('text_density', 0):.2%}\n")
            f.write(f"  Strategy: {text_data.get('extraction_strategy', 'unknown')}\n\n")
            f.write("Content:\n")
            has_text = bool(text_data.get("formatted_text", "")) and len(text_data.get("formatted_text", "")) > 50
            f.write(f"  Text: {'Yes' if has_text else 'No'}\n")
            f.write(f"  Images: {len(page_data.get('images', []))}\n")
            f.write(f"  Graphs: {len(page_data.get('graphs', []))}\n")
            f.write(f"  Tables: {len(page_data.get('tables', []))}\n")

    @staticmethod
    def _write_consolidated_csv(tables, csv_path):
        """
        Write all tables on a page into a single consolidated CSV.

        Each table section is preceded by a marker row:
        ``[Table N],[type],[source]`` followed by the table rows, then a blank.
        """
        try:
            with open(csv_path, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                for tbl in tables:
                    data = tbl.get("data")
                    # Marker row
                    writer.writerow([
                        f"[Table {tbl.get('index', '?')}]",
                        f"Type: {tbl.get('table_type', 'general')}",
                        f"Source: {tbl.get('source', 'unknown')}",
                    ])
                    if data:
                        for row in data:
                            writer.writerow([str(c) if c else "" for c in row])
                    elif tbl.get("markdown"):
                        # Parse markdown table into CSV rows
                        for line in tbl["markdown"].split("\n"):
                            line = line.strip()
                            if not line or line.startswith("|:") or line.startswith("|-"):
                                continue
                            if line.startswith("|") and line.endswith("|"):
                                cells = [c.strip() for c in line.strip("|").split("|")]
                                writer.writerow(cells)
                            elif line:
                                writer.writerow([line])
                    writer.writerow([])  # blank separator
        except Exception:
            pass

    def _write_combined_json(self, all_pages, output_path, pdf_path=""):
        """
        Write a single structured JSON with the ``metadata`` + ``pages[]``
        format the downstream pipeline expects.
        """
        metadata = {
            "file_name": Path(pdf_path).name if pdf_path else "",
            "total_pages": len(all_pages),
        }

        pages_out = []
        for page_data in all_pages:
            pn = page_data.get("page_number", 0)
            err = page_data.get("error")
            if err:
                pages_out.append({"page_number": pn, "error": err})
                continue

            # --- Text (classified blocks) ---
            td = page_data.get("text", {})
            text_list = td.get("classified_blocks", [])

            # --- Tables ---
            tables_list = []
            for tbl in page_data.get("tables", []):
                entry = {
                    "table_type": tbl.get("table_type", "general"),
                    "source": tbl.get("source"),
                    "bbox": tbl.get("bbox"),
                    "data": tbl.get("data"),
                    "markdown": tbl.get("markdown"),
                    "file": f"page_{pn}/{tbl['_saved_csv']}" if tbl.get("_saved_csv") else None,
                }
                tables_list.append(entry)

            # --- Images (no raw bytes) ---
            images_list = []
            for img in page_data.get("images", []):
                entry = {
                    "image_type": img.get("image_type", img.get("type", "unknown")),
                    "description": img.get("description", ""),
                    "width": img.get("width"),
                    "height": img.get("height"),
                    "bbox": img.get("bbox"),
                    "ocr_text": img.get("ocr_text"),
                    "file": f"page_{pn}/{img['_saved_file']}" if img.get("_saved_file") else None,
                }
                images_list.append(entry)

            # --- Graphs (no raw bytes) ---
            graphs_list = []
            for g in page_data.get("graphs", []):
                entry = {
                    "graph_type": g.get("graph_type", "general_chart"),
                    "description": g.get("description", ""),
                    "width": g.get("width"),
                    "height": g.get("height"),
                    "bbox": g.get("bbox"),
                    "ocr_text": g.get("ocr_text"),
                    "is_vector_chart": g.get("is_vector_chart"),
                    "text_signals": g.get("text_signals"),
                    "file": f"page_{pn}/{g['_saved_file']}" if g.get("_saved_file") else None,
                }
                if g.get("risk_category"):
                    entry["risk_category"] = g["risk_category"]
                graphs_list.append(entry)

            pages_out.append({
                "page_number": pn,
                "text": text_list,
                "tables": tables_list,
                "images": images_list,
                "graphs": graphs_list,
            })

        combined = {"metadata": metadata, "pages": pages_out}

        json_path = output_path / "extracted_data.json"
        try:
            with open(json_path, "w", encoding="utf-8", newline="\n") as f:
                json.dump(combined, f, indent=2, ensure_ascii=False, default=str)
            logger.info("Combined JSON written to %s", json_path)
        except Exception as exc:
            logger.error("Failed to write combined JSON: %s", exc)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _open_pdfplumber(pdf_path):
        try:
            return pdfplumber.open(pdf_path)
        except Exception as exc:
            logger.warning("pdfplumber could not open PDF: %s – continuing without it", exc)
            return None


# ============================================================================
# Batch processing with resume support
# ============================================================================

def process_directory(
    input_dir,
    output_base="output",
    fast_mode=False,
    progress_file="progress.json",
    config=None,
):
    """
    Iterate over all PDFs in *input_dir*, skip already-processed ones,
    and write results under *output_base/<pdf_stem>/*.
    """
    if config is None:
        config = ExtractionConfig(fast_mode=fast_mode)

    parser = PDFParser(config)
    progress = load_progress(progress_file)

    input_dir = Path(input_dir)
    output_base = Path(output_base)
    output_base.mkdir(parents=True, exist_ok=True)

    if progress.get("current"):
        logger.warning("Interrupted PDF from previous run: %s – will be retried.", progress["current"])

    pdf_files = sorted(input_dir.glob("*.pdf"))
    total = len(pdf_files)
    processed = skipped = 0

    logger.info("Found %d PDF(s) in %s", total, input_dir)

    try:
        for pdf_path in pdf_files:
            pdf_name = pdf_path.stem

            if is_pdf_processed(pdf_name, progress):
                logger.info("Skipping (already processed): %s", pdf_path.name)
                skipped += 1
                continue

            out_dir = output_base / pdf_name
            if out_dir.exists() and any(out_dir.iterdir()):
                logger.info("Skipping (output exists): %s", pdf_path.name)
                if not is_pdf_processed(pdf_name, progress):
                    progress.setdefault("processed_pdfs", []).append(pdf_name)
                skipped += 1
                continue

            logger.info("Extracting: %s", pdf_path.name)
            set_current_pdf(pdf_name, progress, progress_file)

            try:
                result = parser.parse(str(pdf_path), str(out_dir))
                clear_current_pdf(progress, progress_file)
                progress.setdefault("processed_pdfs", []).append(pdf_name)
                save_progress(progress, progress_file)
                processed += 1
                logger.info(
                    "Done: %s (%d pages)", pdf_path.name,
                    result["stats"]["total_pages"],
                )
            except KeyboardInterrupt:
                logger.warning("Interrupted – saving progress.")
                save_progress(progress, progress_file)
                raise
            except Exception as exc:
                logger.error("Error extracting %s: %s", pdf_path.name, exc)
                clear_current_pdf(progress, progress_file)
                progress.setdefault("processed_pdfs", []).append(pdf_name)
                save_progress(progress, progress_file)

    except KeyboardInterrupt:
        logger.warning("Stopped by user. Progress saved.")
    finally:
        save_progress(progress, progress_file)
        logger.info(
            "Summary: %d total, %d processed, %d skipped", total, processed, skipped
        )


# ============================================================================
# CLI
# ============================================================================

def main():
    ap = argparse.ArgumentParser(
        description="Modular PDF parser – extracts text, tables, images, and graphs."
    )
    ap.add_argument(
        "--input", "-i", required=True,
        help="Path to a single PDF file or a directory of PDFs.",
    )
    ap.add_argument(
        "--output", "-o", default="output",
        help="Output directory (default: output).",
    )
    ap.add_argument(
        "--fast", action="store_true",
        help="Enable fast mode (reduced accuracy, higher speed).",
    )
    ap.add_argument(
        "--resume", action="store_true",
        help="Resume from progress.json (skip already-processed PDFs).",
    )
    ap.add_argument(
        "--progress-file", default="progress.json",
        help="Path to the progress JSON file (default: progress.json).",
    )
    ap.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level.",
    )
    ap.add_argument(
        "--log-file", default=None,
        help="Optional log file path.",
    )
    args = ap.parse_args()

    # Setup
    setup_logging(level=getattr(logging, args.log_level), log_file=args.log_file)
    configure_tesseract()

    config = ExtractionConfig(fast_mode=args.fast)
    input_path = Path(args.input)

    if input_path.is_file() and input_path.suffix.lower() == ".pdf":
        # Single PDF
        parser = PDFParser(config)
        out_dir = Path(args.output) / input_path.stem
        result = parser.parse(str(input_path), str(out_dir))
        s = result["stats"]
        logger.info(
            "Done: %d pages, text=%d, tables=%d, images=%d, graphs=%d, failed=%d",
            s["total_pages"],
            s["pages_with_text"],
            s["pages_with_tables"],
            s["pages_with_images"],
            s["pages_with_graphs"],
            s["failed_pages"],
        )
    elif input_path.is_dir():
        # Directory of PDFs
        process_directory(
            input_dir=str(input_path),
            output_base=args.output,
            config=config,
            progress_file=args.progress_file,
        )
    else:
        logger.error("Input must be a PDF file or a directory: %s", args.input)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
