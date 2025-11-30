#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional, NamedTuple

from PIL import Image

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    TesseractCliOcrOptions,
)
from docling_core.types.doc import DocItemLabel, BoundingBox

# --------------------------------------------------------------------
# Config
# --------------------------------------------------------------------

# Maximum number of "columns" per output page
MAX_COLUMNS_PER_PAGE = 3

# Spacing and margins for composite pages
INNER_COLUMN_SPACING = 10       # space between segments, in pixels
OUTER_MARGIN_X = 20             # left/right margin so content doesn't touch edges
OUTER_MARGIN_Y = 20             # top/bottom margin so content doesn't touch edges


class ColumnSegment(NamedTuple):
    """
    width: number of magazine columns this crop represents (1, 2, or 3)
    image: cropped PIL image
    """
    width: int
    image: Image.Image


# --------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# --------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------

def load_labels_for_pdf(pdf_path: Path) -> Dict[Any, Any]:
    """
    Load <<title>>_labels.json from the same directory as the PDF.
    Example: "A caste a culture a market - I - Nov 22, 1958.pdf"
    ->       "A caste a culture a market - I - Nov 22, 1958_labels.json"
    """
    labels_path = pdf_path.with_name(pdf_path.stem + "_labels.json")
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels JSON not found: {labels_path}")

    with labels_path.open("r", encoding="utf-8") as f:
        labels_dict = json.load(f)

    logger.info("Loaded labels for %d pages from JSON", len(labels_dict))
    return labels_dict


def build_docling_converter() -> DocumentConverter:
    """
    Build a Docling converter with OCR and page images enabled.
    """
    pipeline_options = PdfPipelineOptions()
    pipeline_options.images_scale = 2.0
    pipeline_options.generate_page_images = True
    pipeline_options.do_ocr = True
    pipeline_options.ocr_options = TesseractCliOcrOptions(
        force_full_page_ocr=True,
        lang=["eng"],
    )

    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
    )
    return converter


def infer_label_page_number(page_index: int, labels_dict: Dict[Any, Any]) -> int:
    """
    Docling pages and labels JSON sometimes have an off-by-one.
    We try to align them:

      - If page_index exists in labels, use that.
      - Else if page_index+1 exists in labels, use that.
      - Else fall back to page_index+1 for logging (human PDF-style).
    """
    if str(page_index) in labels_dict or page_index in labels_dict:
        return page_index
    if str(page_index + 1) in labels_dict or (page_index + 1) in labels_dict:
        return page_index + 1
    # fallback – just show as "page_index + 1" in logs
    return page_index + 1


def bbox_to_image_xyxy(
    bbox: BoundingBox,
    page_size,
    page_image: Image.Image,
) -> Tuple[int, int, int, int]:
    """
    Convert a Docling BoundingBox (l, b, r, t) in PDF coordinates
    with origin at BOTTOM-LEFT into pixel coordinates in the page image
    with origin at TOP-LEFT.
    """
    scale_x = page_image.width / float(page_size.width)
    scale_y = page_image.height / float(page_size.height)

    x1 = int(round(bbox.l * scale_x))
    x2 = int(round(bbox.r * scale_x))

    y_top_pdf = page_size.height - bbox.t
    y_bottom_pdf = page_size.height - bbox.b

    y1 = int(round(y_top_pdf * scale_y))
    y2 = int(round(y_bottom_pdf * scale_y))

    return x1, y1, x2, y2


def classify_page_columns(page_no: int, labels_dict: Dict[Any, Any]) -> Tuple[str, Optional[List[int]]]:
    """
    Returns a tuple: (classification, labels_list_or_None)
    classification ∈ {'all_text', 'all_ads', 'mixed', 'unlabeled'}

    Convention:
      0 = text
      1 = ad
    """
    raw = labels_dict.get(page_no)
    if raw is None:
        raw = labels_dict.get(str(page_no))

    if raw is None:
        logger.info("Page %d: no labels found in JSON -> classification 'unlabeled'", page_no)
        return "unlabeled", None

    logger.info("Page %d: column labels from JSON = %r", page_no, raw)

    try:
        vals = [int(v) for v in raw]
    except Exception:
        logger.warning("Page %d: could not parse labels %r -> classification 'unlabeled'", page_no, raw)
        return "unlabeled", None

    if all(v == 0 for v in vals):
        logger.info("Page %d: [0,0,0] -> classification 'all_text' (all TEXT)", page_no)
        return "all_text", vals

    if all(v == 1 for v in vals):
        logger.info("Page %d: [1,1,1] -> classification 'all_ads' (all ADS)", page_no)
        return "all_ads", vals

    logger.info("Page %d: mixed text/ads -> classification 'mixed'", page_no)
    return "mixed", vals


def collect_text_boxes(doc) -> Dict[int, List[BoundingBox]]:
    """
    Walk the Docling document and collect text-like bounding boxes per page.
    Keys are Docling page indices (same as doc.pages keys).
    """
    text_boxes_by_page: Dict[int, List[BoundingBox]] = defaultdict(list)

    for element, _level in doc.iterate_items():
        label = getattr(element, "label", None)
        if label not in (
            DocItemLabel.TEXT,
            DocItemLabel.PARAGRAPH,
            DocItemLabel.TITLE,
            DocItemLabel.SECTION_HEADER,
            DocItemLabel.PICTURE,
        ):
            continue

        provs = getattr(element, "prov", None)
        if not provs:
            continue

        for prov in provs:
            bbox = getattr(prov, "bbox", None)
            page_no = getattr(prov, "page_no", None)
            if bbox is None or page_no is None:
                continue
            text_boxes_by_page[page_no].append(bbox)

    logger.info("Collected text boxes for %d pages", len(text_boxes_by_page))
    return text_boxes_by_page


def compute_column_bboxes_for_page(
    page_no_for_labels: int,
    labels_list: List[int],
    page_size,
    text_boxes: List[BoundingBox],
) -> List[Tuple[int, int, BoundingBox]]:
    """
    Hybrid algorithm:

    1. First, tight per-column detection using the original center-line method.
    2. Then merge adjacent text columns (by index).

    Returns a list of (run_start_index, run_width_in_columns, BoundingBox),
    where:
      - If run_width == 1: bbox is the tight column bbox.
      - If run_width >= 2: bbox spans the full theoretical width of those
        columns (so we include the gutter and any doodles between them),
        but vertical bounds come from actual boxes.
    """
    if not labels_list:
        return []

    page_w = float(page_size.width)
    ncols = len(labels_list)
    col_width = page_w / ncols

    # Step 1: tight per-column bounding boxes via center line
    per_col_bbox: Dict[int, BoundingBox] = {}

    for col_idx, val in enumerate(labels_list):
        if int(val) != 0:  # only text columns
            continue

        col_left = col_idx * col_width
        col_right = (col_idx + 1) * col_width
        x_line = 0.5 * (col_left + col_right)

        col_boxes: List[BoundingBox] = []
        for b in text_boxes:
            if b.l <= x_line <= b.r:
                col_boxes.append(b)

        if not col_boxes:
            logger.warning(
                "Page %d col %d: no text boxes intersect center line x=%.2f; skipping this column",
                page_no_for_labels,
                col_idx + 1,
                x_line,
            )
            continue

        min_l = min(b.l for b in col_boxes)
        max_r = max(b.r for b in col_boxes)
        min_b = min(b.b for b in col_boxes)
        max_t = max(b.t for b in col_boxes)

        tight = BoundingBox(l=min_l, b=min_b, r=max_r, t=max_t)
        logger.info(
            "Page %d col %d: tight bbox (l=%.1f, b=%.1f, r=%.1f, t=%.1f)",
            page_no_for_labels,
            col_idx + 1,
            min_l, min_b, max_r, max_t,
        )
        per_col_bbox[col_idx] = tight

    if not per_col_bbox:
        return []

    # Step 2: merge adjacent columns into runs
    runs: List[Tuple[int, int]] = []
    start = None

    for idx in range(ncols):
        if int(labels_list[idx]) == 0 and idx in per_col_bbox:
            if start is None:
                start = idx
        else:
            if start is not None:
                runs.append((start, idx - 1))
                start = None
    if start is not None:
        runs.append((start, ncols - 1))

    col_bboxes: List[Tuple[int, int, BoundingBox]] = []

    for run_start, run_end in runs:
        bboxes = [per_col_bbox[i] for i in range(run_start, run_end + 1) if i in per_col_bbox]
        if not bboxes:
            continue

        min_b = min(b.b for b in bboxes)
        max_t = max(b.t for b in bboxes)
        run_width = run_end - run_start + 1

        if run_width == 1:
            # Single column: keep tight horizontal bounds
            only = bboxes[0]
            l = only.l
            r = only.r
        else:
            # Multi-column: span theoretical column boundaries
            l = run_start * col_width
            r = (run_end + 1) * col_width

        union = BoundingBox(l=l, b=min_b, r=r, t=max_t)
        logger.info(
            "Page %d run %d-%d (width=%d): merged bbox (l=%.1f, b=%.1f, r=%.1f, t=%.1f)",
            page_no_for_labels,
            run_start + 1,
            run_end + 1,
            run_width,
            union.l, union.b, union.r, union.t,
        )
        col_bboxes.append((run_start, run_width, union))

    return col_bboxes


def layout_segments_on_page(
    batch: List[ColumnSegment],
    page_w: int,
    page_h: int,
) -> Image.Image:
    """
    Given a list of ColumnSegment objects whose total width_in_columns <= 3,
    lay them out left-to-right on a blank page of size (page_w, page_h),
    respecting margins and spacing and scaling them to a common height.
    """
    content_w = page_w - 2 * OUTER_MARGIN_X
    content_h = page_h - 2 * OUTER_MARGIN_Y

    # First-pass common height
    max_h = max(seg.image.height for seg in batch)
    target_height = min(max_h, content_h)

    # First-pass scaling by height
    first_sizes = []
    for seg in batch:
        im = seg.image
        scale1 = target_height / float(im.height)
        new_w1 = max(1, int(round(im.width * scale1)))
        first_sizes.append((new_w1, target_height))

    total_w1 = sum(w for w, _ in first_sizes) + INNER_COLUMN_SPACING * (len(first_sizes) - 1)

    # If too wide, scale everything down uniformly
    if total_w1 > content_w:
        factor = content_w / float(total_w1)
    else:
        factor = 1.0

    final_sizes = []
    for (w1, h1) in first_sizes:
        w2 = max(1, int(round(w1 * factor)))
        h2 = max(1, int(round(h1 * factor)))
        final_sizes.append((w2, h2))

    resized_batch: List[Image.Image] = []
    for seg, (fw, fh) in zip(batch, final_sizes):
        resized_batch.append(seg.image.resize((fw, fh), Image.LANCZOS))

    composite = Image.new("RGB", (page_w, page_h), "white")

    used_w = sum(im.width for im in resized_batch) + INNER_COLUMN_SPACING * (len(resized_batch) - 1)
    start_x = OUTER_MARGIN_X + max(0, (content_w - used_w) // 2)

    max_batch_h = max(im.height for im in resized_batch)
    start_y = OUTER_MARGIN_Y + max(0, (content_h - max_batch_h) // 2)

    x = start_x
    for im in resized_batch:
        y = start_y + (max_batch_h - im.height) // 2
        composite.paste(im, (x, y))
        x += im.width + INNER_COLUMN_SPACING

    return composite


def make_composite_pages_from_segments(
    segments: List[ColumnSegment],
    template_page_size: Optional[Tuple[int, int]],
) -> List[Image.Image]:
    """
    Pack column segments (with widths) into composite pages, in order:

      - At most MAX_COLUMNS_PER_PAGE "columns" worth of width per page.
      - Never reorders segments.
      - Width of 2-column segments is treated as 2 when deciding capacity.
    """
    if not segments:
        return []

    if template_page_size is None:
        max_w = max(seg.image.width for seg in segments)
        max_h = max(seg.image.height for seg in segments)
        template_page_size = (max_w * 3, max_h * 2)
        logger.warning(
            "No template page size found; using fallback size %dx%d",
            template_page_size[0],
            template_page_size[1],
        )

    page_w, page_h = template_page_size
    composite_pages: List[Image.Image] = []

    current_batch: List[ColumnSegment] = []
    used_cols = 0

    for seg in segments:
        width = seg.width
        if width > MAX_COLUMNS_PER_PAGE:
            # Shouldn't really happen for 3-column layout, but be defensive.
            # Flush current, then give this segment its own page.
            if current_batch:
                composite_pages.append(
                    layout_segments_on_page(current_batch, page_w, page_h)
                )
                current_batch = []
                used_cols = 0
            composite_pages.append(
                layout_segments_on_page([seg], page_w, page_h)
            )
            continue

        if used_cols + width > MAX_COLUMNS_PER_PAGE:
            # Finish current page and start a new one
            if current_batch:
                composite_pages.append(
                    layout_segments_on_page(current_batch, page_w, page_h)
                )
            current_batch = [seg]
            used_cols = width
        else:
            current_batch.append(seg)
            used_cols += width

    if current_batch:
        composite_pages.append(
            layout_segments_on_page(current_batch, page_w, page_h)
        )

    logger.info(
        "Created %d composite page(s) from %d column segment(s)",
        len(composite_pages),
        len(segments),
    )
    return composite_pages


def flush_segments(
    pending_segments: List[ColumnSegment],
    output_pages: List[Image.Image],
    template_page_size: Optional[Tuple[int, int]],
) -> None:
    """
    Turn any accumulated column segments into composite pages and append
    them to output_pages, preserving order. Clears pending_segments.
    """
    if not pending_segments:
        return
    composite_pages = make_composite_pages_from_segments(
        pending_segments,
        template_page_size,
    )
    output_pages.extend(composite_pages)
    pending_segments.clear()


# --------------------------------------------------------------------
# Core logic
# --------------------------------------------------------------------

def condense_article(pdf_path: Path, output_dir: Path) -> None:
    """
    Given an input PDF:
      - Always keeps the *first Docling page* as-is.
      - Uses <<title>>_labels.json to decide:
          [0,0,0]  -> copy entire page as-is.
          [1,1,1]  -> skip page (acts as a boundary for column packing).
          mixed    -> extract column segments (with width 1 or 2).
      - Packs column segments into composite pages:
          * preserves original page order,
          * at most 3 columns of width per output page.
      - Writes <stem>_article_only.pdf into output_dir.
    """
    logger.info("Input PDF: %s", pdf_path)

    labels_dict = load_labels_for_pdf(pdf_path)

    converter = build_docling_converter()
    logger.info("Running Docling (with OCR) on %s", pdf_path.name)
    conv_result = converter.convert(str(pdf_path))
    dl_doc = conv_result.document

    logger.info("Docling document has %d pages", len(dl_doc.pages))

    text_boxes_by_page = collect_text_boxes(dl_doc)

    output_pages: List[Image.Image] = []      # final output pages
    column_segments: List[ColumnSegment] = [] # pending column segments

    sorted_page_indices = sorted(dl_doc.pages.keys())

    # Capture the size of original "page 2" here (second Docling page)
    template_page_size: Optional[Tuple[int, int]] = None

    for i, page_index in enumerate(sorted_page_indices):
        dl_page = dl_doc.pages[page_index]
        page_no_for_labels = infer_label_page_number(page_index, labels_dict)

        logger.info("---------- Page %d (Docling index %d) ----------", page_no_for_labels, page_index)

        if not hasattr(dl_page, "image") or dl_page.image is None:
            logger.warning("Page %d: Docling page has no image; skipping.", page_no_for_labels)
            continue

        base_img = dl_page.image.pil_image.convert("RGB")
        page_size = dl_page.size

        # Capture template dimensions from second Docling page
        if i == 1 and template_page_size is None:
            template_page_size = (base_img.width, base_img.height)
            logger.info(
                "Using Docling page index %d as template page size: %dx%d",
                page_index,
                template_page_size[0],
                template_page_size[1],
            )

        # First page: always include as-is, before any composites
        if i == 0:
            logger.info("Page %d: FIRST Docling page -> included as-is.", page_no_for_labels)
            output_pages.append(base_img)
            continue

        classification, labels_list = classify_page_columns(page_no_for_labels, labels_dict)

        if classification == "all_text":
            # Before outputting a full page, flush any pending column segments
            flush_segments(column_segments, output_pages, template_page_size)
            logger.info("Page %d: all TEXT -> adding full page to output.", page_no_for_labels)
            output_pages.append(base_img)
            continue

        if classification == "all_ads":
            # Ads are skipped and do NOT act as a boundary.
            # We keep accumulating column segments across ad-only pages.
            logger.info("Page %d: all ADS -> skipping page (no boundary).", page_no_for_labels)
            continue
        
        # 'mixed' or 'unlabeled' -> Docling column cropping
        logger.info(
            "Page %d: classification '%s' -> using Docling column cropping.",
            page_no_for_labels,
            classification,
        )

        text_boxes = text_boxes_by_page.get(page_index, [])
        if not text_boxes:
            logger.warning(
                "Page %d: no text boxes recorded for this page; skipping.",
                page_no_for_labels,
            )
            continue

        if labels_list is None:
            labels_list = [0, 0, 0]
            logger.info(
                "Page %d: 'unlabeled' but assuming 3 text columns [0,0,0] for Docling cropping.",
                page_no_for_labels,
            )

        col_runs = compute_column_bboxes_for_page(
            page_no_for_labels,
            labels_list,
            page_size,
            text_boxes,
        )

        if not col_runs:
            logger.warning("Page %d: no column runs found; skipping page.", page_no_for_labels)
            continue

        for run_start, run_width, bbox in col_runs:
            x1, y1, x2, y2 = bbox_to_image_xyxy(bbox, page_size, base_img)

            x1 = max(0, min(x1, base_img.width))
            x2 = max(0, min(x2, base_img.width))
            y1 = max(0, min(y1, base_img.height))
            y2 = max(0, min(y2, base_img.height))

            if x2 <= x1 or y2 <= y1:
                logger.warning(
                    "Page %d run starting at col %d: skipping degenerate crop box (%d, %d, %d, %d).",
                    page_no_for_labels,
                    run_start + 1,
                    x1, y1, x2, y2,
                )
                continue

            crop = base_img.crop((x1, y1, x2, y2))
            if crop.width <= 1 or crop.height <= 1:
                logger.warning(
                    "Page %d run starting at col %d: skipping tiny crop (%dx%d).",
                    page_no_for_labels,
                    run_start + 1,
                    crop.width,
                    crop.height,
                )
                continue

            logger.info(
                "Page %d run starting at col %d (width=%d): crop (%d, %d, %d, %d) -> size %dx%d.",
                page_no_for_labels,
                run_start + 1,
                run_width,
                x1, y1, x2, y2,
                crop.width,
                crop.height,
            )
            column_segments.append(ColumnSegment(width=run_width, image=crop))

    # Flush any remaining column segments at the end
    flush_segments(column_segments, output_pages, template_page_size)

    if not output_pages:
        raise RuntimeError("No output pages produced; nothing to save.")

    filtered = [im for im in output_pages if im.width > 1 and im.height > 1]
    if not filtered:
        raise RuntimeError("All output pages are degenerate; nothing valid to save.")

    # NOTE: now write into output_dir instead of same dir as pdf
    out_path = output_dir / (pdf_path.stem + "_article_only.pdf")
    logger.info("Writing article-only PDF to %s", out_path)

    rgb_pages = [im.convert("RGB") for im in filtered]

    if len(rgb_pages) == 1:
        rgb_pages[0].save(out_path, "PDF")
    else:
        rgb_pages[0].save(
            out_path,
            "PDF",
            save_all=True,
            append_images=rgb_pages[1:],
        )

    logger.info(
        "Wrote article-only PDF with %d page(s) to %s",
        len(rgb_pages),
        out_path,
    )

# --------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Condense all magazine PDFs in ./inference into article-only PDFs, "
            "using labels + Docling, and write results into ./output."
        )
    )
    # Keep a legacy positional argument so `python script.py foo.pdf` still works.
    # We just ignore it now.
    
    parser.add_argument(
        "legacy_pdf_path",
        nargs="?",
        help="(ignored) legacy single-PDF argument; script now scans ./inference",
    )
    args = parser.parse_args()
    # args.legacy_pdf_path is intentionally unused

    inference_dir = Path("inference").resolve()
    output_dir = Path("output").resolve()

    logger.info("Inference directory: %s", inference_dir)
    logger.info("Output directory   : %s", output_dir)

    if not inference_dir.is_dir():
        raise SystemExit(f"Input directory does not exist: {inference_dir}")

    if not output_dir.is_dir():
        raise SystemExit(f"Output directory does not exist: {output_dir}")

    pdf_files = sorted(inference_dir.glob("*.pdf"))
    logger.info("Found %d PDF file(s) in %s", len(pdf_files), inference_dir)

    if not pdf_files:
        logger.warning("No PDF files found in %s; nothing to do.", inference_dir)
        return

    processed_count = 0
    skipped_no_labels = 0
    failed_count = 0

    for pdf_path in pdf_files:
        labels_path = pdf_path.with_name(pdf_path.stem + "_labels.json")
        if not labels_path.exists():
            logger.warning(
                "Skipping %s: matching labels file not found (%s).",
                pdf_path.name,
                labels_path.name,
            )
            skipped_no_labels += 1
            continue

        try:
            logger.info("Processing %s ...", pdf_path.name)
            condense_article(pdf_path, output_dir)
            processed_count += 1
        except Exception as e:
            failed_count += 1
            logger.exception("Error processing %s: %s", pdf_path.name, e)

    logger.info(
        "Done. Processed: %d, skipped (no labels): %d, failed: %d",
        processed_count,
        skipped_no_labels,
        failed_count,
    )
    
if __name__ == "__main__":
    print(">>> script is starting main()")  # <-- simple sanity check
    main()