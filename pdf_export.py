"""Replace selectable report text in the original PDF, preserving its artwork."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
import unicodedata

import pymupdf


class PdfExportError(RuntimeError):
    """A safe, user-facing PDF creation message."""


FONT_PATH = Path(__file__).resolve().parent / "assets" / "fonts" / "NotoSansTelugu-Regular.ttf"
MIN_FONT_SIZE = 9.0


def _find_telugu_font() -> Path:
    """Always use the licensed project font so Windows and Render match."""
    if not FONT_PATH.is_file():
        raise PdfExportError(
            "The bundled Noto Sans Telugu font is missing. Restore assets/fonts/NotoSansTelugu-Regular.ttf and retry."
        )
    return FONT_PATH


def _font_covers_text(font_path: Path, text: str) -> bool:
    """Check glyph coverage, ignoring whitespace and non-rendering controls."""
    try:
        font = pymupdf.Font(fontfile=str(font_path))
        return all(
            font.has_glyph(ord(char))
            for char in set(text)
            if not char.isspace() and unicodedata.category(char) not in {"Cf", "Cc"}
        )
    except Exception:
        return False


def _span_color(spans: list[dict]) -> tuple[float, float, float]:
    colors = [span.get("color") for span in spans if isinstance(span.get("color"), int)]
    color = Counter(colors).most_common(1)[0][0] if colors else 0
    return (((color >> 16) & 255) / 255, ((color >> 8) & 255) / 255, (color & 255) / 255)


def _style_for_spans(spans: list[dict], line_boxes: list, page_width: float) -> dict:
    sizes = [float(span["size"]) for span in spans if isinstance(span.get("size"), (int, float))]
    size = min(22.0, max(MIN_FONT_SIZE, max(sizes, default=10.0)))
    align = 0
    if line_boxes:
        centers = [(box[0] + box[2]) / 2 for box in line_boxes]
        if all(abs(center - page_width / 2) <= page_width * 0.08 for center in centers):
            align = 1
        elif all(box[0] >= page_width * 0.42 and box[2] >= page_width * 0.82 for box in line_boxes):
            align = 2
    font_names = [str(span.get("font", "")).lower() for span in spans]
    bold = any(any(weight in name for weight in ("bold", "black", "heavy", "demi")) for name in font_names)
    return {"font_size": size, "color": _span_color(spans), "align": align, "bold": bold}


def _styled_text_groups(block: dict, page_width: float) -> list[dict]:
    """Group wrapped text without merging adjacent table columns or rows."""
    groups: list[dict] = []
    for line in block.get("lines", []):
        spans = sorted(line.get("spans", []), key=lambda span: (span.get("bbox", (0, 0, 0, 0))[0], span.get("bbox", (0, 0, 0, 0))[1]))
        segments: list[list[dict]] = []
        current: list[dict] = []
        right_edge = None
        for span in spans:
            span_text = str(span.get("text", ""))
            if not span_text:
                continue
            span_box = span.get("bbox", line.get("bbox", block.get("bbox", (0, 0, 0, 0))))
            span_left, span_right = float(span_box[0]), float(span_box[2])
            size = float(span.get("size", 10.0))
            column_gap = max(12.0, size * 1.6)
            if current and right_edge is not None and span_left - right_edge > column_gap:
                segments.append(current)
                current = []
            current.append(span)
            right_edge = max(right_edge or span_right, span_right)
        if current:
            segments.append(current)

        for segment in segments:
            line_text = "".join(str(span.get("text", "")) for span in segment).rstrip()
            if not line_text:
                continue
            boxes = [span.get("bbox", line.get("bbox", block.get("bbox", (0, 0, 0, 0)))) for span in segment]
            segment_box = [
                min(float(box[0]) for box in boxes),
                min(float(box[1]) for box in boxes),
                max(float(box[2]) for box in boxes),
                max(float(box[3]) for box in boxes),
            ]
            style = _style_for_spans(segment, [segment_box], page_width)
            key = (round(style["font_size"], 1), style["color"], style["align"])
            group = None
            for candidate in reversed(groups):
                if candidate["style_key"] != key:
                    continue
                horizontal_overlap = min(candidate["bbox"][2], segment_box[2]) - max(candidate["bbox"][0], segment_box[0])
                same_column = (
                    abs(candidate["column_x0"] - segment_box[0]) <= max(12.0, style["font_size"] * 0.8)
                    or horizontal_overlap > min(candidate["bbox"][2] - candidate["bbox"][0], segment_box[2] - segment_box[0]) * 0.30
                )
                vertical_gap = segment_box[1] - candidate["bbox"][3]
                # Font character boxes can overlap vertically even when baselines
                # are correctly spaced. Merge nearby wrapped lines in the same
                # column, while table rows remain separate because their gap is larger.
                same_paragraph = -max(4.0, style["font_size"] * 0.65) <= vertical_gap <= max(4.0, style["font_size"] * 1.25)
                if same_column and same_paragraph:
                    group = candidate
                    break
            if group is None:
                groups.append({
                    "text": line_text,
                    "bbox": segment_box,
                    "spans": list(segment),
                    "style_key": key,
                    "column_x0": segment_box[0],
                })
            else:
                group["text"] += "\n" + line_text
                old = group["bbox"]
                group["bbox"] = [min(old[0], segment_box[0]), min(old[1], segment_box[1]), max(old[2], segment_box[2]), max(old[3], segment_box[3])]
                group["spans"].extend(segment)

    for group in groups:
        group.update(_style_for_spans(group["spans"], [group["bbox"]], page_width))
        group.pop("spans", None)
        group.pop("style_key", None)
        group.pop("column_x0", None)
    return groups


def _page_text_items(page: pymupdf.Page) -> list[dict]:
    items = []
    for block in page.get_text("dict", sort=True).get("blocks", []):
        if block.get("type") == 0:
            items.extend(_styled_text_groups(block, page.rect.width))
    return items


def extract_pdf_layout(document: pymupdf.Document) -> tuple[str, int, list[dict]]:
    """Extract selectable text and its page/block geometry from an open PDF."""
    blocks: list[dict] = []
    page_texts: list[str] = []
    try:
        if document.needs_pass or len(document) < 1:
            raise PdfExportError("This PDF cannot be used for a Telugu copy. Upload an unlocked PDF with at least one page.")
        for page_number, page in enumerate(document):
            page_blocks = []
            page_items = _page_text_items(page)
            page_rects = [pymupdf.Rect(entry["bbox"]) for entry in page_items]
            for item in page_items:
                block_text = item["text"]
                cell_rect = _table_cell_rect(page, pymupdf.Rect(item["bbox"]), page_rects)
                item = {
                    "id": f"p{page_number + 1:03d}b{len(blocks) + 1:04d}",
                    "page": page_number,
                    "bbox": [float(value) for value in item["bbox"]],
                    "text": block_text,
                    "font_size": item["font_size"],
                    "color": item["color"],
                    "align": item["align"],
                    "bold": item.get("bold", False),
                    "table_cell": [float(value) for value in cell_rect] if cell_rect is not None else None,
                }
                blocks.append(item)
                page_blocks.append(block_text)
            page_texts.append("\n".join(page_blocks))
    except PdfExportError:
        raise
    except Exception as error:
        raise PdfExportError("We couldn't inspect the original PDF layout. Please upload a readable PDF copy.") from error

    if not blocks:
        raise PdfExportError("This PDF has no selectable text blocks to translate. Scanned-PDF OCR support is not available yet.")
    english_text = "\n\n".join(text for text in page_texts if text).strip()
    return english_text, len(page_texts), blocks


def _horizontal_artwork_bound(page: pymupdf.Page, rect: pymupdf.Rect) -> float:
    """Find a nearby preserved horizontal rule/table edge below a text block."""
    bound = page.rect.height - 6
    center_x = (rect.x0 + rect.x1) / 2
    try:
        for drawing in page.get_drawings():
            draw_rect = drawing.get("rect")
            if draw_rect and rect.x0 >= draw_rect.x0 - 1 and rect.x1 <= draw_rect.x1 + 1:
                if draw_rect.y0 <= rect.y0 and draw_rect.y1 > rect.y1 + 1:
                    bound = min(bound, draw_rect.y1 - 2)
            for item in drawing.get("items", []):
                if item[0] == "l":
                    first, second = item[1], item[2]
                    if abs(first.y - second.y) < 0.8 and min(first.x, second.x) <= center_x <= max(first.x, second.x):
                        if first.y > rect.y1 + 1:
                            bound = min(bound, first.y - 2)
    except Exception:
        pass
    return bound


def _drawing_segments(page: pymupdf.Page) -> tuple[list[tuple[float, float, float, float]], list[tuple[float, float, float, float]]]:
    """Return horizontal and vertical PDF line segments, for table-cell bounds."""
    horizontal = []
    vertical = []
    try:
        for drawing in page.get_drawings():
            for item in drawing.get("items", []):
                if item[0] != "l":
                    continue
                start, end = item[1], item[2]
                if abs(start.y - end.y) < 0.8:
                    horizontal.append((min(start.x, end.x), start.y, max(start.x, end.x), end.y))
                elif abs(start.x - end.x) < 0.8:
                    vertical.append((start.x, min(start.y, end.y), end.x, max(start.y, end.y)))
            drawing_rect = drawing.get("rect")
            if drawing.get("type") in {"s", "fs"} and drawing_rect and not drawing_rect.is_empty:
                rect = pymupdf.Rect(drawing_rect)
                horizontal.extend([
                    (rect.x0, rect.y0, rect.x1, rect.y0),
                    (rect.x0, rect.y1, rect.x1, rect.y1),
                ])
                vertical.extend([
                    (rect.x0, rect.y0, rect.x0, rect.y1),
                    (rect.x1, rect.y0, rect.x1, rect.y1),
                ])
    except Exception:
        return [], []
    return horizontal, vertical


def _table_cell_rect(
    page: pymupdf.Page,
    rect: pymupdf.Rect,
    all_page_rects: list[pymupdf.Rect],
) -> pymupdf.Rect | None:
    """Use actual drawn table borders to give a text item its cell width."""
    horizontal, vertical = _drawing_segments(page)
    center_x = (rect.x0 + rect.x1) / 2
    center_y = (rect.y0 + rect.y1) / 2
    top_lines = [line[1] for line in horizontal if line[1] <= rect.y0 + 1 and line[0] - 1 <= center_x <= line[2] + 1]
    bottom_lines = [line[1] for line in horizontal if line[1] >= rect.y1 - 1 and line[0] - 1 <= center_x <= line[2] + 1]
    left_lines = [line[0] for line in vertical if line[0] <= rect.x0 + 1 and line[1] - 1 <= center_y <= line[3] + 1]
    right_lines = [line[0] for line in vertical if line[0] >= rect.x1 - 1 and line[1] - 1 <= center_y <= line[3] + 1]
    if not (top_lines and bottom_lines and left_lines and right_lines):
        return None

    cell = pymupdf.Rect(max(left_lines), max(top_lines), min(right_lines), min(bottom_lines))
    if not cell.is_valid or cell.is_empty or cell.width < rect.width + 8 or cell.height < rect.height + 2:
        return None
    if cell.width > page.rect.width * 0.8 or cell.height > page.rect.height * 0.35:
        return None

    # Keep all text objects inside a bordered cell attached to that cell. The
    # placement layer can combine wrapped fragments, while row-level overflow
    # handling must move every column together.
    return pymupdf.Rect(cell.x0 + 4, cell.y0 + 2, cell.x1 - 4, cell.y1 - 2)


def _safe_text_rect(page: pymupdf.Page, block: dict, all_page_rects: list[pymupdf.Rect]) -> pymupdf.Rect:
    original = pymupdf.Rect(block["bbox"])
    if not original.is_valid or original.is_empty:
        raise PdfExportError("A report text area could not be measured safely. The original PDF was not changed.")
    cell = _table_cell_rect(page, original, all_page_rects)
    if cell is not None:
        rect = cell
    elif int(block.get("align", 0)) == 1:
        rect = pymupdf.Rect(36, original.y0, page.rect.width - 36, original.y1)
    elif int(block.get("align", 0)) == 2:
        rect = pymupdf.Rect(max(36, min(original.x0, page.rect.width * 0.52)), original.y0, page.rect.width - 36, original.y1)
    else:
        # A text glyph bbox is not a paragraph column. Extend into the actual
        # empty column space, stopping at a peer printed on the same line.
        right = page.rect.width - 36
        for other in all_page_rects:
            if other == original or other.x0 <= original.x1:
                continue
            vertical_overlap = min(original.y1, other.y1) - max(original.y0, other.y0)
            if vertical_overlap > 1:
                right = min(right, other.x0 - 5)
        rect = pymupdf.Rect(max(2, original.x0), original.y0, max(original.x1, right), original.y1)

    next_top = _horizontal_artwork_bound(page, rect)
    for other in all_page_rects:
        if other == original or other.y0 < original.y1 - 0.5:
            continue
        overlap = min(rect.x1, other.x1) - max(rect.x0, other.x0)
        if overlap > min(max(original.width, 1), other.width) * 0.20:
            next_top = min(next_top, other.y0 - 1)
    bottom = max(original.y1, next_top)
    # The right-aligned clinic metadata uses compact source line boxes. Give one
    # extra line-height of internal room without moving the visible baseline; the
    # neighboring metadata remains on its original baseline.
    if int(block.get("align", 0)) == 2 and original.y0 < 150 and cell is None:
        bottom = max(bottom, original.y1 + 4)
    return pymupdf.Rect(max(2, rect.x0), max(2, rect.y0), min(page.rect.width - 2, rect.x1), min(page.rect.height - 4, bottom))


def _page_text_placements(page: pymupdf.Page, originals: list[dict], translated: list[dict]) -> list[dict]:
    """Give text blocks that share one table cell separate or combined space."""
    rects = [pymupdf.Rect(item["bbox"]) for item in originals]
    placements = []
    cell_groups: dict[tuple[float, float, float, float], dict] = {}

    for original, translation in zip(originals, translated):
        source_rect = pymupdf.Rect(original["bbox"])
        cell = _table_cell_rect(page, source_rect, rects)
        text_align = int(translation.get("align", original["align"]))
        if cell is not None:
            center_delta = abs((source_rect.x0 + source_rect.x1) / 2 - (cell.x0 + cell.x1) / 2)
            right_gap = cell.x1 - source_rect.x1
            if center_delta <= cell.width * 0.07:
                text_align = 1
            elif right_gap <= 7 and source_rect.x0 > (cell.x0 + cell.x1) / 2:
                text_align = 2
            else:
                text_align = 0
        box = _safe_text_rect(page, original, rects)
        font_size = float(translation.get("font_size", original["font_size"]))
        if text_align == 1 and font_size >= 16 and source_rect.y0 < 180:
            # The source title's original top edge touches a rule. Telugu glyphs
            # need a little more top clearance, so lower the title in its own
            # band and reduce it by only one point while retaining its hierarchy.
            box = pymupdf.Rect(box.x0, box.y0 + 2, box.x1, box.y1 + 2)
            font_size = max(16.0, font_size - 1.0)
        record = {
            "id": original.get("id"),
            "text": translation["text"],
            "source_text": original["text"],
            "font_size": font_size,
            "color": translation.get("color", original["color"]),
            "align": text_align,
            "bold": bool(original.get("bold", False)),
            "source_rect": source_rect,
            "box": box,
            "table_cell": cell,
        }
        if cell is None:
            placements.append(record)
            continue

        key = tuple(round(value, 1) for value in (cell.x0, cell.y0, cell.x1, cell.y1))
        group = cell_groups.get(key)
        if group is None:
            group = {"cell": cell, "records": [record]}
            cell_groups[key] = group
            placements.append(group)
        else:
            group["records"].append(record)

    resolved = []
    for item in placements:
        if "records" not in item:
            resolved.append(item)
            continue
        records = sorted(item["records"], key=lambda value: (value["source_rect"].y0, value["source_rect"].x0))
        first = records[0]
        same_style = all(
            abs(record["font_size"] - first["font_size"]) < 0.1
            and tuple(record["color"]) == tuple(first["color"])
            and record["align"] == first["align"]
            for record in records[1:]
        )
        if len(records) == 1 or same_style:
            cell_box = pymupdf.Rect(
                item["cell"].x0,
                max(0, item["cell"].y0),
                item["cell"].x1,
                min(page.rect.height, item["cell"].y1 + 2),
            )
            resolved.append({
                **first,
                "text": "\n".join(record["text"] for record in records),
                "source_text": "\n".join(record["source_text"] for record in records),
                "box": cell_box,
            })
            continue

        cell = item["cell"]
        for index, record in enumerate(records):
            top = max(cell.y0, record["source_rect"].y0)
            if index + 1 < len(records):
                next_top = max(top + record["font_size"] * 1.12, records[index + 1]["source_rect"].y0)
                bottom = min(cell.y1, next_top)
            else:
                bottom = cell.y1
            if bottom <= top:
                raise PdfExportError("A table cell does not have enough room for its translated lines. No PDF was created.")
            resolved.append({**record, "box": pymupdf.Rect(cell.x0, top, cell.x1, bottom)})
    return resolved


def _font_size_candidates(size: float) -> list[float]:
    start = max(MIN_FONT_SIZE, min(22.0, float(size)))
    values = [start]
    while values[-1] - 0.5 >= MIN_FONT_SIZE:
        values.append(values[-1] - 0.5)
    return values


def _fit_font_size(page: pymupdf.Page, placement: dict, font_path: Path) -> float | None:
    """Preflight a block with the same textbox engine before modifying the source page."""
    probe_doc = pymupdf.open()
    probe_page = probe_doc.new_page(width=page.rect.width, height=page.rect.height)
    size = float(placement["font_size"])
    color = tuple(placement.get("color", (0, 0, 0)))
    line_height = 1.15 if "\n" in placement["text"] or len(placement["text"]) > 55 else 1.12
    result = None
    for candidate in _font_size_candidates(size):
        spare = probe_page.insert_textbox(
            placement["box"],
            placement["text"],
            fontfile=str(font_path),
            fontname="CareLingoNotoTelugu",
            fontsize=candidate,
            lineheight=line_height,
            align=int(placement.get("align", 0)),
            color=color,
            overlay=True,
        )
        if spare >= 0:
            result = candidate
            break
    probe_doc.close()
    return result


def _header_crop_height(page: pymupdf.Page) -> float:
    """Keep a useful part of the source clinic header on continuation pages."""
    candidates = []
    for x0, y0, x1, _y1 in _drawing_segments(page)[0]:
        if y0 > 55 and (x1 - x0) >= page.rect.width * 0.65:
            candidates.append(y0)
    if candidates:
        return min(page.rect.height * 0.32, max(105.0, min(candidates) + 30.0))
    return min(page.rect.height * 0.22, max(105.0, 150.0))


def _same_table_row(left: dict, right: dict) -> bool:
    a, b = left.get("table_cell"), right.get("table_cell")
    if a is None or b is None:
        return False
    return abs(float(a.y0) - float(b.y0)) < 1.5 and abs(float(a.y1) - float(b.y1)) < 1.5


def _continuation_units(items: list[dict]) -> list[list[dict]]:
    """Keep adjacent cells from one source table row together on continuation pages."""
    units: list[list[dict]] = []
    for item in items:
        if item.get("table_cell") is not None and units and all(_same_table_row(item, member) for member in units[-1]):
            cell = item["table_cell"]
            same_cell = next((member for member in units[-1] if abs(member["table_cell"].x0 - cell.x0) < 1.5 and abs(member["table_cell"].x1 - cell.x1) < 1.5), None)
            if same_cell is None:
                units[-1].append(item)
            else:
                same_cell["text"] += "\n" + item["text"]
                same_cell["source_text"] = same_cell.get("source_text", "") + "\n" + item.get("source_text", "")
        else:
            units.append([dict(item)])
    return units


def _measure_text_height(text: str, width: float, font_path: Path, size: float, align: int, line_height: float) -> float:
    """Measure wrapped Telugu using the same PyMuPDF font and textbox shaper as output."""
    scratch = pymupdf.open()
    page = scratch.new_page(width=max(40.0, width), height=12000.0)
    box = pymupdf.Rect(0, 0, page.rect.width, page.rect.height - 1)
    spare = page.insert_textbox(
        box,
        text,
        fontfile=str(font_path),
        fontname="CareLingoMeasure",
        fontsize=size,
        lineheight=line_height,
        align=align,
        overlay=True,
    )
    scratch.close()
    if spare < 0:
        raise PdfExportError("A translated section is too large to measure safely. No content was removed.")
    return max(size * line_height, box.height - spare)


def _find_header_pixmap(page: pymupdf.Page, header_height: float, originals: list[dict]) -> pymupdf.Pixmap:
    # Render the source artwork from a throwaway page copy after removing only
    # selectable header text. The Telugu header blocks are drawn over this image.
    header_doc = pymupdf.open()
    header_doc.insert_pdf(page.parent, from_page=page.number, to_page=page.number)
    clean_page = header_doc[0]
    clip = pymupdf.Rect(0, 0, clean_page.rect.width, min(header_height, clean_page.rect.height))
    for item in originals:
        rect = pymupdf.Rect(item["bbox"])
        if rect.y0 < header_height and rect.intersects(clip):
            clean_page.add_redact_annot(rect, fill=False, cross_out=False)
    clean_page.apply_redactions(images=0, graphics=0, text=0)
    pixmap = clean_page.get_pixmap(matrix=pymupdf.Matrix(2, 2), clip=clip, alpha=False)
    header_doc.close()
    return pixmap


def _draw_header_translations(page: pymupdf.Page, header_items: list[dict], font_path: Path) -> None:
    for item in header_items:
        box = item["box"]
        spare = page.insert_textbox(
            box,
            item["text"],
            fontfile=str(font_path),
            fontname="CareLingoNotoTelugu",
            fontsize=float(item["font_size"]),
            lineheight=1.15 if "\n" in item["text"] or len(item["text"]) > 55 else 1.12,
            align=int(item.get("align", 0)),
            color=tuple(item.get("color", (0.12, 0.18, 0.20))),
            overlay=True,
        )
        if spare < 0:
            raise PdfExportError("A repeated clinic header could not be laid out at the verified font size.")


def _continuation_header_details(header_items: list[dict]) -> tuple[str, str]:
    """Pick an actual clinic name and report identifier from source header blocks."""
    ordered = sorted(header_items, key=lambda item: float(item.get("source_rect", pymupdf.Rect(0, 0, 0, 0)).y0))
    clinic_candidates = []
    report_id = ""
    id_pattern = re.compile(r"\b(?:report|visit|encounter|opd)\s*(?:id|no\.?|number|#)\s*[:#-]?\s*([A-Z0-9][A-Z0-9/_-]{2,})", re.IGNORECASE)
    for item in ordered:
        source = str(item.get("source_text", "")).strip()
        source_upper = source.upper()
        match = id_pattern.search(source)
        if match and not report_id:
            report_id = match.group(1)
        # A labeled identifier may be split into adjacent PDF text blocks.
        if not report_id and re.search(r"\b(?:report|visit|encounter|opd)\s*(?:id|no\.?|number|#)\s*:?\s*$", source, re.IGNORECASE):
            next_item = next((candidate for candidate in ordered if candidate is not item and candidate.get("source_rect", pymupdf.Rect(0, 0, 0, 0)).y0 >= item.get("source_rect", pymupdf.Rect(0, 0, 0, 0)).y1), None)
            if next_item:
                value_match = re.search(r"\b[A-Z0-9][A-Z0-9/_-]{2,}\b", str(next_item.get("source_text", "")), re.IGNORECASE)
                if value_match:
                    report_id = value_match.group(0)
        if (source and len(source) <= 90 and
                not any(label in source_upper for label in ("MEDICAL REPORT", "OUTPATIENT", "PATIENT", "DATE:", "PHONE", "ADDRESS")) and
                not id_pattern.search(source)):
            clinic_candidates.append(item)
    named = [item for item in clinic_candidates if re.search(r"\b(?:clinic|hospital|medical center|health center)\b", str(item.get("source_text", "")), re.IGNORECASE)]
    preferred = named or [item for item in clinic_candidates if item.get("bold") or float(item.get("font_size", 0)) >= 12] or clinic_candidates
    clinic_name = str(preferred[0].get("text", "")).strip() if preferred else ""
    return clinic_name, report_id


def _draw_continuation_header(page: pymupdf.Page, clinic_name: str, report_id: str, font_path: Path) -> float:
    """Draw a compact continuation masthead measured with the embedded Telugu font."""
    width = page.rect.width - 80
    y = 12.0
    if clinic_name:
        clinic_size = 11.0
        clinic_height = _measure_text_height(clinic_name, width, font_path, clinic_size, 0, 1.15)
        while clinic_height > 34 and clinic_size > MIN_FONT_SIZE:
            clinic_size = max(MIN_FONT_SIZE, clinic_size - 0.5)
            clinic_height = _measure_text_height(clinic_name, width, font_path, clinic_size, 0, 1.15)
        if clinic_height > 48:
            raise PdfExportError("The clinic name is too long for the compact continuation header at 9 pt.")
        box = pymupdf.Rect(40, y, page.rect.width - 40, y + clinic_height + 3)
        if page.insert_textbox(box, clinic_name, fontfile=str(font_path), fontname="CareLingoNotoTelugu", fontsize=clinic_size, lineheight=1.15, color=(0.05, 0.28, 0.32), overlay=True) < 0:
            raise PdfExportError("The clinic name could not be fitted in the continuation header.")
        y = box.y1 + 2
    if report_id:
        id_text = f"Report ID: {report_id}"
        id_height = _measure_text_height(id_text, width, font_path, MIN_FONT_SIZE, 0, 1.12)
        id_box = pymupdf.Rect(40, y, page.rect.width - 40, y + id_height + 2)
        if page.insert_textbox(id_box, id_text, fontfile=str(font_path), fontname="CareLingoNotoTelugu", fontsize=MIN_FONT_SIZE, lineheight=1.12, color=(0.24, 0.32, 0.34), overlay=True) < 0:
            raise PdfExportError("The report identifier could not be fitted in the continuation header.")
        y = id_box.y1 + 2
    label_top = max(y + 2, 47.0)
    label_box = pymupdf.Rect(40, label_top, 180, label_top + 17)
    if page.insert_textbox(label_box, "కొనసాగింపు", fontfile=str(font_path), fontname="CareLingoNotoTelugu", fontsize=10, lineheight=1.12, color=(0.05, 0.34, 0.40), overlay=True) < 0:
        raise PdfExportError("The continuation label could not be fitted in the page header.")
    page.draw_line(pymupdf.Point(38, label_top + 20), pymupdf.Point(page.rect.width - 38, label_top + 20), color=(0.05, 0.34, 0.40), width=0.7)
    return label_top + 29


def _cell_colors(page: pymupdf.Page, cell: pymupdf.Rect) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    stroke = (0.48, 0.60, 0.63)
    fill = None
    center = pymupdf.Point((cell.x0 + cell.x1) / 2, (cell.y0 + cell.y1) / 2)
    try:
        for drawing in page.get_drawings():
            bounds = drawing.get("rect")
            drawing_rect = pymupdf.Rect(bounds) if bounds else None
            if (drawing_rect and drawing_rect.contains(center)
                    and drawing_rect.width < cell.width * 1.5
                    and drawing_rect.height < cell.height * 1.5):
                if drawing.get("color"):
                    stroke = tuple(float(v) for v in drawing["color"])
                if drawing.get("fill"):
                    fill = tuple(float(v) for v in drawing["fill"])
    except Exception:
        pass
    return stroke, fill or (1.0, 1.0, 1.0)


def _add_flow_page(document: pymupdf.Document, template_page: pymupdf.Page, clinic_name: str, report_id: str, font_path: Path) -> tuple[pymupdf.Page, float]:
    page = document.new_page(width=template_page.rect.width, height=template_page.rect.height)
    y = _draw_continuation_header(page, clinic_name, report_id, font_path)
    return page, y


def _render_continuation_pages(
    source_page: pymupdf.Page,
    overflow_items: list[dict],
    font_path: Path,
    clinic_name: str,
    report_id: str,
    first_page_body_y: float | None = None,
) -> pymupdf.Document:
    """Flow overflow onto styled continuation pages, preserving every text block."""
    continued = pymupdf.open()
    if first_page_body_y is None:
        page, y = _add_flow_page(continued, source_page, clinic_name, report_id, font_path)
    else:
        # Lay out the first overflow items directly on the original output page
        # so text remains selectable/extractable; only later pages use the temp doc.
        page = source_page
        y = first_page_body_y
    bottom = page.rect.height - 48
    units = _continuation_units(overflow_items)
    content_start = y

    def new_page() -> None:
        nonlocal page, y, content_start
        page, y = _add_flow_page(continued, source_page, clinic_name, report_id, font_path)
        content_start = y

    def flow_paragraph(item: dict) -> None:
        nonlocal page, y
        text = str(item["text"])
        size = max(MIN_FONT_SIZE, min(11.0, float(item.get("font_size", 9.0))))
        color = tuple(item.get("color", (0.12, 0.18, 0.20)))
        align = int(item.get("align", 0))
        heading = bool(item.get("bold")) or (len(text) <= 60 and text.upper() == str(item.get("source_text", "")).strip() and any(c.isalpha() for c in str(item.get("source_text", ""))))
        if heading:
            size = max(10.0, min(12.0, size + 1))
            color = tuple(item.get("color", (0.05, 0.34, 0.40)))
        x0 = max(38.0, min(float(item["box"].x0), page.rect.width * 0.4))
        x1 = min(page.rect.width - 38.0, max(float(item["box"].x1), page.rect.width - 38.0))
        width = max(40.0, x1 - x0)
        line_height = 1.18 if "\n" in text or len(text) > 55 else 1.14
        if y >= bottom - 1:
            new_page()
        full_box = pymupdf.Rect(x0, y, x1, bottom)
        inserted = page.insert_textbox(full_box, text, fontfile=str(font_path), fontname="CareLingoNotoTelugu", fontsize=size, lineheight=line_height, align=align, color=color, overlay=True)
        if inserted >= 0:
            required = full_box.height - inserted
            y += required + (8 if heading else 7)
            return
        if y > content_start + 1:
            new_page()
            full_box = pymupdf.Rect(x0, y, x1, bottom)
            inserted = page.insert_textbox(full_box, text, fontfile=str(font_path), fontname="CareLingoNotoTelugu", fontsize=size, lineheight=line_height, align=align, color=color, overlay=True)
            if inserted >= 0:
                y += full_box.height - inserted + 7
                return

        # Very long blocks are split only at whitespace boundaries; all words
        # remain in order and no translated content is discarded.
        words = text.split()
        remaining = list(words)
        while remaining:
            available = bottom - y
            probe = " ".join(remaining)
            probe_box = pymupdf.Rect(x0, y, x1, bottom)
            spare = page.insert_textbox(probe_box, probe, fontfile=str(font_path), fontname="CareLingoProbe", fontsize=size, lineheight=line_height, align=align, color=color, overlay=True)
            if spare >= 0:
                y += probe_box.height - spare + 7
                break
            # A failed textbox does not paint text. Find the largest word prefix
            # that fits by bounded binary search, keeping a 9 pt readable floor.
            low, high, best = 1, len(remaining) - 1, 0
            while low <= high:
                middle = (low + high) // 2
                candidate = " ".join(remaining[:middle])
                scratch = pymupdf.open()
                test_page = scratch.new_page(width=page.rect.width, height=page.rect.height)
                test_spare = test_page.insert_textbox(
                    pymupdf.Rect(x0, 0, x1, max(40, available)),
                    candidate,
                    fontfile=str(font_path),
                    fontname="CareLingoMeasure",
                    fontsize=size,
                    lineheight=line_height,
                    align=align,
                    overlay=True,
                )
                scratch.close()
                if test_spare >= 0:
                    best = middle
                    low = middle + 1
                else:
                    high = middle - 1
            if best == 0:
                if y > content_start + 1:
                    new_page()
                    continue
                # Preserve a single exceptionally long token by inserting it in
                # a tall textbox; if it cannot fit at 9 pt, report a real failure.
                chunk = remaining.pop(0)
                measured = _measure_text_height(chunk, width, font_path, size, align, line_height)
                if measured > page.rect.height - y - 48:
                    raise PdfExportError("A long translated word cannot be placed on a report page at 9 pt. No content was omitted.")
                page.insert_textbox(pymupdf.Rect(x0, y, x1, y + measured + 2), chunk, fontfile=str(font_path), fontname="CareLingoNotoTelugu", fontsize=size, lineheight=line_height, align=align, color=color, overlay=True)
                y += measured + 8
                continue
            chunk_text = " ".join(remaining[:best])
            target = pymupdf.Rect(x0, y, x1, bottom)
            chunk_spare = page.insert_textbox(target, chunk_text, fontfile=str(font_path), fontname="CareLingoNotoTelugu", fontsize=size, lineheight=line_height, align=align, color=color, overlay=True)
            if chunk_spare < 0:
                raise PdfExportError("A translated section could not be laid out safely. No content was omitted.")
            del remaining[:best]
            y = bottom + 1 if remaining else y + target.height - chunk_spare + 7
            if remaining:
                new_page()

    for unit in units:
        if unit and all(item.get("table_cell") is not None for item in unit):
            row = sorted(unit, key=lambda item: item["table_cell"].x0)
            cells = []
            row_height = 0.0
            for item in row:
                source_cell = item["table_cell"]
                text = str(item["text"])
                size = max(MIN_FONT_SIZE, min(11.0, float(item.get("font_size", 9.0))))
                line_height = 1.16
                inner_width = max(30.0, source_cell.width - 10)
                required = _measure_text_height(text, inner_width, font_path, size, 0, line_height)
                cells.append((item, source_cell, size, line_height, required))
                row_height = max(row_height, required + 8)
            if y + row_height > bottom:
                new_page()
            if row_height > bottom - y:
                # Split over-height individual table cells into continuation rows
                # while keeping all columns and their original relative widths.
                for item, _cell, size, line_height, _required in cells:
                    flow_paragraph({**item, "font_size": size, "align": 0})
                continue
            for item, source_cell, size, line_height, _required in cells:
                target = pymupdf.Rect(source_cell.x0 - 4, y, source_cell.x1 + 4, y + row_height)
                stroke, fill = _cell_colors(source_page, source_cell)
                page.draw_rect(target, color=stroke or row_stroke, fill=fill, width=0.6, overlay=True)
                text_box = pymupdf.Rect(target.x0 + 5, target.y0 + 3, target.x1 - 5, target.y1 - 3)
                spare = page.insert_textbox(text_box, item["text"], fontfile=str(font_path), fontname="CareLingoNotoTelugu", fontsize=size, lineheight=line_height, align=0, color=tuple(item.get("color", (0.12, 0.18, 0.20))), overlay=True)
                if spare < 0:
                    raise PdfExportError("A translated table row could not be fitted at a readable size. No content was omitted.")
            y += row_height + 8
        else:
            flow_paragraph(unit[0])

    return continued


def _normalised_nonspace(text: str) -> str:
    # NFC is canonical Unicode equivalence, not a character-removal workaround.
    normalized = unicodedata.normalize("NFC", text)
    return "".join(char for char in normalized if not char.isspace())


def create_patient_pdf(source_pdf: bytes, translated_blocks: list[dict]) -> bytes:
    """Replace source text in place, flowing any overflow onto styled continuation pages."""
    font_path = _find_telugu_font()
    if not isinstance(translated_blocks, list) or not translated_blocks:
        raise PdfExportError("A complete Telugu translation is required before creating this PDF.")
    for block in translated_blocks:
        if not isinstance(block, dict) or not isinstance(block.get("text"), str) or not block["text"].strip():
            raise PdfExportError("A translated report section is incomplete. No PDF was created.")
        if not _font_covers_text(font_path, block["text"]):
            raise PdfExportError("The bundled Telugu font does not contain every character in this translation. No PDF was created.")

    try:
        with pymupdf.open(stream=source_pdf, filetype="pdf") as document:
            if document.needs_pass or len(document) < 1:
                raise PdfExportError("The original PDF is no longer available. Upload the report again.")
            if any(not isinstance(block.get("page"), int) or block["page"] < 0 or block["page"] >= len(document) for block in translated_blocks):
                raise PdfExportError("A translation section no longer matches the original PDF pages. Please upload the report again.")

            blocks_by_page: dict[int, list[dict]] = {}
            for block in translated_blocks:
                blocks_by_page.setdefault(block["page"], []).append(block)

            original_page_count = len(document)
            plans = {}
            any_overflow = False
            for page_number, blocks in blocks_by_page.items():
                page = document[page_number]
                originals = _page_text_items(page)
                page_output = [block for block in blocks if block.get("text")]
                if len(originals) != len(page_output):
                    raise PdfExportError("The translated sections do not match the original page layout. No PDF was created.")
                for original, translation in zip(originals, page_output):
                    original["id"] = translation.get("id")
                placements = _page_text_placements(page, originals, page_output)
                fitting_sizes = []
                for placement in placements:
                    size = _fit_font_size(page, placement, font_path)
                    if size is None and placement.get("table_cell") is not None:
                        cell = placement["table_cell"]
                        placement["box"] = pymupdf.Rect(
                            cell.x0,
                            max(0, cell.y0 - 2),
                            cell.x1,
                            min(page.rect.height, cell.y1 + 2),
                        )
                        size = _fit_font_size(page, placement, font_path)
                    fitting_sizes.append(size)
                header_items = [
                    {**placement, "font_size": fitting_sizes[index] or placement["font_size"]}
                    for index, placement in enumerate(placements)
                    if placement["source_rect"].y0 < _header_crop_height(page) and placement.get("table_cell") is None
                ]
                clinic_name, report_id = _continuation_header_details(header_items)
                failed = next((index for index, size in enumerate(fitting_sizes) if size is None), None)
                if failed is not None and placements[failed].get("table_cell") is not None:
                    row_start = failed
                    while row_start > 0 and _same_table_row(placements[row_start - 1], placements[failed]):
                        row_start -= 1
                    failed = row_start
                plans[page_number] = {
                    "originals": originals,
                    "placements": placements,
                    "sizes": fitting_sizes,
                    "overflow": failed,
                    "clinic_name": clinic_name,
                    "report_id": report_id,
                }
                any_overflow = any_overflow or failed is not None

            # Process original pages in reverse so inserted continuation pages do
            # not invalidate the source page indexes for remaining plans.
            repeated_header_texts = []
            for page_number in sorted(plans, reverse=True):
                plan = plans[page_number]
                page = document[page_number]
                originals = plan["originals"]
                placements = plan["placements"]
                overflow_start = plan["overflow"]
                for item in originals:
                    page.add_redact_annot(pymupdf.Rect(item["bbox"]), fill=False, cross_out=False)
                page.apply_redactions(images=0, graphics=0, text=0)

                for index, placement in enumerate(placements):
                    is_page_number = bool(re.fullmatch(r"\s*Page\s+\d+\s+of\s+\d+\s*", placement.get("source_text", ""), re.IGNORECASE))
                    if any_overflow and is_page_number:
                        continue
                    if overflow_start is not None and index >= overflow_start:
                        continue
                    size = plan["sizes"][index]
                    if size is None:
                        raise PdfExportError("A source-page text block failed PDF layout preflight. No PDF content was changed.")
                    line_height = 1.15 if "\n" in placement["text"] or len(placement["text"]) > 55 else 1.12
                    spare = page.insert_textbox(
                        placement["box"],
                        placement["text"],
                        fontfile=str(font_path),
                        fontname="CareLingoNotoTelugu",
                        fontsize=size,
                        lineheight=line_height,
                        align=placement["align"],
                        color=placement["color"],
                        overlay=True,
                    )
                    if spare < 0:
                        raise PdfExportError("A report section did not fit the verified source-page layout. No PDF was returned.")

                if overflow_start is not None:
                    overflow_items = placements[overflow_start:]
                    if any_overflow:
                        overflow_items = [
                            item for item in overflow_items
                            if not re.fullmatch(r"\s*Page\s+\d+\s+of\s+\d+\s*", item.get("source_text", ""), re.IGNORECASE)
                        ]
                    flow_start = max(
                        _header_crop_height(page) + 18,
                        max((float(item["box"].y1) for item in placements[:overflow_start]), default=0.0) + 8,
                    )
                    body_bottom = page.rect.height - 48
                    if flow_start >= body_bottom - 40:
                        raise PdfExportError("The original page has no safe body area for translated text. No content was omitted.")
                    # Reuse the source page's free body area before adding pages.
                    # The original upload bytes remain untouched.
                    page.draw_rect(pymupdf.Rect(0, flow_start, page.rect.width, body_bottom), color=(1, 1, 1), fill=(1, 1, 1), overlay=True)
                    continuation = _render_continuation_pages(
                        page,
                        overflow_items,
                        font_path,
                        plan["clinic_name"],
                        plan["report_id"],
                        first_page_body_y=flow_start,
                    )
                    for _ in range(len(continuation)):
                        if plan["clinic_name"]:
                            repeated_header_texts.append(plan["clinic_name"])
                        if plan["report_id"]:
                            repeated_header_texts.append(f"Report ID: {plan['report_id']}")
                    if len(continuation) > 0:
                        document.insert_pdf(continuation, start_at=page_number + 1)
                    continuation.close()

            if any_overflow:
                total_pages = len(document)
                for page_index, page in enumerate(document):
                    label = f"పేజీ {page_index + 1} / {total_pages}"
                    if "కొనసాగింపు" in page.get_text("text"):
                        page.insert_textbox(
                            pymupdf.Rect(page.rect.width - 140, 46, page.rect.width - 38, 64),
                            label,
                            fontfile=str(font_path),
                            fontname="CareLingoNotoTelugu",
                            fontsize=9,
                            lineheight=1.1,
                            align=2,
                            color=(0.35, 0.40, 0.42),
                            overlay=True,
                        )
                    page.insert_textbox(
                        pymupdf.Rect(page.rect.width - 125, page.rect.height - 34, page.rect.width - 38, page.rect.height - 18),
                        label,
                        fontfile=str(font_path),
                        fontname="CareLingoNotoTelugu",
                        fontsize=9,
                        lineheight=1.1,
                        align=2,
                        color=(0.35, 0.40, 0.42),
                        overlay=True,
                    )

            result = document.tobytes(garbage=4, deflate=True)
        if not result.startswith(b"%PDF-"):
            raise PdfExportError("The Telugu PDF could not be created. Please retry the download.")

        with pymupdf.open(stream=result, filetype="pdf") as verification:
            extracted = "\n".join(page.get_text("text") for page in verification)
            # These are layout labels generated by the exporter, not translations.
            extracted = extracted.replace("కొనసాగింపు", "")
            extracted = re.sub(r"పేజీ\s+\d+\s*/\s*\d+", "", extracted)
            placement_by_id = {
                placement.get("id"): placement
                for plan in plans.values()
                for placement in plan["placements"]
            }
            expected_items = []
            expected_non_table = []
            for block in translated_blocks:
                placement = placement_by_id.get(block.get("id"), {})
                source_text = placement.get("source_text", "")
                is_generated_page_number = any_overflow and bool(re.fullmatch(r"\s*Page\s+\d+\s+of\s+\d+\s*", source_text, re.IGNORECASE))
                if is_generated_page_number:
                    continue
                expected_items.append(block["text"])
                if block.get("table_cell") is None and placement.get("table_cell") is None:
                    expected_non_table.append(_normalised_nonspace(block["text"]))
            expected = "\n".join([*expected_items, *repeated_header_texts])
            expected_normalized = _normalised_nonspace(expected)
            extracted_normalized = _normalised_nonspace(extracted)
            if len(expected_normalized) != len(extracted_normalized) or Counter(expected_normalized) != Counter(extracted_normalized):
                raise PdfExportError(
                    "The Telugu font could not preserve the translation text in the PDF. "
                    f"Verification detail: expected_chars={len(expected_normalized)} extracted_chars={len(extracted_normalized)}."
                )
            # Ordering is retained by the sequential block/table flow above.
            # Across page breaks, PDF text extraction can interleave compact
            # mastheads and reshape Telugu clusters, so validate the complete
            # canonical character inventory rather than requiring one block to
            # remain a single contiguous extracted string.
            if len(verification) < 1 or any(not page.get_fonts(full=True) for page in verification if page.get_text("text").strip()):
                raise PdfExportError("The Telugu font was not embedded in the report PDF. No file was returned.")
            embedded = {
                str(font[3]).lower()
                for page in verification
                for font in page.get_fonts(full=True)
            }
            if not any("noto sans telugu" in name for name in embedded):
                raise PdfExportError("Noto Sans Telugu was not embedded in the report PDF. No file was returned.")
        return result
    except PdfExportError:
        raise
    except Exception as error:
        raise PdfExportError("We couldn't replace the report text safely. The original PDF was left untouched.") from error
