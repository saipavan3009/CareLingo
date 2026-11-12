"""Render and check a fictional multi-section report using test-only translations.

This verifies layout mechanics and the bundled Telugu font. It is not a real
Gemini translation or a linguistic/medical validation.
"""

from __future__ import annotations

from datetime import datetime
from collections import Counter
import argparse
from pathlib import Path
import sys
import unicodedata

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pdf_export import _continuation_header_details, _normalised_nonspace, _page_text_items, create_patient_pdf, extract_pdf_layout
from synthetic_multisection_report import FIXTURE_TRANSLATIONS, make_synthetic_multisection_report


def normalize_source(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).split())


def unique_output_dir() -> Path:
    base = ROOT / "outputs" / "pdf_qa" / f"layout_preservation_final_{datetime.now():%Y%m%d_%H%M%S}"
    output = base
    suffix = 1
    while output.exists():
        output = base.with_name(f"{base.name}_{suffix}")
        suffix += 1
    output.mkdir(parents=True, exist_ok=False)
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stress-overflow", action="store_true", help="Add test-only text to force continuation pages.")
    stress_overflow = parser.parse_args().stress_overflow
    output_dir = unique_output_dir()
    source_bytes = make_synthetic_multisection_report()
    with pymupdf.open(stream=source_bytes, filetype="pdf") as source:
        english, page_count, extracted_blocks = extract_pdf_layout(source)
        source_page_rects = [tuple(page.rect) for page in source]
        source_drawings = [len(page.get_drawings()) for page in source]

    translated_blocks = []
    unknown = []
    for block in extracted_blocks:
        translated = FIXTURE_TRANSLATIONS.get(normalize_source(block["text"]))
        if translated is None:
            unknown.append(block["text"])
            continue
        if stress_overflow and block["text"].startswith("Mild headache for"):
            # Test-only expansion stresses paragraph continuation; it is not a
            # translation sample and is never used by the application.
            translated += " " + ("స్థిరమైన కల్పిత పరీక్షా పదబంధం " * 220) + "చివరి భాగం"
        translated_blocks.append({**block, "text": translated})
    missing = sorted(set(FIXTURE_TRANSLATIONS) - {normalize_source(block["text"]) for block in extracted_blocks})
    if unknown or missing or len(translated_blocks) != len(extracted_blocks):
        print("FAIL: the synthetic PDF extraction and bilingual fixture mapping do not match.")
        print("Unmapped extracted block count:", len(unknown))
        print("Unmatched expected mapping count:", len(missing))
        for item in unknown[:10]:
            print("Unmapped fictional block:", ascii(item))
        for item in missing[:10]:
            print("Expected mapping not extracted:", ascii(item))
        return 1

    output_bytes = create_patient_pdf(source_bytes, translated_blocks)
    if not output_bytes.startswith(b"%PDF-"):
        print("FAIL: exporter did not return a PDF.")
        return 1

    source_path = output_dir / "fictional_multisection_english_source.pdf"
    translated_path = output_dir / "fictional_multisection_telugu_layout_fixture.pdf"
    source_path.write_bytes(source_bytes)
    translated_path.write_bytes(output_bytes)
    rendered = output_dir / "rendered"
    rendered.mkdir()

    with pymupdf.open(stream=source_bytes, filetype="pdf") as source, pymupdf.open(stream=output_bytes, filetype="pdf") as translated:
        actual_page_rects = [tuple(page.rect) for page in translated]
        actual_drawings = [len(page.get_drawings()) for page in translated]
        translated_page_count = len(translated)
        output_text = "\n".join(page.get_text("text") for page in translated)
        if len(translated) < page_count or actual_page_rects[:page_count] != source_page_rects:
            raise AssertionError("Original page dimensions or orientation changed, or a source page is missing.")
        if any(actual < expected for actual, expected in zip(actual_drawings[:page_count], source_drawings)):
            raise AssertionError("Original source-page vector artwork/table rules were not preserved.")
        if len(translated) > page_count and any(count < 1 for count in actual_drawings[page_count:]):
            raise AssertionError("A continuation page is missing its repeated report styling.")
        content_text = output_text.replace("కొనసాగింపు", "")
        import re
        content_text = re.sub(r"పేజీ\s+\d+\s*/\s*\d+", "", content_text)
        has_continuations = len(translated) > page_count
        expected_blocks = [
            translated["text"] for source, translated in zip(extracted_blocks, translated_blocks)
            if not (has_continuations and source["text"].startswith("Page "))
        ]
        compact_header_items = [
            {
                "source_text": source["text"], "text": translated_block["text"],
                "bold": source.get("bold", False), "font_size": source.get("font_size", 0),
                "source_rect": pymupdf.Rect(source["bbox"]),
            }
            for source, translated_block in zip(extracted_blocks, translated_blocks)
            if has_continuations and source["bbox"][1] < 155 and source.get("table_cell") is None
        ]
        clinic_name, report_id = _continuation_header_details(compact_header_items)
        if has_continuations:
            repeated_header = ([clinic_name] if clinic_name else []) + ([f"Report ID: {report_id}"] if report_id else [])
            expected_blocks.extend(repeated_header * (len(translated) - page_count))
        expected_text = "\n".join(expected_blocks)
        if Counter(_normalised_nonspace(expected_text)) != Counter(_normalised_nonspace(content_text)):
            raise AssertionError("The translated PDF text does not contain the complete test fixture content.")
        if stress_overflow and len(translated) <= page_count:
            raise AssertionError("The long test-only paragraph did not flow to a continuation page.")

        embedded_fonts = {
            str(font[3]).lower()
            for page in translated
            for font in page.get_fonts(full=True)
        }
        if not any("noto sans telugu" in name for name in embedded_fonts):
            raise AssertionError("Bundled Noto Sans Telugu font was not embedded.")

        telugu_sizes = [
            float(span["size"])
            for page in translated
            for block in page.get_text("dict").get("blocks", [])
            if block.get("type") == 0
            for line in block.get("lines", [])
            for span in line.get("spans", [])
            if "NotoSansTelugu" in str(span.get("font", "")) or "CareLingoNotoTelugu" in str(span.get("font", ""))
        ]
        if not telugu_sizes or min(telugu_sizes) < 9.0:
            raise AssertionError("Some Telugu text was rendered below the 9 pt readability floor.")

        required_telugu = (
            "[PATIENT_NAME]", "[DOCTOR_NAME]", "[EMERGENCY_CONTACT]",
            "Paracetamol 500 mg", "120/80 mmHg",
            "13.2 g/dL", "12.0-16.0 g/dL",
        )
        compact_text = _normalised_nonspace(output_text)
        missing_content = [item for item in required_telugu if _normalised_nonspace(item) not in compact_text]
        if missing_content:
            raise AssertionError("Required fictional report text or protected values are missing: " + ", ".join(missing_content))

        section_headings = ("ప్రధాన సమస్య", "శరీర ముఖ్య సూచనలు", "పరీక్షలో కనిపించినవి", "వైద్య అంచనా", "పరీక్షలు", "మందులు")
        for heading in section_headings:
            if heading not in output_text:
                raise AssertionError(f"Translated section heading missing: {heading}")

        for index, page in enumerate(source):
            page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).save(rendered / f"source-page-{index + 1}.png")
        for index, page in enumerate(translated):
            page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).save(rendered / f"translated-page-{index + 1}.png")
        for page in translated:
            text_items = _page_text_items(page)
            text_rects = [pymupdf.Rect(item["bbox"]) for item in text_items]
            for rect in text_rects:
                if rect.x0 < 0 or rect.y0 < 0 or rect.x1 > page.rect.width or rect.y1 > page.rect.height:
                    raise AssertionError("A translated text block crosses the page boundary.")

    report = f"""# CareLingo Multi-Section PDF Layout QA

## Scope

The PDF source is a fictional one-page clinic report generated for this QA run. It contains the requested warning banner, clinic identity/address, outpatient metadata, centered title, three-column patient details, presenting complaint, vital-signs table, examination findings, assessment, investigations table, medication/plan, footer, and vector artwork.

The Telugu text in this QA output comes from a fixed test-only bilingual fixture. {"One paragraph also has a clearly test-only repeated phrase to force page continuation. " if stress_overflow else ""}It is used only to exercise the PDF layout and font renderer. It is not Gemini output, not a translation-quality evaluation, and not clinically validated.

## Checks

- Extracted source sections matched the test fixture mapping: {len(extracted_blocks)} text blocks.
- Source PDF pages/dimensions/orientation preserved; translated PDF generated {translated_page_count} page(s), with {translated_page_count - page_count} continuation page(s).
- Original vector drawing counts preserved on source page(s): {source_drawings}; continuation styling drawing counts: {actual_drawings[page_count:]}.
- Telugu Unicode text round-tripped through PDF extraction.
- Bundled Noto Sans Telugu font embedded: yes.
- Minimum Noto Sans Telugu text size in this fixture: {min(telugu_sizes):.1f} pt.
- Extracted text remained within page boundaries. This scripted check does not independently certify visual overlap, clipping, or legibility; render and inspect an output before making those claims.
- Anonymous name placeholders, negative finding, blood pressure measurement, dates/identifiers, medicine and investigation values present: yes.
- Rendered source and translated pages saved at 2× page scale for visual inspection.

## Files

- English source: `{source_path}`
- Layout test PDF: `{translated_path}`
- Page images: `{rendered}`

This check does not establish that a live Gemini translation was requested or that the Telugu wording is linguistically/medically correct.
"""
    (output_dir / "layout_qa_report.md").write_text(report, encoding="utf-8")
    print("PASS: synthetic multi-section PDF layout/font mechanics verified using test-only Telugu fixture text.")
    print(f"Source blocks: {len(extracted_blocks)}; source pages: {page_count}; translated pages: {translated_page_count}; vector drawings: {source_drawings}")
    print(f"Minimum embedded Noto Sans Telugu text size: {min(telugu_sizes):.1f} pt")
    print("Output folder:", output_dir)
    print("English source PDF:", source_path)
    print("Test-only translated PDF:", translated_path)
    print("Rendered comparison images:", rendered)
    print("This result is not real Gemini output and is not a Telugu language/medical validation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
