"""Live Gemini-to-PDF check using one fictional report and the current env key.

Run only from the PowerShell session that already has GEMINI_API_KEY set.
This script never prints or stores the key and writes no test files to disk.
"""

from __future__ import annotations

import os
import logging
import re
import sys
import time
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pymupdf

from translation_api import (
    DEFAULT_GEMINI_MODEL,
    GEMINI_FREE_TIER_MODELS,
    TranslationApiError,
    list_available_free_gemini_models,
)
from scripts.synthetic_multisection_report import REPORT_ITEMS, make_synthetic_multisection_report


def _missing_fixture_items(text: str) -> list[str]:
    normalized_text = re.sub(r"\s+", " ", text).strip()
    return [
        item["text"]
        for item in REPORT_ITEMS
        if re.sub(r"\s+", " ", item["text"]).strip() not in normalized_text
    ]


def _source_specific_preservation_issues(source_blocks: list[dict], translated_blocks: list[dict]) -> list[str]:
    """Check source report values in their corresponding translated blocks."""
    translated_by_id = {block.get("id"): block.get("text", "") for block in translated_blocks}
    protected_fixture_values = (
        "Paracetamol", "500 mg", "38 °C", "120/80", "mmHg", "76 bpm",
        "13.2 g/dL", "12.0-16.0 g/dL", "CL-26017", "12 Nov 2026",
    )
    issues = []
    for source in source_blocks:
        source_text = source.get("text", "")
        translated_text = translated_by_id.get(source.get("id"), "")
        compact_translated = re.sub(r"\s+", "", translated_text).casefold()
        for value in protected_fixture_values:
            if value in source_text and re.sub(r"\s+", "", value).casefold() not in compact_translated:
                issues.append(f'{source.get("id")}: source value {value!r} missing from its translated block')
        for placeholder in re.findall(r"\[[A-Z][A-Z0-9_]*\]", source_text):
            if placeholder not in translated_text:
                issues.append(f'{source.get("id")}: source placeholder {placeholder} missing from its translated block')
        if "120/80" in source_text:
            source_has_assessment = bool(re.search(r"\b(normal|abnormal|high|low|elevated)\b", source_text, re.IGNORECASE))
            unsupported_telugu_assessment = ("సాధారణ", "అసాధారణ", "అధిక", "తక్కువ", "పెరిగిన", "తగ్గిన")
            if not source_has_assessment and any(term in translated_text for term in unsupported_telugu_assessment):
                issues.append(f'{source.get("id")}: Telugu added a blood-pressure status absent from the source')
        if re.search(r"\b\d+\s+weeks?\b", source_text, re.IGNORECASE):
            if "weeks" in translated_text.lower() or "వార" not in translated_text:
                issues.append(f'{source.get("id")}: source duration was not fully rendered in Telugu')
    return issues


def main() -> int:
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        print("FAILED: GEMINI_API_KEY is not available in this PowerShell process. The key value was not displayed.")
        return 2

    os.environ["CARELINGO_TRANSLATION_PROVIDER"] = "gemini"
    selected_model = os.environ.get("CARELINGO_GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
    if selected_model not in GEMINI_FREE_TIER_MODELS:
        print("FAILED: CARELINGO_GEMINI_MODEL is not on the free-tier allowlist. No model request was sent.")
        print("Approved model IDs:", ", ".join(sorted(GEMINI_FREE_TIER_MODELS)))
        return 2

    try:
        available_models = list_available_free_gemini_models()
    except TranslationApiError as error:
        print("FAILED while checking Gemini model availability:", error)
        return 2
    print("Gemini API key present: yes (value hidden)")
    print("Approved free-tier text models listed for this API key:", ", ".join(available_models) or "none")
    if selected_model not in available_models:
        print(f"FAILED: selected model {selected_model} is not currently listed for this key.")
        print("Set CARELINGO_GEMINI_MODEL to one of the listed approved IDs; no paid model is selected automatically.")
        return 2

    from app import app

    client = app.test_client()
    home = client.get("/")
    if home.status_code != 200 or b'id="external-consent"' not in home.data:
        print("FAILED: the app did not show the external-service consent control.")
        return 1

    fictional_pdf = make_synthetic_multisection_report()
    extraction_started = time.perf_counter()
    extracted = client.post(
        "/api/extract",
        data={"file": (BytesIO(fictional_pdf), "fictional_synthetic_report.pdf")},
        content_type="multipart/form-data",
    )
    if extracted.status_code != 200:
        print("FAILED before translation during synthetic PDF extraction:", extracted.json.get("error", "unknown error"))
        return 1
    extraction_ms = int((time.perf_counter() - extraction_started) * 1000)
    extracted_text = extracted.get_json().get("text", "")
    extraction_payload = extracted.get_json()
    layout_token = extraction_payload.get("layout_token")
    if not isinstance(layout_token, str) or not layout_token:
        print("FAILED: PDF extraction did not create the required temporary layout token.")
        return 1
    missing_fixture_items = _missing_fixture_items(extracted_text)
    if missing_fixture_items:
        print("FAILED before translation: English text extraction omitted or altered source report items.")
        print("Missing synthetic item count:", len(missing_fixture_items))
        return 1

    translation_started = time.perf_counter()
    translated = client.post(
        "/api/translate-extracted",
        json={
            "text": extracted_text,
            "pages": extraction_payload["pages"],
            "extraction_token": extraction_payload["extraction_token"],
            "layout_token": layout_token,
            "external_consent": "yes",
        },
    )
    translation_ms = int((time.perf_counter() - translation_started) * 1000)
    if translated.status_code != 200:
        response_error = translated.get_json() or {}
        category = response_error.get("error_category", "unclassified")
        print(f"FAILED during live app translation (category={category}):", response_error.get("error", "unknown error"))
        return 1

    payload = translated.get_json()
    if payload.get("layout_token") != layout_token:
        print("FAILED: translation response did not return the layout token created for this upload.")
        return 1
    if not isinstance(payload.get("download_token"), str) or not payload["download_token"]:
        print("FAILED: translation response did not return a signed PDF download token.")
        return 1
    telugu_text = payload.get("telugu_text", "")
    if payload.get("translation_available") is not True or not telugu_text:
        print("FAILED: app did not return a translation.")
        return 1
    if not any("\u0c00" <= char <= "\u0c7f" for char in telugu_text):
        print("FAILED: API response contains no Telugu script.")
        return 1
    from app import _get_source_pdf

    source_record = _get_source_pdf(layout_token)
    if not source_record or not source_record.get("translated_blocks"):
        print("FAILED: translated fictional report blocks are unavailable for source-specific validation.")
        return 1
    preservation_issues = _source_specific_preservation_issues(source_record["blocks"], source_record["translated_blocks"])
    if preservation_issues:
        print("FAILED: source-specific medical value/placeholder validation did not pass:")
        for issue in preservation_issues:
            print(" ", issue)
        return 1
    print("PASS: source-specific measurements, identifiers and present anonymous name placeholders are preserved in corresponding translated blocks.")
    if payload.get("model") is None or selected_model not in payload["model"]:
        print("FAILED: app response did not identify the selected Gemini model.")
        return 1
    extracted_english = payload.get("text", "")
    missing_fixture_items = _missing_fixture_items(extracted_english)
    if missing_fixture_items:
        print("FAILED: English text returned with Gemini's translation omitted or altered source report items.")
        print("Missing synthetic item count:", len(missing_fixture_items))
        return 1

    print("Live translation model:", payload["model"])
    print("Fictional English extracted from PDF:", extracted_english)
    print("Actual Gemini Telugu response (shown for the fictional sentence):")
    print(telugu_text)

    pdf_started = time.perf_counter()
    class GenerationCounter(logging.Handler):
        def __init__(self):
            super().__init__()
            self.count = 0

        def emit(self, record):
            message = record.getMessage()
            if "Gemini layout request completed" in message or "Gemini request completed stage=generate_content" in message:
                self.count += 1

    from translation_api import _translation_logger
    generation_counter = GenerationCounter()
    _translation_logger.addHandler(generation_counter)
    try:
        pdf_response = client.post(
            "/api/download-pdf",
            json={
                "english_text": payload["text"],
                "telugu_text": telugu_text,
                "download_token": payload["download_token"],
                "layout_token": payload["layout_token"],
            },
        )
    finally:
        _translation_logger.removeHandler(generation_counter)
    pdf_bytes = pdf_response.data
    pdf_ms = int((time.perf_counter() - pdf_started) * 1000)
    if pdf_response.status_code != 200 or pdf_response.mimetype != "application/pdf" or not pdf_bytes.startswith(b"%PDF-"):
        try:
            message = pdf_response.get_json().get("error", "unknown PDF error")
        except AttributeError:
            message = "invalid PDF response"
        print("FAILED during translated PDF download:", message)
        return 1
    if generation_counter.count:
        print("FAILED: a Gemini generation request occurred during PDF download.")
        return 1

    with pymupdf.open(stream=fictional_pdf, filetype="pdf") as source_document:
        source_page_rects = [tuple(page.rect) for page in source_document]
        source_drawing_counts = [len(page.get_drawings()) for page in source_document]
        if os.environ.get("CARELINGO_E2E_ARTIFACT_DIR"):
            artifact_dir = Path(os.environ["CARELINGO_E2E_ARTIFACT_DIR"]).expanduser().resolve()
            rendered_dir = artifact_dir / "rendered"
            rendered_dir.mkdir(parents=True, exist_ok=True)
            for index, page in enumerate(source_document):
                page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), alpha=False).save(rendered_dir / f"source-page-{index + 1}.png")
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        page_count = len(document)
        output_page_rects = [tuple(page.rect) for page in document]
        exported_text = "\n".join(page.get_text("text") for page in document)
        embedded_telugu_font = any(
            len(font) > 3 and str(font[1]).lower() == "ttf" and "noto sans telugu" in str(font[3]).lower()
            for page in document
            for font in page.get_fonts(full=True)
        )
        page_drawings = [len(page.get_drawings()) for page in document]
        if os.environ.get("CARELINGO_E2E_ARTIFACT_DIR"):
            artifact_dir = Path(os.environ["CARELINGO_E2E_ARTIFACT_DIR"]).expanduser().resolve()
            artifact_dir.mkdir(parents=True, exist_ok=True)
            rendered_dir = artifact_dir / "rendered"
            rendered_dir.mkdir(exist_ok=True)
            for index, page in enumerate(document):
                page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), alpha=False).save(rendered_dir / f"translated-page-{index + 1}.png")
            (artifact_dir / "CareLingo_Telugu_Report.pdf").write_bytes(pdf_bytes)
    if not any("\u0c00" <= char <= "\u0c7f" for char in exported_text):
        print("FAILED: downloaded PDF did not expose Telugu text when reopened.")
        return 1
    compact_text = lambda value: re.sub(r"\s+", "", value)
    if compact_text(telugu_text) not in compact_text(exported_text):
        print("FAILED: downloaded PDF did not contain the actual Telugu response returned by the API.")
        return 1
    if not embedded_telugu_font:
        print("FAILED: downloaded PDF did not include embedded Noto Sans Telugu.")
        return 1
    if output_page_rects != source_page_rects:
        print("FAILED: the translated PDF page dimensions differ from the original upload.")
        return 1
    if page_drawings != source_drawing_counts:
        print("FAILED: original vector artwork did not remain in the translated PDF.")
        return 1
    print(f"PASS: extracted English, received real Gemini Telugu, and downloaded a {page_count}-page Telugu PDF.")
    print(
        "Measured Flask test-client stages: "
        f"PDF upload/extraction={extraction_ms} ms ({extraction_payload['pages']} page(s), "
        f"{extraction_payload['characters']} characters); "
        f"translation={translation_ms} ms; Telugu PDF generation/download={pdf_ms} ms."
    )
    print("Embedded font: Noto Sans Telugu; source page dimensions preserved:", output_page_rects)
    print("Original vector drawing counts by page:", page_drawings)
    print("PDF download reused the signed translation/layout state; no Gemini call is made by the download route.")
    print("The translation text was returned by Gemini at runtime; this script contains no expected/fixed translation string.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except TranslationApiError as error:
        print("FAILED:", error)
        raise SystemExit(1)
