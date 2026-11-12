"""Fast route checks for PDF extraction and honest translation failures."""

from io import BytesIO
import os
import re
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pymupdf

from werkzeug.datastructures import FileStorage

from app import MAX_FILE_BYTES, MAX_PDF_PAGES, UploadError, _download_token, _extraction_token, app, extract_uploaded_pdf
import translation_service
from pdf_export import (
    FONT_PATH,
    PdfExportError,
    _find_telugu_font,
    _font_covers_text,
    _normalised_nonspace,
    create_patient_pdf,
    extract_pdf_layout,
)
from translation_service import TranslationError
from translation_api import (
    DEFAULT_GEMINI_MODEL,
    GEMINI_HTTP_TIMEOUT_MS,
    GEMINI_RETRYABLE_HTTP_CODES,
    GEMINI_TRANSLATION_INSTRUCTIONS,
    TranslationApiError,
    _classify_gemini_error,
    _clear_gemini_model_cache,
    _gemini_http_options,
    _localize_duration_numbers,
    get_translation_settings,
    translate_with_gemini,
    translate_with_gemini_blocks,
    _protect_report_values,
    _split_text,
)
from scripts.synthetic_multisection_report import (
    FIXTURE_TRANSLATIONS,
    REPORT_ITEMS,
    make_synthetic_multisection_report,
)
from scripts.gemini_e2e_test import _source_specific_preservation_issues


def make_pdf(*page_texts: str) -> bytes:
    document = pymupdf.open()
    try:
        for text in page_texts:
            page = document.new_page()
            page.insert_text((72, 72), text)
        data = document.tobytes()
        page = None  # Release the last Page wrapper before closing its Document.
        return data
    finally:
        document.close()


def make_wrapped_pdf(*page_texts: str) -> bytes:
    """Build fictional multi-page text with selectable wrapped lines."""
    document = pymupdf.open()
    try:
        for text in page_texts:
            page = document.new_page()
            box = pymupdf.Rect(40, 40, page.rect.width - 40, page.rect.height - 40)
            if page.insert_textbox(box, text, fontname="helv", fontsize=8, lineheight=1.0) < 0:
                raise AssertionError("synthetic long report text did not fit")
        return document.tobytes()
    finally:
        document.close()


class StageThreeRouteTests(unittest.TestCase):
    def setUp(self):
        app.config.update(TESTING=True)
        _clear_gemini_model_cache()
        self.client = app.test_client()

    def test_homepage_keeps_download_disabled_before_translation(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"download-button\" type=\"button\" disabled", response.data)

    def test_extract_route_reads_text_from_all_pdf_pages(self):
        response = self.client.post(
            "/api/extract",
            data={"file": (BytesIO(make_pdf("Synthetic page one", "Synthetic page two")), "report.pdf")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn("Synthetic page one", response.json["text"])
        self.assertIn("Synthetic page two", response.json["text"])
        self.assertEqual(len(response.json["layout_blocks"]), 2)
        self.assertTrue(all("table_cell" in block and "bbox" in block for block in response.json["layout_blocks"]))
        self.assertFalse(response.json["translation_available"])
        self.assertTrue(response.json["extraction_token"])

    def test_pdf_timing_logs_contain_counts_but_no_report_text(self):
        with self.assertLogs("app", level="INFO") as logs:
            response = self.client.post(
                "/api/extract",
                data={"file": (BytesIO(make_pdf("Synthetic timing-only report.")), "fictional.pdf")},
                content_type="multipart/form-data",
            )
        self.assertEqual(response.status_code, 200)
        joined_logs = "\n".join(logs.output)
        self.assertIn("PDF upload validation elapsed_ms=", joined_logs)
        self.assertIn("PDF processing pages=1 characters=", joined_logs)
        self.assertIn("open_ms=", joined_logs)
        self.assertIn("extraction_ms=", joined_logs)
        self.assertNotIn("Synthetic timing-only report", joined_logs)

    def test_staged_translation_uses_extraction_token_without_reopening_pdf(self):
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "synthetic-test-key", "CARELINGO_TRANSLATION_PROVIDER": "gemini"},
            clear=True,
        ):
            extracted = self.client.post(
                "/api/extract",
                data={"file": (BytesIO(make_pdf("Fictional staged report.")), "fictional.pdf")},
                content_type="multipart/form-data",
            ).get_json()
            with patch("app.extract_uploaded_pdf") as reopen_pdf, patch(
                "app.translate_with_gemini_blocks",
                side_effect=lambda blocks: ([{**block, "text": "కల్పిత నివేదిక."} for block in blocks], "gemini-3.8-flash"),
            ) as translate:
                translated = self.client.post(
                    "/api/translate-extracted",
                    json={
                        "text": extracted["text"],
                        "pages": extracted["pages"],
                        "extraction_token": extracted["extraction_token"],
                        "layout_token": extracted["layout_token"],
                        "external_consent": "yes",
                    },
                )
        self.assertEqual(translated.status_code, 200)
        self.assertEqual(translated.json["text"], "Fictional staged report.")
        self.assertEqual(translated.json["telugu_text"], "కల్పిత నివేదిక.")
        reopen_pdf.assert_not_called()
        translate.assert_called_once()

    def test_staged_translation_rejects_tampered_text_and_missing_consent(self):
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "synthetic-test-key", "CARELINGO_TRANSLATION_PROVIDER": "gemini"},
            clear=True,
        ):
            extracted = self.client.post(
                "/api/extract",
                data={"file": (BytesIO(make_pdf("Fictional signed report.")), "fictional.pdf")},
                content_type="multipart/form-data",
            ).get_json()
            base = {
                "text": extracted["text"],
                "pages": extracted["pages"],
                "extraction_token": extracted["extraction_token"],
            }
            with patch("app.translate_with_gemini") as translate:
                no_consent = self.client.post("/api/translate-extracted", json=base)
                tampered = dict(base, text="Fictional altered report.", external_consent="yes")
                invalid_token = self.client.post("/api/translate-extracted", json=tampered)
        self.assertEqual(no_consent.status_code, 428)
        self.assertEqual(invalid_token.status_code, 403)
        translate.assert_not_called()

    def test_staged_translation_requires_the_layout_token_created_for_this_upload(self):
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "synthetic-test-key", "CARELINGO_TRANSLATION_PROVIDER": "gemini"},
            clear=True,
        ), patch("app.translate_with_gemini_blocks") as translate:
            extracted = self.client.post(
                "/api/extract",
                data={"file": (BytesIO(make_pdf("Fictional report with retained page layout.")), "fictional.pdf")},
                content_type="multipart/form-data",
            ).get_json()
            response = self.client.post(
                "/api/translate-extracted",
                json={
                    "text": extracted["text"],
                    "pages": extracted["pages"],
                    "extraction_token": extracted["extraction_token"],
                    "external_consent": "yes",
                },
            )
        self.assertEqual(response.status_code, 400)
        self.assertIn("layout token is missing", response.json["error"])
        translate.assert_not_called()

    def test_very_long_gemini_report_is_rejected_before_any_sdk_call(self):
        report = "Fictional synthetic clinical sentence with no real patient details. " * 300
        self.assertLess(len(report), 50000)
        page_texts = [report[index:index + 3500] for index in range(0, len(report), 3500)]
        extracted = self.client.post(
            "/api/extract",
            data={"file": (BytesIO(make_wrapped_pdf(*page_texts)), "fictional_long_report.pdf")},
            content_type="multipart/form-data",
        ).get_json()
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "synthetic-test-key", "CARELINGO_TRANSLATION_PROVIDER": "gemini"},
            clear=True,
        ):
            response = self.client.post(
                "/api/translate-extracted",
                json={
                    "text": extracted["text"],
                    "pages": extracted["pages"],
                    "extraction_token": extracted["extraction_token"],
                    "layout_token": extracted["layout_token"],
                    "external_consent": "yes",
                },
            )
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.json["error_category"], "report_too_long")
        self.assertIn("No text was omitted", response.json["error"])
        self.assertNotIn("telugu_text", response.json)

    def test_image_ocr_is_not_claimed_as_available(self):
        response = self.client.post(
            "/api/translate",
            data={"file": (BytesIO(b"not an image"), "report.png"), "external_consent": "yes"},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 415)
        self.assertIn("Image OCR", response.json["error"])

    def test_invalid_pdf_signature_is_rejected(self):
        response = self.client.post(
            "/api/extract",
            data={"file": (BytesIO(b"not a PDF"), "report.pdf")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 415)
        self.assertIn("valid PDF", response.json["error"])

    def test_upload_stream_is_closed_after_validation_failure(self):
        upload = FileStorage(stream=BytesIO(b"not a pdf"), filename="fictional.pdf")
        with self.assertRaises(UploadError):
            extract_uploaded_pdf(upload)
        self.assertTrue(upload.stream.closed)

    def test_server_rejects_a_pdf_larger_than_10_mb(self):
        oversized = b"%PDF-" + (b"x" * MAX_FILE_BYTES)
        response = self.client.post(
            "/api/extract",
            data={"file": (BytesIO(oversized), "large.pdf")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 413)
        self.assertIn("larger than 10 MB", response.json["error"])

    def test_pdf_page_count_is_bounded_before_text_extraction(self):
        class FakeDocument:
            needs_pass = False

            def __len__(self):
                return MAX_PDF_PAGES + 1

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        upload = FileStorage(stream=BytesIO(b"%PDF-synthetic"), filename="fictional.pdf")
        with patch("app.pymupdf.open", return_value=FakeDocument()) as open_pdf:
            with self.assertRaises(UploadError) as raised:
                extract_uploaded_pdf(upload)
        self.assertEqual(raised.exception.status_code, 413)
        self.assertIn(str(MAX_PDF_PAGES), str(raised.exception))
        open_pdf.assert_called_once()

    def test_scanned_pdf_message_is_clear(self):
        response = self.client.post(
            "/api/extract",
            data={"file": (BytesIO(make_pdf("")), "scanned.pdf")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 422)
        self.assertIn("OCR support", response.json["error"])

    def test_translation_failure_returns_no_translation(self):
        with patch.dict(os.environ, {"CARELINGO_TRANSLATION_PROVIDER": "local"}, clear=True), patch(
            "app.translate_report", side_effect=TranslationError("Local model unavailable for this check.")
        ):
            response = self.client.post(
                "/api/translate",
                data={"file": (BytesIO(make_pdf("Synthetic English sentence.")), "report.pdf"), "external_consent": "yes"},
                content_type="multipart/form-data",
            )
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("telugu_text", response.json)
        self.assertIn("Synthetic English sentence.", response.json["text"])

    def test_real_translation_route_stops_at_low_memory_guard(self):
        with patch.dict(os.environ, {"CARELINGO_TRANSLATION_PROVIDER": "local"}, clear=True), patch(
            "translation_service.available_memory_bytes",
            return_value=translation_service.MIN_FREE_MEMORY_BYTES - 1,
        ):
            response = self.client.post(
                "/api/translate",
                data={"file": (BytesIO(make_pdf("Synthetic English sentence.")), "report.pdf"), "external_consent": "yes"},
                content_type="multipart/form-data",
            )
        self.assertEqual(response.status_code, 503)
        self.assertIn("configured Translation Service could not complete", response.json["error"])
        self.assertNotIn("IndicTrans", response.json["error"])
        self.assertIn("Synthetic English sentence.", response.json["text"])
        self.assertNotIn("telugu_text", response.json)

    def test_pdf_generation_failure_is_returned_cleanly(self):
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "synthetic-test-key", "CARELINGO_TRANSLATION_PROVIDER": "gemini"},
            clear=True,
        ), patch("app.translate_with_gemini_blocks", side_effect=lambda blocks: ([{**b, "text": "కల్పిత నివేదిక."} for b in blocks], "gemini-3.8-flash")):
            extracted = self.client.post(
                "/api/extract",
                data={"file": (BytesIO(make_pdf("Synthetic English report.")), "fictional.pdf")},
                content_type="multipart/form-data",
            ).get_json()
            translated = self.client.post(
                "/api/translate-extracted",
                json={
                    "text": extracted["text"],
                    "pages": extracted["pages"],
                    "extraction_token": extracted["extraction_token"],
                    "layout_token": extracted["layout_token"],
                    "external_consent": "yes",
                },
            ).get_json()
            with patch("app.create_patient_pdf", side_effect=PdfExportError("Synthetic font error.")):
                response = self.client.post(
                    "/api/download-pdf",
                    json={
                        "english_text": translated["text"],
                        "telugu_text": translated["telugu_text"],
                        "download_token": translated["download_token"],
                        "layout_token": translated["layout_token"],
                    },
                )
        self.assertEqual(response.status_code, 503)
        self.assertIn("Synthetic font error", response.json["error"])

    def test_bundled_noto_font_is_available_and_covers_telugu_marks_and_clusters(self):
        self.assertEqual(_find_telugu_font(), FONT_PATH)
        self.assertTrue(FONT_PATH.is_file())
        self.assertTrue(FONT_PATH.with_name("OFL.txt").is_file())
        required_script = "తెలుగు వైద్యుడు క్షేమం క్ష జ్ఞ శ్ర ం ః ఔ కై"
        self.assertTrue(_font_covers_text(FONT_PATH, required_script))

    def test_nfc_verification_accepts_canonical_telugu_vowel_sign_equivalence(self):
        composed = "వైద్యం"
        decomposed = "వైద్యం"
        self.assertEqual(_normalised_nonspace(composed), _normalised_nonspace(decomposed))

    def test_original_pdf_layout_pages_drawings_and_telugu_unicode_are_preserved(self):
        source_doc = pymupdf.open()
        landscape = source_doc.new_page(width=720, height=480)
        landscape.draw_rect(pymupdf.Rect(35, 30, 685, 115), color=(0.05, 0.45, 0.5), fill=(0.91, 0.97, 0.98), width=1)
        landscape.draw_circle(pymupdf.Point(58, 57), 12, color=(0.05, 0.45, 0.5), fill=(0.05, 0.45, 0.5))
        landscape.insert_text((85, 62), "Fictional Clinic", fontsize=14)
        landscape.insert_text((85, 96), "Medical Report", fontsize=20)
        landscape.draw_rect(pymupdf.Rect(48, 145, 670, 300), color=(0.2, 0.3, 0.35), width=0.8)
        landscape.draw_line(pymupdf.Point(48, 205), pymupdf.Point(670, 205), color=(0.2, 0.3, 0.35), width=0.8)
        landscape.insert_text((60, 178), "Finding: no fever.", fontsize=11)
        landscape.insert_text((60, 235), "Medicine: Paracetamol 500 mg twice daily.", fontsize=11)
        portrait = source_doc.new_page(width=595, height=842)
        portrait.draw_line(pymupdf.Point(45, 50), pymupdf.Point(550, 50), color=(0.1, 0.4, 0.5), width=1)
        portrait.insert_text((52, 80), "Follow-up: Return in 7 days.", fontsize=12)
        source_bytes = source_doc.tobytes()
        source_doc.close()

        with pymupdf.open(stream=source_bytes, filetype="pdf") as source:
            english, page_count, blocks = extract_pdf_layout(source)
            original_rects = [tuple(page.rect) for page in source]
            original_drawing_counts = [len(page.get_drawings()) for page in source]
        self.assertEqual(page_count, 2)
        self.assertIn("no fever", english)
        self.assertIn("500 mg", english)
        translations = [
            "కల్పిత క్లినిక్",
            "వైద్య నివేదిక",
            "పరీక్షలో జ్వరం లేదు.",
            "పారాసిటామాల్ 500 mg రోజుకు రెండుసార్లు.",
            "7 రోజుల్లో మళ్లీ రండి.",
        ]
        self.assertEqual(len(blocks), len(translations))
        for block, translated in zip(blocks, translations):
            block["text"] = translated

        output_bytes = create_patient_pdf(source_bytes, blocks)
        with pymupdf.open(stream=output_bytes, filetype="pdf") as output:
            self.assertEqual(len(output), page_count)
            self.assertEqual([tuple(page.rect) for page in output], original_rects)
            self.assertEqual([len(page.get_drawings()) for page in output], original_drawing_counts)
            extracted = "\n".join(page.get_text("text") for page in output)
            self.assertEqual(_normalised_nonspace("\n".join(translations)), _normalised_nonspace(extracted))
            self.assertNotIn("Medical Report", extracted)
            embedded_names = {
                str(font[3]).lower()
                for page in output
                for font in page.get_fonts(full=True)
            }
            self.assertTrue(any("noto sans telugu" in name for name in embedded_names))

    def test_multisection_report_route_download_preserves_all_layout_blocks(self):
        source_bytes = make_synthetic_multisection_report()
        with pymupdf.open(stream=source_bytes, filetype="pdf") as source:
            _english, _pages, source_blocks = extract_pdf_layout(source)
            source_rects = [tuple(page.rect) for page in source]
            source_drawings = [len(page.get_drawings()) for page in source]
        mapped_blocks = []
        for block in source_blocks:
            source_key = " ".join(block["text"].split())
            translated_text = FIXTURE_TRANSLATIONS.get(source_key)
            self.assertIsNotNone(translated_text, f"Missing test-only translation mapping for {block['id']}.")
            mapped_blocks.append({**block, "text": translated_text})

        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "synthetic-test-key", "CARELINGO_TRANSLATION_PROVIDER": "gemini"},
            clear=True,
        ), patch("app.translate_with_gemini_blocks", return_value=(mapped_blocks, "gemini-3.8-flash")) as translator:
            response = self.client.post(
                "/api/translate",
                data={"file": (BytesIO(source_bytes), "fictional_multisection.pdf"), "external_consent": "yes"},
                content_type="multipart/form-data",
            )
            self.assertEqual(response.status_code, 200)
            translation = response.get_json()
            self.assertTrue(translation["download_token"])
            self.assertTrue(translation["layout_token"])
            self.assertTrue(translation["telugu_text"])
            self.assertEqual(len(translation["preview_blocks"]), len(source_blocks))
            self.assertEqual(
                [(block["id"], block["english"]) for block in translation["preview_blocks"]],
                [(block["id"], block["text"]) for block in source_blocks],
            )
            downloaded = self.client.post(
                "/api/download-pdf",
                json={
                    "english_text": translation["text"],
                    "telugu_text": translation["telugu_text"],
                    "download_token": translation["download_token"],
                    "layout_token": translation["layout_token"],
                },
            )
            translator.assert_called_once()

        self.assertEqual(downloaded.status_code, 200, downloaded.get_json(silent=True))
        self.assertEqual(downloaded.mimetype, "application/pdf")
        self.assertIn("CareLingo_Telugu_Report.pdf", downloaded.headers.get("Content-Disposition", ""))
        with pymupdf.open(stream=downloaded.data, filetype="pdf") as output:
            self.assertEqual(len(output), len(source_rects), "Content that fits should remain on the original page.")
            self.assertEqual([tuple(page.rect) for page in output], source_rects)
            self.assertEqual([len(page.get_drawings()) for page in output], source_drawings)
            output_text = "\n".join(page.get_text("text") for page in output)
            compact_output = _normalised_nonspace(output_text)
            for source_block, translated_block in zip(source_blocks, mapped_blocks):
                self.assertIn(_normalised_nonspace(translated_block["text"]), compact_output)
            output_spans = [
                span
                for page in output
                for block in page.get_text("dict")["blocks"]
                if block.get("type") == 0
                for line in block["lines"]
                for span in line["spans"]
            ]
            self.assertGreaterEqual(min(span["size"] for span in output_spans if "CareLingoNotoTelugu" in span.get("font", "") or "NotoSansTelugu" in span.get("font", "")), 9.0)
            contact_label = FIXTURE_TRANSLATIONS["Emergency contact:"]
            contact_placeholder = "[EMERGENCY_CONTACT]"
            label_span = next(span for span in output_spans if contact_label in span["text"])
            placeholder_span = next(span for span in output_spans if contact_placeholder in span["text"])
            self.assertGreater(placeholder_span["bbox"][1], label_span["bbox"][1] + 3)
            complaint_heading = FIXTURE_TRANSLATIONS["PRESENTING COMPLAINT"]
            complaint_body = FIXTURE_TRANSLATIONS["Mild headache for 2 weeks. The patient has no fever."]
            heading_span = next(span for span in output_spans if complaint_heading in span["text"])
            body_span = next(span for span in output_spans if complaint_body in span["text"])
            self.assertGreater(body_span["bbox"][1], heading_span["bbox"][3] + 4)
            for phrase in (
                "FICTIONAL SAMPLE", "CareLingo Demo Clinic", "Outpatient Report",
                "వైద్య నివేదిక", "రోగికి జ్వరం లేదు.", "120/80 mmHg",
                "పరీక్షలు", "Paracetamol 500 mg", "రెండు వారాల తర్వాత మళ్లీ డాక్టర్‌ను సంప్రదించాలి.",
            ):
                if phrase.startswith("FICTIONAL SAMPLE") or phrase == "Outpatient Report":
                    continue  # The corresponding source labels are intentionally translated.
                self.assertIn(phrase, output_text)
            self.assertEqual(len(source_blocks), len(mapped_blocks))

    def test_long_telugu_block_flows_to_readable_continuation_page(self):
        """Long test-only content exercises adaptive flow without using Gemini."""
        source_bytes = make_synthetic_multisection_report()
        with pymupdf.open(stream=source_bytes, filetype="pdf") as source:
            _english, page_count, source_blocks = extract_pdf_layout(source)
            source_rects = [tuple(page.rect) for page in source]
            source_drawings = [len(page.get_drawings()) for page in source]
        mapped_blocks = []
        for block in source_blocks:
            translated_text = FIXTURE_TRANSLATIONS[" ".join(block["text"].split())]
            if block["text"].startswith("Outpatient Report"):
                # Exercise the exact failure: a large translated header-area
                # block must flow to the body without being repeated in the
                # compact continuation masthead.
                translated_text += " " + ("పొడవైన కల్పిత మెటాడేటా " * 45)
            if block["text"].startswith("Mild headache for"):
                translated_text += " " + ("స్థిరమైన కల్పిత పరీక్షా పదబంధం " * 220) + "చివరి భాగం"
            mapped_blocks.append({**block, "text": translated_text})

        output_bytes = create_patient_pdf(source_bytes, mapped_blocks)
        with pymupdf.open(stream=output_bytes, filetype="pdf") as output:
            self.assertGreater(len(output), page_count)
            full_page_text = "\n".join(page.get_text("text") for page in output)
            self.assertIn("కొనసాగింపు", full_page_text)
            self.assertIn("పేజీ 2 /", full_page_text)
            self.assertEqual([tuple(page.rect) for page in output[:page_count]], source_rects)
            self.assertTrue(all(len(page.get_drawings()) >= expected for page, expected in zip(output[:page_count], source_drawings)))
            self.assertTrue(all(len(output[index].get_drawings()) > 0 for index in range(page_count, len(output))))
            full_text = _normalised_nonspace("\n".join(page.get_text("text") for page in output))
            self.assertIn("స్థిరమైనకల్పితపరీక్షాపదబంధం", full_text)
            self.assertIn("చివరిభాగం", full_text)
            telugu_sizes = [
                span["size"]
                for page in output
                for block in page.get_text("dict")["blocks"] if block.get("type") == 0
                for line in block["lines"]
                for span in line["spans"]
                if "NotoSansTelugu" in span.get("font", "") or "CareLingoNotoTelugu" in span.get("font", "")
            ]
            self.assertTrue(telugu_sizes)
            self.assertGreaterEqual(min(telugu_sizes), 9.0)

    def test_download_uses_layout_token_and_never_calls_gemini_again(self):
        english = "Fictional report: no fever; Paracetamol 500 mg."
        fixture_telugu = "కల్పిత నివేదిక: జ్వరం లేదు; Paracetamol 500 mg."
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "synthetic-test-key", "CARELINGO_TRANSLATION_PROVIDER": "gemini"},
            clear=True,
        ), patch(
            "app.translate_with_gemini_blocks",
            side_effect=lambda blocks: ([{**block, "text": fixture_telugu} for block in blocks], "gemini-3.8-flash"),
        ) as translator:
            extraction = self.client.post(
                "/api/extract",
                data={"file": (BytesIO(make_pdf(english)), "fictional.pdf")},
                content_type="multipart/form-data",
            ).get_json()
            translation = self.client.post(
                "/api/translate-extracted",
                json={
                    "text": extraction["text"],
                    "pages": extraction["pages"],
                    "extraction_token": extraction["extraction_token"],
                    "layout_token": extraction["layout_token"],
                    "external_consent": "yes",
                },
            ).get_json()
            self.assertEqual(translation["layout_token"], extraction["layout_token"])
            self.assertTrue(translation["download_token"])
            wrong_layout = self.client.post(
                "/api/download-pdf",
                json={
                    "english_text": translation["text"],
                    "telugu_text": translation["telugu_text"],
                    "download_token": translation["download_token"],
                    "layout_token": translation["layout_token"] + "tampered",
                },
            )
            self.assertEqual(wrong_layout.status_code, 403)
            with patch("app.translate_with_gemini_blocks", side_effect=AssertionError("download must reuse the existing translation")):
                response = self.client.post(
                    "/api/download-pdf",
                    json={
                        "english_text": translation["text"],
                        "telugu_text": translation["telugu_text"],
                        "download_token": translation["download_token"],
                        "layout_token": translation["layout_token"],
                    },
                )
            translator.assert_called_once()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, "application/pdf")
        self.assertIn("CareLingo_Telugu_Report.pdf", response.headers.get("Content-Disposition", ""))

    def test_pdf_download_requires_a_server_translation_token(self):
        response = self.client.post(
            "/api/download-pdf",
            json={"english_text": "Synthetic sentence", "telugu_text": "తెలుగు పరీక్ష", "download_token": "wrong", "layout_token": "synthetic-layout"},
        )
        self.assertEqual(response.status_code, 403)
        self.assertIn("Translate the report again", response.json["error"])

    def test_unsupported_file_type_is_rejected(self):
        response = self.client.post(
            "/api/extract",
            data={"file": (BytesIO(b"text"), "report.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 415)


    def test_google_mode_requires_key_and_does_not_expose_values(self):
        with patch.dict(os.environ, {"CARELINGO_TRANSLATION_PROVIDER": "google_v2"}, clear=True):
            settings = get_translation_settings()
        self.assertEqual(settings["provider"], "google_v2")
        self.assertFalse(settings["ready"])
        self.assertNotIn("API_KEY", str(settings))

    def test_external_provider_consent_is_required_before_reading_or_sending(self):
        with patch.dict(
            os.environ,
            {
                "CARELINGO_TRANSLATION_PROVIDER": "google_v2",
                "GOOGLE_CLOUD_TRANSLATE_API_KEY": "synthetic-test-key",
            },
            clear=True,
        ), patch("app.translate_with_google") as translate:
            response = self.client.post("/api/translate", data={})
        self.assertEqual(response.status_code, 428)
        self.assertIn("agree to send", response.json["error"])
        translate.assert_not_called()

    def test_google_mode_without_api_key_stops_before_pdf_processing(self):
        with patch.dict(os.environ, {"CARELINGO_TRANSLATION_PROVIDER": "google_v2"}, clear=True):
            response = self.client.post("/api/translate", data={})
        self.assertEqual(response.status_code, 503)
        self.assertIn("External AI Translation Service is not ready", response.json["error"])
        self.assertNotIn("GOOGLE_CLOUD_TRANSLATE_API_KEY", response.json["error"])

    def test_default_homepage_does_not_show_external_consent(self):
        with patch.dict(os.environ, {}, clear=True):
            response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertNotIn(b'id="external-consent"', response.data)

    def test_google_mode_homepage_shows_unchecked_external_consent(self):
        test_key = "synthetic-not-a-real-key"
        with patch.dict(
            os.environ,
            {
                "CARELINGO_TRANSLATION_PROVIDER": "google_v2",
                "GOOGLE_CLOUD_TRANSLATE_API_KEY": test_key,
            },
            clear=True,
        ):
            response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'id="external-consent" type="checkbox"', response.data)
        self.assertIn(b"send the extracted English report text to an external AI translation service", response.data)
        self.assertNotIn(b"Google", response.data)
        self.assertNotIn(b"google_v2", response.data)
        self.assertNotIn(test_key.encode(), response.data)

    def test_external_consent_starts_expanded_unchecked_with_privacy_notice(self):
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "synthetic-test-key", "CARELINGO_TRANSLATION_PROVIDER": "gemini"},
            clear=True,
        ):
            response = self.client.get("/")
        page = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn('<input id="external-consent" type="checkbox" value="yes">', page)
        self.assertIn(
            "I agree to send the extracted English report text to an external AI translation service for Telugu translation.",
            page,
        )
        self.assertIn('id="external-consent-details" aria-hidden="false"', page)
        self.assertIn('id="external-consent-confirmation" role="status" aria-live="polite" hidden', page)
        self.assertIn("Use fictional reports for academic testing.", page)
        self.assertIn("Translation consent", page)
        self.assertIn("AI-powered English-to-Telugu Translation", page)
        self.assertIn("External AI Translation Service", page)
        self.assertIn("Translation Service", page)
        self.assertIn("With your consent, the extracted English report text is sent", page)
        self.assertIn("External services process submitted text under their own data-use terms", page)
        self.assertIn("text may be used to improve their products", page)
        self.assertNotIn("Google", page)
        self.assertNotIn("Gemini", page)
        self.assertNotIn("gemini-3.8-flash", page)
        self.assertNotIn("google_v2", page)
        self.assertIn('id="external-consent-change"', page)

    def test_external_consent_is_enforced_before_a_valid_pdf_is_read(self):
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "synthetic-test-key", "CARELINGO_TRANSLATION_PROVIDER": "gemini"},
            clear=True,
        ), patch("app.extract_uploaded_pdf") as extract, patch("app.translate_with_gemini") as translate:
            response = self.client.post(
                "/api/translate",
                data={"file": (BytesIO(make_pdf("Synthetic fictional report.")), "fictional_report.pdf")},
                content_type="multipart/form-data",
            )
        self.assertEqual(response.status_code, 428)
        self.assertIn("agree to send", response.json["error"])
        extract.assert_not_called()
        translate.assert_not_called()

    def test_unready_external_service_ui_does_not_claim_text_will_be_sent(self):
        with patch.dict(
            os.environ,
            {"CARELINGO_TRANSLATION_PROVIDER": "gemini"},
            clear=True,
        ):
            response = self.client.get("/")
        page = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn("External AI Translation Service is not ready", page)
        self.assertIn("no text will be sent", page)
        self.assertIn("When it is ready, extracted English text will be sent only after you agree", page)
        self.assertNotIn('id="external-consent" type="checkbox"', page)
        self.assertNotIn("Gemini", page)
        self.assertNotIn("gemini-3.8-flash", page)

    def test_api_chunking_keeps_all_source_separators(self):
        sample = ("alpha beta " * 500) + "last"
        chunks = _split_text(sample, limit=41)
        self.assertGreater(len(chunks), 1)
        self.assertEqual("".join(chunk + separator for chunk, separator in chunks), sample)

    def test_api_value_masking_marks_numbers_and_labeled_medicine(self):
        safe, protected = _protect_report_values(
            "Date 2025-11-03. Medicine: Metformin 500 mg. BP 120/80 mmHg."
        )
        self.assertTrue(protected)
        self.assertNotIn("Metformin", safe)
        self.assertNotIn("500 mg", safe)
        self.assertTrue(all(marker.startswith("ZXQCAREVAL") for marker in protected))

    def test_anonymous_name_placeholders_are_protected_only_when_present(self):
        source = "Patient: [PATIENT_NAME]. Doctor: [DOCTOR_NAME]. Contact: [EMERGENCY_CONTACT]."
        safe, protected = _protect_report_values(source)
        self.assertNotIn("[PATIENT_NAME]", safe)
        self.assertNotIn("[DOCTOR_NAME]", safe)
        self.assertNotIn("[EMERGENCY_CONTACT]", safe)
        self.assertEqual(
            set(protected.values()),
            {"[PATIENT_NAME]", "[DOCTOR_NAME]", "[EMERGENCY_CONTACT]"},
        )
        absent_source = "Patient details are not provided."
        untouched, absent_protected = _protect_report_values(absent_source)
        self.assertEqual(untouched, absent_source)
        self.assertEqual(absent_protected, {})

    def test_gemini_layout_translation_preserves_present_placeholders_by_source_block(self):
        source_blocks = [
            {"id": "patient", "text": "Patient: [PATIENT_NAME]"},
            {"id": "doctor", "text": "Doctor: [DOCTOR_NAME]"},
            {"id": "other", "text": "No contact details provided."},
        ]
        response_blocks = []
        for block in source_blocks:
            _safe, protected = _protect_report_values(block["text"])
            output = "తెలుగు వివరాలు"
            for marker in protected:
                output += " " + marker
            response_blocks.append({"id": block["id"], "text": output})

        class FakeModels:
            def list(self):
                return [SimpleNamespace(name="models/gemini-3.8-flash", supported_actions=["generateContent"])]

            def generate_content(self, **kwargs):
                return SimpleNamespace(
                    text=__import__("json").dumps({"blocks": response_blocks}, ensure_ascii=False),
                    candidates=[],
                )

        fake_client = SimpleNamespace(models=FakeModels(), close=lambda: None)
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "synthetic-placeholder-key", "CARELINGO_TRANSLATION_PROVIDER": "gemini"},
            clear=True,
        ), patch("google.genai.Client", return_value=fake_client):
            translated, _model = translate_with_gemini_blocks(source_blocks)

        translated_by_id = {block["id"]: block["text"] for block in translated}
        self.assertIn("[PATIENT_NAME]", translated_by_id["patient"])
        self.assertIn("[DOCTOR_NAME]", translated_by_id["doctor"])
        self.assertNotIn("[EMERGENCY_CONTACT]", translated_by_id["patient"] + translated_by_id["doctor"])
        self.assertNotIn("[PATIENT_NAME]", translated_by_id["other"])
        self.assertNotIn("[DOCTOR_NAME]", translated_by_id["other"])

    def test_live_fixture_validation_checks_values_without_inventing_blood_pressure_status(self):
        bp_source = [{"id": "bp", "text": "Blood pressure reading: 120/80 mmHg."}]
        bp_translation = [{"id": "bp", "text": "రక్తపోటు కొలత: 120/80 mmHg."}]
        self.assertEqual(_source_specific_preservation_issues(bp_source, bp_translation), [])

        missing_unit = [{"id": "bp", "text": "రక్తపోటు కొలత: 120/80."}]
        issues = _source_specific_preservation_issues(bp_source, missing_unit)
        self.assertTrue(any("'mmHg'" in issue for issue in issues))

        unsupported_status = [{"id": "bp", "text": "అధిక రక్తపోటు: 120/80 mmHg."}]
        issues = _source_specific_preservation_issues(bp_source, unsupported_status)
        self.assertTrue(any("status absent from the source" in issue for issue in issues))

    def test_gemini_key_selects_gemini_but_never_exposes_key(self):
        sample_key = "synthetic-not-a-real-key"
        with patch.dict(os.environ, {"GEMINI_API_KEY": sample_key}, clear=True):
            settings = get_translation_settings()
        self.assertEqual(settings["provider"], "gemini")
        self.assertTrue(settings["ready"])
        self.assertEqual(settings["model"], DEFAULT_GEMINI_MODEL)
        self.assertNotIn(sample_key, str(settings))

    def test_gemini_external_consent_is_required(self):
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "synthetic-test-key", "CARELINGO_TRANSLATION_PROVIDER": "gemini"},
            clear=True,
        ), patch("app.translate_with_gemini") as translate:
            response = self.client.post("/api/translate", data={})
        self.assertEqual(response.status_code, 428)
        self.assertIn("external translation service", response.json["error"])
        translate.assert_not_called()

    def test_gemini_quota_error_has_safe_diagnostic_and_friendly_message(self):
        sample_key = "synthetic-route-key"
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": sample_key, "CARELINGO_TRANSLATION_PROVIDER": "gemini"},
            clear=True,
        ), patch(
            "app.translate_with_gemini_blocks",
            side_effect=TranslationApiError(
                "synthetic sdk error",
                category="quota_exhausted",
                stage="generate_content",
                diagnostic="sdk_type=FakeAPIError http_status=429 api_status=RESOURCE_EXHAUSTED",
            ),
        ), self.assertLogs("app", level="WARNING") as logs:
            response = self.client.post(
                "/api/translate",
                data={
                    "file": (BytesIO(make_pdf("Fictional report for quota diagnostics.")), "fictional.pdf"),
                    "external_consent": "yes",
                },
                content_type="multipart/form-data",
            )
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json["error_category"], "quota_exhausted")
        self.assertIn("usage limit", response.json["error"])
        self.assertNotIn(sample_key, response.json["error"])
        self.assertIn("http_status=429", "\n".join(logs.output))
        self.assertNotIn("Fictional report for quota diagnostics", "\n".join(logs.output))
        self.assertNotIn(sample_key, "\n".join(logs.output))

    def test_gemini_response_flows_into_download_pdf_with_fixture_output(self):
        english = "Synthetic fictional report: temperature is 38 °C."
        fixture_telugu = "కల్పిత నివేదిక: ఉష్ణోగ్రత 38 °C."
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "synthetic-test-key", "CARELINGO_TRANSLATION_PROVIDER": "gemini"},
            clear=True,
        ), patch("app.translate_with_gemini_blocks", side_effect=lambda blocks: ([{**block, "text": fixture_telugu} for block in blocks], "gemini-3.8-flash")) as translate_blocks:
            response = self.client.post(
                "/api/translate",
                data={
                    "file": (BytesIO(make_pdf(english)), "fictional_synthetic_report.pdf"),
                    "external_consent": "yes",
                },
                content_type="multipart/form-data",
            )
            self.assertEqual(response.status_code, 200)
            result = response.get_json()
            self.assertEqual(result["text"], english)
            self.assertEqual(result["telugu_text"], fixture_telugu)
            self.assertIn("gemini-3.8-flash", result["model"])
            download = self.client.post(
                "/api/download-pdf",
                json={
                    "english_text": result["text"],
                    "telugu_text": result["telugu_text"],
                    "download_token": result["download_token"],
                    "layout_token": result["layout_token"],
                },
            )
            translate_blocks.assert_called_once()
        self.assertEqual(download.status_code, 200)
        self.assertTrue(download.data.startswith(b"%PDF-"))
        with pymupdf.open(stream=download.data, filetype="pdf") as document:
            exported = "\n".join(page.get_text("text") for page in document)
            embedded_telugu_font = any(
                len(font) > 1 and str(font[1]).lower() == "ttf"
                for page in document
                for font in page.get_fonts(full=True)
            )
        self.assertTrue(any("\u0c00" <= char <= "\u0c7f" for char in exported))
        self.assertIn(re.sub(r"\s+", "", fixture_telugu), re.sub(r"\s+", "", exported))
        self.assertTrue(embedded_telugu_font)

    def test_gemini_synthetic_pdf_extraction_preserves_all_fixture_content(self):
        response = self.client.post(
            "/api/extract",
            data={
                "file": (BytesIO(make_synthetic_multisection_report()), "fictional_synthetic_report.pdf")
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        extracted = response.get_json()["text"]
        normalize_whitespace = lambda value: re.sub(r"\s+", " ", value).strip()
        normalized_extracted = normalize_whitespace(extracted)
        for item in REPORT_ITEMS:
            self.assertIn(normalize_whitespace(item["text"]), normalized_extracted)

    def test_gemini_paid_model_name_is_rejected_before_sdk_call(self):
        with patch.dict(
            os.environ,
            {
                "GEMINI_API_KEY": "synthetic-test-key",
                "CARELINGO_TRANSLATION_PROVIDER": "gemini",
                "CARELINGO_GEMINI_MODEL": "gemini-3.8-pro-ultra",
            },
            clear=True,
        ):
            with self.assertRaises(TranslationApiError) as raised:
                translate_with_gemini("A fictional synthetic sentence.")
        self.assertIn("free-tier allowlist", str(raised.exception))

    def test_gemini_http_options_use_finite_timeout_and_no_quota_retry(self):
        from google.genai import types

        options = _gemini_http_options(types)
        self.assertEqual(options.timeout, GEMINI_HTTP_TIMEOUT_MS)
        self.assertEqual(options.retry_options.attempts, 2)
        self.assertNotIn(429, options.retry_options.http_status_codes)
        self.assertEqual(options.retry_options.http_status_codes, GEMINI_RETRYABLE_HTTP_CODES)

    def test_gemini_failure_category_is_sanitized(self):
        class SyntheticQuotaError(Exception):
            code = 429
            status = "RESOURCE_EXHAUSTED"
            message = "quota exceeded for synthetic request; never include this in diagnostics"

        category, diagnostic = _classify_gemini_error(SyntheticQuotaError())
        self.assertEqual(category, "quota_exhausted")
        self.assertIn("sdk_type=SyntheticQuotaError", diagnostic)
        self.assertIn("http_status=429", diagnostic)
        self.assertIn("api_status=RESOURCE_EXHAUSTED", diagnostic)
        self.assertNotIn("quota exceeded", diagnostic)
        self.assertNotIn("synthetic request", diagnostic)

    def test_gemini_model_discovery_is_cached_per_api_key(self):
        model = SimpleNamespace(name="models/gemini-3.8-flash", supported_actions=["generateContent"])

        class FakeModels:
            list_calls = 0
            generation_calls = 0

            def list(self):
                self.list_calls += 1
                return [model]

            def generate_content(self, **_kwargs):
                self.generation_calls += 1
                return SimpleNamespace(text="కల్పిత పరీక్ష", candidates=[])

        class FakeClient:
            def __init__(self):
                self.models = FakeModels()

            def close(self):
                pass

        fake_client = FakeClient()
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "synthetic-cache-key", "CARELINGO_TRANSLATION_PROVIDER": "gemini"},
            clear=True,
        ), patch("google.genai.Client", return_value=fake_client), self.assertLogs("app", level="INFO") as logs:
            first, _ = translate_with_gemini("Fictional report one.")
            second, _ = translate_with_gemini("Fictional report two.")
        self.assertIn("కల్పిత", first)
        self.assertIn("కల్పిత", second)
        self.assertEqual(fake_client.models.list_calls, 1)
        self.assertEqual(fake_client.models.generation_calls, 2)
        joined_logs = "\n".join(logs.output)
        self.assertIn("Gemini model discovery completed", joined_logs)
        self.assertIn("Gemini request completed stage=generate_content", joined_logs)
        self.assertIn("characters=21", joined_logs)
        self.assertNotIn("Fictional report", joined_logs)
        self.assertNotIn("synthetic-cache-key", joined_logs)

    def test_gemini_provider_settings_render_neutral_privacy_notice(self):
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "synthetic-test-key", "CARELINGO_TRANSLATION_PROVIDER": "gemini"},
            clear=True,
        ):
            response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"External AI Translation Service", response.data)
        self.assertIn(b"fictional reports for academic testing", response.data)
        self.assertNotIn(b"Google", response.data)
        self.assertNotIn(b"Gemini", response.data)
        self.assertNotIn(b"gemini-3.8-flash", response.data)
        self.assertNotIn(b"synthetic-test-key", response.data)

    def test_gemini_prompt_requests_simple_telugu_and_preserves_medical_details(self):
        english = (
            "Synthetic report: The patient has no fever. Possible mild headache. "
            "Medicine: Metformin 500 mg twice daily. Blood pressure reading: 120/80 mmHg. Review in 2 weeks."
        )
        _safe_text, protected = _protect_report_values(english)
        markers = {value: marker for marker, value in protected.items()}
        fake_translation = (
            f"కల్పిత నివేదిక: జ్వరం లేదు. తలనొప్పి స్వల్పంగా ఉండవచ్చు. మందు "
            f"{markers['Metformin']} {markers['500 mg']} రోజుకు రెండుసార్లు. "
            f"రక్తపోటు {markers['120/80 mmHg']}. {markers['2']} వారాల తర్వాత మళ్లీ చూడండి."
        )

        class FakeModels:
            def __init__(self):
                self.prompts = []

            def list(self):
                return [SimpleNamespace(name="models/gemini-3.8-flash", supported_actions=["generateContent"])]

            def generate_content(self, **kwargs):
                self.prompts.append(kwargs["contents"])
                return SimpleNamespace(text=fake_translation)

        fake_client = SimpleNamespace(models=FakeModels(), close=lambda: None)
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "synthetic-test-key", "CARELINGO_TRANSLATION_PROVIDER": "gemini"},
            clear=True,
        ), patch("google.genai.Client", return_value=fake_client):
            translated, selected_model = translate_with_gemini(english)

        self.assertEqual(selected_model, "gemini-3.8-flash")
        prompt = fake_client.models.prompts[0]
        for style_rule in (
            "simple, natural standard Telugu",
            "Avoid overly Sanskritized",
            "difficult medical terms",
            "Return only the Telugu translation",
        ):
            self.assertIn(style_rule, prompt)
        for medical_rule in (
            "negation",
            "uncertainty",
            "Do not change medicine names",
            "Do not summarize, omit, add, or infer",
        ):
            self.assertIn(medical_rule, prompt)
        self.assertIn("జ్వరం లేదు", translated)
        self.assertIn("స్వల్పంగా ఉండవచ్చు", translated)
        self.assertIn("రెండు వారాల తర్వాత", translated)
        self.assertNotIn("weeks", translated)
        for protected_value in ("Metformin", "500 mg", "120/80 mmHg"):
            self.assertIn(protected_value, translated)
        self.assertIn("Transliterate proper names from the source into Telugu accurately", prompt)
        self.assertIn("never invent", prompt)
        self.assertIn("Preserve bracketed anonymous placeholders exactly as written", prompt)

    def test_duration_quantity_is_protected_while_unit_remains_translatable(self):
        safe_text, protected = _protect_report_values("Follow-up in 2 weeks; return in 7 days.")
        self.assertIn("weeks", safe_text)
        self.assertIn("days", safe_text)
        self.assertEqual(list(protected.values()), ["2", "7"])
        self.assertNotIn("2 weeks", safe_text)
        self.assertNotIn("7 days", safe_text)
        self.assertEqual(
            _localize_duration_numbers("Follow-up after 2 weeks.", "రెండు వారాల తర్వాత."),
            "రెండు వారాల తర్వాత.",
        )
        self.assertEqual(
            _localize_duration_numbers("Follow-up after 2 weeks.", "2 వారాల తర్వాత."),
            "రెండు వారాల తర్వాత.",
        )
        with self.assertRaises(TranslationApiError):
            _localize_duration_numbers("Follow-up after 2 weeks.", "2 weeks later.")

    def test_gemini_layout_translation_validates_block_ids_and_preserves_medical_values(self):
        source_blocks = [
            {"id": "p001b0001", "page": 0, "bbox": [10, 10, 280, 28], "text": "Finding: no fever.", "font_size": 11, "color": (0, 0, 0), "align": 0},
            {"id": "p001b0002", "page": 0, "bbox": [10, 35, 280, 53], "text": "Medicine: Metformin 500 mg twice daily. Blood pressure reading: 120/80 mmHg.", "font_size": 11, "color": (0, 0, 0), "align": 0},
        ]
        safe_values = [_protect_report_values(block["text"]) for block in source_blocks]
        first = "పరీక్షలో జ్వరం లేదు."
        second = "మందు Metformin 500 mg రోజుకు రెండుసార్లు. రక్తపోటు 120/80 mmHg."
        for marker, value in safe_values[1][1].items():
            second = second.replace(value, marker)
        returned = {"blocks": [{"id": source_blocks[0]["id"], "text": first}, {"id": source_blocks[1]["id"], "text": second}]}
        prompts = []
        configs = []

        class FakeModels:
            def list(self):
                return [SimpleNamespace(name="models/gemini-3.8-flash", supported_actions=["generateContent"])]

            def generate_content(self, **kwargs):
                prompts.append(kwargs["contents"])
                configs.append(kwargs["config"])
                return SimpleNamespace(text=__import__("json").dumps(returned, ensure_ascii=False), candidates=[])

        fake_client = SimpleNamespace(models=FakeModels(), close=lambda: None)
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "synthetic-layout-key", "CARELINGO_TRANSLATION_PROVIDER": "gemini"},
            clear=True,
        ), patch("google.genai.Client", return_value=fake_client):
            translated, model = translate_with_gemini_blocks(source_blocks)

        self.assertEqual(model, "gemini-3.8-flash")
        self.assertEqual([block["id"] for block in translated], [block["id"] for block in source_blocks])
        self.assertIn("జ్వరం లేదు", translated[0]["text"])
        self.assertIn("Metformin 500 mg", translated[1]["text"])
        self.assertIn("120/80 mmHg", translated[1]["text"])
        self.assertIn("Return only a JSON object with a blocks array", prompts[0])
        self.assertEqual(configs[0].response_mime_type, "application/json")

    def test_simple_telugu_instructions_are_repeated_for_every_long_report_chunk(self):
        english = "Synthetic source sentence. " * 300
        prompts = []

        class FakeModels:
            def list(self):
                return [SimpleNamespace(name="models/gemini-3.8-flash", supported_actions=["generateContent"])]

            def generate_content(self, **kwargs):
                prompts.append(kwargs["contents"])
                return SimpleNamespace(text="తెలుగు నమూనా.")

        fake_client = SimpleNamespace(models=FakeModels(), close=lambda: None)
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "synthetic-test-key", "CARELINGO_TRANSLATION_PROVIDER": "gemini"},
            clear=True,
        ), patch("google.genai.Client", return_value=fake_client):
            translated, _model = translate_with_gemini(english)

        self.assertGreater(len(prompts), 1)
        self.assertTrue(all(GEMINI_TRANSLATION_INSTRUCTIONS in prompt for prompt in prompts))
        self.assertTrue(all("ENGLISH SOURCE CHUNK:" in prompt for prompt in prompts))
        self.assertTrue(any("\u0c00" <= char <= "\u0c7f" for char in translated))


if __name__ == "__main__":
    unittest.main()
