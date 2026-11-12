"""Flask app for the CareLingo Medical Report Translator project."""

from flask import Flask, jsonify, render_template, request, send_file
from werkzeug.exceptions import RequestEntityTooLarge

import hashlib
import hmac
import io
import logging
import os
import secrets
import threading
import time

import pymupdf
from pdf_export import PdfExportError, create_patient_pdf, extract_pdf_layout
from translation_service import TranslationError, translate_report
from translation_api import (
    TranslationApiError,
    get_translation_settings,
    translate_with_gemini,
    translate_with_gemini_blocks,
    translate_with_google,
)


app = Flask(__name__)
app.logger.setLevel(logging.INFO)
secret_key_from_environment = os.environ.get("SECRET_KEY")
app.secret_key = secret_key_from_environment.encode("utf-8") if secret_key_from_environment else secrets.token_bytes(32)
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 500
SOURCE_PDF_CACHE_TTL_SECONDS = 900
SOURCE_PDF_CACHE_MAX_ITEMS = 3
_source_pdf_cache = {}
_source_pdf_cache_lock = threading.Lock()
# Leave a little room for multipart/form-data headers while still enforcing
# the exact 10 MB limit on the uploaded file itself in the route below.
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_BYTES + (256 * 1024)


@app.get("/")
def home():
    """Show the project homepage."""
    settings = get_translation_settings()
    public_settings = {
        "external": bool(settings.get("external")),
        "ready": bool(settings.get("ready")),
        "provider_valid": settings.get("provider") != "invalid",
        "label": "External AI Translation Service" if settings.get("external") else "Translation Service",
    }
    return render_template("index.html", translation_settings=public_settings)


@app.errorhandler(RequestEntityTooLarge)
def handle_request_too_large(_error):
    """Return a friendly JSON error when the total request is too large."""
    return jsonify(error="This upload is too large. Please choose a PDF under 10 MB."), 413


class UploadError(Exception):
    """A safe, user-facing error while validating or reading an upload."""

    def __init__(self, message, status_code=400):
        super().__init__(message)
        self.status_code = status_code


def _extract_uploaded_pdf_with_layout(uploaded_file):
    """Read once, then extract text and layout while keeping source bytes in memory."""
    if uploaded_file is None or not uploaded_file.filename:
        raise UploadError("Choose a report before continuing.")

    validation_started = time.perf_counter()
    pdf_bytes = b""
    try:
        filename = uploaded_file.filename
        extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        if extension in {"jpg", "jpeg", "png"}:
            raise UploadError("Image OCR is not available yet. It will be added in a later stage.", 415)
        if extension != "pdf":
            raise UploadError("Please choose a PDF file. This stage can read PDFs only.", 415)
        pdf_bytes = uploaded_file.stream.read(MAX_FILE_BYTES + 1)
        if len(pdf_bytes) > MAX_FILE_BYTES:
            raise UploadError("This file is larger than 10 MB. Please choose a smaller PDF.", 413)
        if not pdf_bytes:
            raise UploadError("This file is empty. Please choose a PDF with content.")
        if not pdf_bytes.startswith(b"%PDF-"):
            raise UploadError("This file does not look like a valid PDF. Please choose a readable PDF.", 415)
    except (OSError, ValueError):
        raise UploadError("We couldn't receive this upload. Please try again.") from None
    finally:
        try:
            uploaded_file.close()
        except OSError:
            pass
        app.logger.info(
            "PDF upload validation elapsed_ms=%d bytes=%d",
            int((time.perf_counter() - validation_started) * 1000),
            len(pdf_bytes),
        )

    open_started = time.perf_counter()
    open_elapsed_ms = 0
    extraction_elapsed_ms = 0
    page_count = 0
    extracted_text = ""
    blocks = []
    try:
        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        open_elapsed_ms = int((time.perf_counter() - open_started) * 1000)
        with document:
            if document.needs_pass:
                raise UploadError("This PDF is password-protected. Please upload an unlocked copy.", 422)
            page_count = len(document)
            if page_count < 1:
                raise UploadError("This PDF does not contain any pages. Please upload a readable report.", 422)
            if page_count > MAX_PDF_PAGES:
                raise UploadError(
                    f"This PDF has too many pages for the demo. Please upload a report with no more than {MAX_PDF_PAGES} pages.",
                    413,
                )
            extraction_started = time.perf_counter()
            extracted_text, _layout_page_count, blocks = extract_pdf_layout(document)
            extraction_elapsed_ms = int((time.perf_counter() - extraction_started) * 1000)
    except UploadError:
        raise
    except PdfExportError as error:
        raise UploadError(str(error), 422) from None
    except Exception as error:
        app.logger.warning("PDF text extraction failed (%s)", type(error).__name__)
        raise UploadError("We couldn't read this PDF. Try opening it and saving a new PDF copy.", 422) from None
    finally:
        app.logger.info(
            "PDF processing pages=%d characters=%d open_ms=%d extraction_ms=%d",
            page_count,
            len(extracted_text),
            open_elapsed_ms,
            extraction_elapsed_ms,
        )

    if not extracted_text:
        raise UploadError(
            "We couldn't find selectable text in this PDF. It may be scanned; OCR support is a later project stage.",
            422,
        )
    return extracted_text, page_count, pdf_bytes, blocks


def extract_uploaded_pdf(uploaded_file):
    """Compatibility helper returning just selectable text and page count."""
    extracted_text, page_count, _pdf_bytes, _blocks = _extract_uploaded_pdf_with_layout(uploaded_file)
    return extracted_text, page_count


def _cache_source_pdf(pdf_bytes, blocks, english_text, page_count):
    """Keep a few short-lived source PDFs in process memory for download only."""
    now = time.monotonic()
    token = secrets.token_urlsafe(32)
    with _source_pdf_cache_lock:
        expired = [key for key, value in _source_pdf_cache.items() if now - value["created"] > SOURCE_PDF_CACHE_TTL_SECONDS]
        for key in expired:
            _source_pdf_cache.pop(key, None)
        while len(_source_pdf_cache) >= SOURCE_PDF_CACHE_MAX_ITEMS:
            oldest = min(_source_pdf_cache, key=lambda key: _source_pdf_cache[key]["created"])
            _source_pdf_cache.pop(oldest, None)
        _source_pdf_cache[token] = {
            "pdf_bytes": pdf_bytes,
            "blocks": blocks,
            "english_text": english_text,
            "page_count": page_count,
            "created": now,
        }
    return token


def _get_source_pdf(token):
    if not isinstance(token, str) or not token:
        return None
    now = time.monotonic()
    with _source_pdf_cache_lock:
        item = _source_pdf_cache.get(token)
        if item and now - item["created"] <= SOURCE_PDF_CACHE_TTL_SECONDS:
            return item
        _source_pdf_cache.pop(token, None)
    return None


@app.post("/api/extract")
def extract_pdf_text():
    """Extract selectable text from a PDF without saving the report to disk."""
    try:
        extracted_text, page_count, pdf_bytes, blocks = _extract_uploaded_pdf_with_layout(request.files.get("file"))
    except UploadError as error:
        return jsonify(error=str(error)), error.status_code

    layout_token = _cache_source_pdf(pdf_bytes, blocks, extracted_text, page_count)

    return jsonify(
        text=extracted_text,
        pages=page_count,
        characters=len(extracted_text),
        extraction_token=_extraction_token(extracted_text, page_count),
        layout_token=layout_token,
        layout_blocks=[
            {
                "id": block["id"],
                "text": block["text"],
                "page": block["page"],
                "bbox": block["bbox"],
                "table_cell": block.get("table_cell"),
                "bold": block.get("bold", False),
            }
            for block in blocks
        ],
        translation_available=False,
        message="English text extracted. Telugu translation is the next stage; no translation has been generated.",
    )


def _download_token(english_text, telugu_text, layout_token=""):
    """Sign the exact successful translation without storing report text."""
    payload = (english_text + "\0" + telugu_text + "\0" + layout_token).encode("utf-8")
    return hmac.new(app.secret_key, hashlib.sha256(payload).digest(), hashlib.sha256).hexdigest()


def _extraction_token(english_text, page_count):
    """Sign extracted text and its page count without retaining report contents."""
    payload = f"extract-v1\0{page_count}\0{english_text}".encode("utf-8")
    return hmac.new(app.secret_key, hashlib.sha256(payload).digest(), hashlib.sha256).hexdigest()


def _translation_preflight(settings, external_consent):
    if settings["provider"] == "invalid":
        return "The Translation Service is not configured correctly. Please check the app setup.", 503
    if settings["provider"] in {"google_v2", "gemini"}:
        if not settings["ready"]:
            return "The External AI Translation Service is not ready. Please check the app's translation-service setup.", 503
        if external_consent != "yes":
            return "Please confirm that you agree to send this report's extracted English text to the external translation service.", 428
    return None


def _translation_error_message(category):
    messages = {
        "quota_exhausted": "The External AI Translation Service has reached a usage limit. Wait before trying again.",
        "rate_limited": "The External AI Translation Service is busy. Wait a moment before trying again.",
        "timeout": "The External AI Translation Service took too long to respond. Your extracted English text is kept so you can retry.",
        "network_error": "The app could not reach the External AI Translation Service. Check the network and retry.",
        "model_unavailable": "The configured Translation Service model is not currently available. Check the app setup and retry.",
        "authentication_or_permission": "The External AI Translation Service could not authorize the request. Check the server configuration.",
        "invalid_request": "The External AI Translation Service rejected the request. Try a shorter report.",
        "service_unavailable": "The External AI Translation Service is temporarily unavailable. Try again shortly.",
        "response_truncated": "The translation response was incomplete. No partial Telugu result was shown.",
        "value_preservation": "The translation service could not safely preserve all important medical values. The result was withheld.",
        "invalid_response": "The translation service did not return a usable Telugu result. No translation was shown.",
        "empty_response": "The translation service returned an empty result. No translation was shown.",
        "report_too_long": "This report is longer than the demo can translate reliably in one request. No text was omitted; please use a shorter fictional report.",
        "input_too_long": "This report is longer than the demo's translation limit. No text was omitted.",
    }
    return messages.get(
        category,
        "The configured Translation Service could not complete this report. No Telugu result was shown. Please check the service setup or try again.",
    )


def _translate_english_text(english_text, page_count, settings, layout_token=None):
    started = time.perf_counter()
    if len(english_text) > 50000:
        return jsonify(error="This report is too long for the demo's translation limit. Please try a shorter report."), 413

    source_record = _get_source_pdf(layout_token) if layout_token else None
    if layout_token and (
        source_record is None
        or source_record["english_text"] != english_text
        or source_record["page_count"] != page_count
    ):
        return jsonify(error="The original report layout is no longer available. Upload the PDF again before translating."), 410

    translated_blocks = None
    try:
        if source_record:
            source_blocks = source_record["blocks"]
            if settings["provider"] == "gemini":
                translated_blocks, model_name = translate_with_gemini_blocks(source_blocks)
            elif settings["provider"] == "google_v2":
                translated_blocks = [{**block, "text": translate_with_google(block["text"])} for block in source_blocks]
                model_name = "Google Cloud Translation Basic v2"
            else:
                # Each section still passes through the local model's RAM guard.
                translated_blocks = [{**block, "text": translate_report(block["text"])} for block in source_blocks]
                model_name = "IndicTrans2 distilled 200M · local CPU ONNX INT8"
            telugu_text = "\n".join(block["text"] for block in translated_blocks)
            with _source_pdf_cache_lock:
                if layout_token in _source_pdf_cache:
                    _source_pdf_cache[layout_token]["translated_blocks"] = translated_blocks
                    _source_pdf_cache[layout_token]["telugu_text"] = telugu_text
        elif settings["provider"] == "gemini":
            telugu_text, model_name = translate_with_gemini(english_text)
        elif settings["provider"] == "google_v2":
            telugu_text = translate_with_google(english_text)
            model_name = "Google Cloud Translation Basic v2"
        else:
            telugu_text = translate_report(english_text)
            model_name = "IndicTrans2 distilled 200M · local CPU ONNX INT8"
    except TranslationApiError as error:
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        diagnostic = error.diagnostic or f"sdk_type={type(error.__cause__).__name__ if error.__cause__ else type(error).__name__}"
        app.logger.warning(
            "Translation failed stage=%s category=%s %s pages=%d characters=%d elapsed_ms=%d",
            error.stage,
            error.category,
            diagnostic,
            page_count,
            len(english_text),
            elapsed_ms,
        )
        status_code = 413 if error.category in {"report_too_long", "input_too_long"} else 503
        return jsonify(
            error=_translation_error_message(error.category),
            error_category=error.category,
            text=english_text,
            pages=page_count,
            translation_available=False,
        ), status_code
    except TranslationError as error:
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        app.logger.warning(
            "Translation failed stage=local_translation category=local_model_failure error_type=%s pages=%d characters=%d elapsed_ms=%d",
            type(error).__name__,
            page_count,
            len(english_text),
            elapsed_ms,
        )
        return jsonify(
            error="The configured Translation Service could not complete this report. No Telugu result was shown. Please check the service setup or try again.",
            error_category="local_model_failure",
            text=english_text,
            pages=page_count,
            translation_available=False,
        ), 503
    except Exception as error:
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        app.logger.warning(
            "Translation failed stage=unexpected category=internal_error error_type=%s pages=%d characters=%d elapsed_ms=%d",
            type(error).__name__,
            page_count,
            len(english_text),
            elapsed_ms,
        )
        return jsonify(
            error="The configured Translation Service could not finish this report. Please try again with a shorter report.",
            error_category="internal_error",
            text=english_text,
            pages=page_count,
            translation_available=False,
        ), 502

    if not telugu_text or not any("\u0c00" <= char <= "\u0c7f" for char in telugu_text):
        return jsonify(
            error="The configured Translation Service did not return readable Telugu text. No translation was saved.",
            error_category="invalid_response",
        ), 502

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    app.logger.info(
        "Translation complete pages=%d characters=%d elapsed_ms=%d",
        page_count,
        len(english_text),
        elapsed_ms,
    )
    preview_blocks = []
    if source_record and translated_blocks:
        for source_block, translated_block in zip(source_record["blocks"], translated_blocks):
            preview_blocks.append({
                "id": source_block["id"],
                "english": source_block["text"],
                "telugu": translated_block["text"],
                "page": source_block["page"],
                "bbox": source_block["bbox"],
                "table_cell": source_block.get("table_cell"),
                "bold": source_block.get("bold", False),
            })

    return jsonify(
        text=english_text,
        telugu_text=telugu_text,
        preview_blocks=preview_blocks,
        pages=page_count,
        characters=len(english_text),
        translation_available=True,
        model=f"{model_name} · external service" if settings["provider"] in {"google_v2", "gemini"} else model_name,
        download_token=_download_token(english_text, telugu_text, layout_token or ""),
        layout_token=layout_token,
        message=(
            "AI-powered English-to-Telugu Translation is complete using the configured Translation Service. "
            + "Please compare important values and medicine details with the English report. "
            "This academic translation may contain errors and is not medical advice."
        ),
    )


@app.post("/api/translate")
def translate_pdf():
    """Backward-compatible single-request PDF extraction and translation route."""
    settings = get_translation_settings()
    failure = _translation_preflight(settings, request.form.get("external_consent"))
    if failure:
        message, status_code = failure
        return jsonify(error=message), status_code

    try:
        english_text, page_count, pdf_bytes, blocks = _extract_uploaded_pdf_with_layout(request.files.get("file"))
    except UploadError as error:
        return jsonify(error=str(error)), error.status_code

    layout_token = _cache_source_pdf(pdf_bytes, blocks, english_text, page_count)
    return _translate_english_text(english_text, page_count, settings, layout_token)


@app.post("/api/translate-extracted")
def translate_extracted_text():
    """Translate text already extracted by this server without reopening the PDF."""
    settings = get_translation_settings()
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="We could not read the translation request. Please try again."), 400
    failure = _translation_preflight(settings, data.get("external_consent"))
    if failure:
        message, status_code = failure
        return jsonify(error=message), status_code

    english_text = data.get("text")
    page_count = data.get("pages")
    token = data.get("extraction_token")
    layout_token = data.get("layout_token")
    if not isinstance(english_text, str) or not english_text.strip():
        return jsonify(error="No extracted English text is available. Upload the report again."), 400
    if not isinstance(page_count, int) or isinstance(page_count, bool) or page_count < 1 or page_count > 10000:
        return jsonify(error="The extracted report page count is invalid. Upload the report again."), 400
    if not isinstance(token, str) or not hmac.compare_digest(token, _extraction_token(english_text, page_count)):
        return jsonify(error="The extracted report is no longer verified. Upload the report again."), 403
    if len(english_text) > 50000:
        return _translate_english_text(english_text, page_count, settings)
    if not isinstance(layout_token, str) or not layout_token:
        return jsonify(error="The original PDF layout token is missing. Upload the report again before translating."), 400
    source_record = _get_source_pdf(layout_token)
    if source_record is None or source_record["english_text"] != english_text or source_record["page_count"] != page_count:
        return jsonify(error="The original report layout is no longer available. Upload the PDF again before translating."), 410
    return _translate_english_text(english_text, page_count, settings, layout_token)


@app.post("/api/download-pdf")
def download_telugu_pdf():
    """Create a patient PDF in memory for a translation signed by this app."""
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return jsonify(error="We couldn't read the PDF download request. Please translate the report again."), 400
    english_text = data.get("english_text")
    telugu_text = data.get("telugu_text")
    token = data.get("download_token")
    layout_token = data.get("layout_token")
    if not all(isinstance(value, str) and value.strip() for value in (english_text, telugu_text, token, layout_token)):
        return jsonify(error="Translate a report first, then try the download again."), 400
    if len(english_text) > 50000 or len(telugu_text) > 100000:
        return jsonify(error="This report is too long to create a PDF in the demo."), 413
    if not any("\u0c00" <= char <= "\u0c7f" for char in telugu_text):
        return jsonify(error="A real Telugu translation is required before creating a PDF."), 400
    expected_token = _download_token(english_text, telugu_text, layout_token)
    if not hmac.compare_digest(token, expected_token):
        return jsonify(error="This translation is no longer available. Translate the report again before downloading."), 403

    source_record = _get_source_pdf(layout_token)
    if source_record is None:
        return jsonify(error="The original PDF layout expired. Upload the report again to create a layout-preserving download."), 410
    if source_record["english_text"] != english_text or source_record.get("telugu_text") != telugu_text:
        return jsonify(error="The downloaded report does not match the translated preview. Translate the current report again."), 403
    translated_blocks = source_record.get("translated_blocks")
    if not translated_blocks:
        return jsonify(error="A complete Telugu translation is required before creating the PDF."), 400

    try:
        pdf_bytes = create_patient_pdf(source_record["pdf_bytes"], translated_blocks)
    except PdfExportError as error:
        return jsonify(error=str(error)), 503
    except Exception as error:
        app.logger.warning("PDF creation failed (%s)", type(error).__name__)
        return jsonify(error="We couldn't create the PDF. Please try again."), 500
    return send_file(
        io.BytesIO(pdf_bytes),
        mimetype="application/pdf",
        as_attachment=True,
        download_name="CareLingo_Telugu_Report.pdf",
    )


if __name__ == "__main__":
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
        debug=os.environ.get("FLASK_DEBUG", "0") == "1",
    )
