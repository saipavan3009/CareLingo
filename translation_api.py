"""Opt-in cloud translation adapters for Google Cloud and Gemini.

This module makes outbound requests only for the configured provider after the
user has consented for the current report. Credentials stay in the Flask
process environment and are never returned to the browser.
"""

from __future__ import annotations

import json
import hashlib
import logging
import os
import re
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


GOOGLE_TRANSLATE_URL = "https://translation.googleapis.com/language/translate/v2"
GOOGLE_MAX_CHUNK_CHARS = 4500  # Google recommends requests around 5,000 characters.
MAX_REPORT_CHARS = 50000
GEMINI_HTTP_TIMEOUT_MS = 30000
GEMINI_MODEL_CACHE_TTL_SECONDS = 600
GEMINI_RETRY_ATTEMPTS = 2
GEMINI_RETRYABLE_HTTP_CODES = [408, 500, 502, 503, 504]
GEMINI_MAX_REPORT_CHUNKS = 3
GEMINI_FREE_TIER_MODELS = frozenset({
    "gemini-3.8-flash",
    "gemini-3.1-flash-lite",
})
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
GEMINI_TRANSLATION_INSTRUCTIONS = """Translate every part of the English medical report into clear, simple, natural standard Telugu for ordinary Telugu-speaking patients and their families.

TELUGU STYLE
- Use commonly spoken, professionally appropriate Telugu written in Telugu script.
- Prefer familiar words and short, readable sentences. Avoid overly Sanskritized, literary, archaic, stiff, or word-for-word phrasing.
- Keep the tone respectful and professional; do not use slang, jokes, or casual language.
- Explain difficult medical terms in familiar Telugu. When a clear Telugu equivalent may confuse the reader, include the English medical term in parentheses.
- Translate ordinary report labels and familiar medical phrases naturally; for example, translate "Blood pressure" as "రక్తపోటు".
- Transliterate proper names from the source into Telugu accurately when appropriate; preserve identity, and never invent, translate into an unrelated word, or substitute a name. Preserve bracketed anonymous placeholders exactly as written.
- Translate ordinary duration units into Telugu while preserving the stated quantity exactly. Write common whole-number durations in natural Telugu words when appropriate; for example, "2 weeks" as "రెండు వారాలు" and "after 2 weeks" as "రెండు వారాల తర్వాత". Do not leave "weeks" in English when Telugu wording is clear.
- Preserve headings, paragraph breaks, lists, and report order where possible.
- Examples of the desired level of simplicity: say "కొద్దిగా తలనొప్పి ఉంది" for a mild headache; prefer "శరీర ఉష్ణోగ్రత" where that is natural; say "ఎలాంటి వ్యాధి నిర్ధారణ నమోదు కాలేదు" for no diagnosis recorded. Adapt these examples only when they match the source; never insert them as new report content.

MEDICAL FIDELITY
- Translate every sentence and retain every finding and instruction. Do not summarize, omit, add, or infer information.
- Preserve the exact meaning of diagnoses, symptoms, positive and negative findings, negation, uncertainty, possibility, severity, and time references.
- Preserve every placeholder token exactly as written. These placeholders stand for source-specific proper names, medicine names, numbers, dates, dosages, units, and measurements; do not translate, alter, omit, duplicate, or move a placeholder into a different clinical statement. A duration's quantity is protected, while its ordinary time unit may be translated into Telugu as described above.
- Do not change medicine names, dosages, numbers, dates, units, measurements, or durations. Do not simplify a medical instruction in a way that changes what the reader is told to do.
- If the source is ambiguous, keep its uncertainty in the Telugu wording. Do not guess or add medical advice.
- This is one consecutive chunk of a report. Translate only the supplied source chunk; do not invent context, an introduction, a conclusion, or transitions to missing text.

Return only the Telugu translation. Do not include commentary or a separate explanation."""


class TranslationApiError(RuntimeError):
    """Safe provider errors that do not expose credentials or report text."""

    def __init__(
        self,
        message: str,
        *,
        category: str = "provider_error",
        stage: str = "translation",
        diagnostic: str = "",
    ):
        super().__init__(message)
        self.category = category
        self.stage = stage
        self.diagnostic = diagnostic


_translation_logger = logging.getLogger("app.translation")
_translation_logger.setLevel(logging.INFO)
_gemini_model_cache: dict[str, tuple[float, frozenset[str]]] = {}
_gemini_model_cache_lock = threading.Lock()


def _clear_gemini_model_cache() -> None:
    """Clear process-local model metadata cache (used by isolated tests)."""
    with _gemini_model_cache_lock:
        _gemini_model_cache.clear()


def _classify_gemini_error(error: Exception) -> tuple[str, str]:
    """Return a safe category and metadata-only diagnostic for an SDK error."""
    error_type = type(error).__name__
    code = getattr(error, "code", None)
    response = getattr(error, "response", None)
    response_code = getattr(response, "status_code", None)
    if not isinstance(code, int):
        code = response_code if isinstance(response_code, int) else None
    status = getattr(error, "status", None)
    safe_status = status if isinstance(status, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,40}", status) else ""
    private_message = getattr(error, "message", "") or ""
    message_for_classification = str(private_message).lower()
    type_for_classification = error_type.lower()

    if code == 429:
        category = "quota_exhausted" if "quota" in message_for_classification or "resource_exhausted" in str(status).lower() else "rate_limited"
    elif code in {408, 504} or "timeout" in type_for_classification or "timed out" in message_for_classification:
        category = "timeout"
    elif code in {401, 403}:
        category = "authentication_or_permission"
    elif code == 404:
        category = "model_unavailable"
    elif code == 400:
        category = "invalid_request"
    elif code in {500, 502, 503}:
        category = "service_unavailable"
    elif any(token in type_for_classification for token in ("connect", "network", "urlerror", "connection")):
        category = "network_error"
    elif code is not None:
        category = "api_error"
    else:
        category = "sdk_or_network_error"

    diagnostic = f"sdk_type={error_type}"
    if code is not None:
        diagnostic += f" http_status={code}"
    if safe_status:
        diagnostic += f" api_status={safe_status}"
    return category, diagnostic


def _gemini_http_options(types, timeout_ms: int = GEMINI_HTTP_TIMEOUT_MS):
    """Use bounded requests and one retry only for transient non-quota errors."""
    return types.HttpOptions(
        timeout=timeout_ms,
        retry_options=types.HttpRetryOptions(
            attempts=GEMINI_RETRY_ATTEMPTS,
            initial_delay=0.5,
            max_delay=1.0,
            jitter=0.0,
            http_status_codes=GEMINI_RETRYABLE_HTTP_CODES,
        ),
    )


def get_translation_settings() -> dict[str, object]:
    """Return public mode status without revealing any credential value."""
    configured_provider = os.environ.get("CARELINGO_TRANSLATION_PROVIDER", "").strip().lower()
    if configured_provider:
        provider = configured_provider
    elif os.environ.get("GEMINI_API_KEY", "").strip():
        # A configured Gemini key expresses setup intent, but outbound requests
        # still require the user to approve each report in the page.
        provider = "gemini"
    elif os.environ.get("GOOGLE_CLOUD_TRANSLATE_API_KEY", "").strip():
        provider = "google_v2"
    else:
        provider = "local"
    if provider == "local":
        return {
            "provider": "local",
            "ready": True,
            "external": False,
            "label": "Local IndicTrans2 model",
        }
    if provider in {"google", "google_v2"}:
        configured = bool(os.environ.get("GOOGLE_CLOUD_TRANSLATE_API_KEY", "").strip())
        return {
            "provider": "google_v2",
            "ready": configured,
            "external": True,
            "label": "Google Cloud Translation Basic (online)",
        }
    if provider == "gemini":
        key_configured = bool(os.environ.get("GEMINI_API_KEY", "").strip())
        selected_model = os.environ.get("CARELINGO_GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
        model_allowed = selected_model in GEMINI_FREE_TIER_MODELS
        return {
            "provider": "gemini",
            "ready": key_configured and model_allowed,
            "external": True,
            "label": f"Google Gemini · {selected_model}",
            "model": selected_model,
            "model_allowed": model_allowed,
            "external_notice": (
                "This sends the extracted English text to Google Gemini. On AI Studio Free Tier, "
                "submitted content may be used to improve Google products. Use fictional demo text only."
            ),
        }
    return {
        "provider": "invalid",
        "ready": False,
        "external": False,
        "label": "Unsupported translation provider setting",
    }


def _protect_report_values(text: str) -> tuple[str, dict[str, str]]:
    """Mask protected medical values and anonymous placeholders, leaving durations translatable."""
    protected: dict[str, str] = {}
    number_or_unit = re.compile(
        r"(?<![A-Za-z0-9])(?:"
        r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
        r"\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]{3,9}\s+\d{2,4}|"
        r"[A-Za-z]{3,9}\s+\d{1,2}(?:st|nd|rd|th)?[,]?\s+\d{2,4}|"
        r"\d+(?:\.\d+)?(?:\s*(?:[-–/]|to)\s*\d+(?:\.\d+)?)?"
        r"(?:\s*(?:%|°?\s?[CF]|mg\s*/\s*dL|mmol\s*/\s*L|"
        r"g\s*/\s*dL|mEq\s*/\s*L|bpm|mmHg|mcg|μg|mg|grams?|kg|ml|mL|L|"
        r"units?))?"
        r")(?![A-Za-z0-9])",
        re.IGNORECASE,
    )

    def new_marker(value: str) -> str:
        marker = f"ZXQCAREVAL{len(protected) + 1:04d}QXZ"
        protected[marker] = value
        return marker

    safe_text = number_or_unit.sub(lambda match: new_marker(match.group(0)), text)
    medicine_label = re.compile(
        r"(?im)(\b(?:medicine|medication|drug|prescription|rx)\s*:\s*)"
        r"(?!take\b|continue\b|start\b|stop\b)([A-Za-z][A-Za-z0-9-]{2,})"
    )
    safe_text = medicine_label.sub(
        lambda match: match.group(1) + new_marker(match.group(2)), safe_text
    )
    placeholder = re.compile(r"\[[A-Z][A-Z0-9_]*\]")
    safe_text = placeholder.sub(lambda match: new_marker(match.group(0)), safe_text)
    return safe_text, protected


_TELUGU_DURATION_NUMBERS = {
    1: "ఒక", 2: "రెండు", 3: "మూడు", 4: "నాలుగు", 5: "ఐదు",
    6: "ఆరు", 7: "ఏడు", 8: "ఎనిమిది", 9: "తొమ్మిది", 10: "పది",
    11: "పదకొండు", 12: "పన్నెండు", 13: "పదమూడు", 14: "పద్నాలుగు",
    15: "పదిహేను", 16: "పదహారు", 17: "పదిహేడు", 18: "పద్దెనిమిది",
    19: "పంతొమ్మిది", 20: "ఇరవై",
}
_DURATION_TELUGU_STEMS = {
    "day": r"రోజ",
    "week": r"వార",
    "month": r"నెల",
    "year": r"(?:సంవత్సర|ఏడాది|ఏళ)",
}


def _localize_duration_numbers(source_text: str, translated_text: str) -> str:
    """Render protected small duration counts as Telugu words beside Telugu units."""
    duration_pattern = re.compile(r"(?<![A-Za-z0-9])(\d{1,2})\s+(days?|weeks?|months?|years?)\b", re.IGNORECASE)
    for match in duration_pattern.finditer(source_text):
        value = int(match.group(1))
        word = _TELUGU_DURATION_NUMBERS.get(value)
        if not word:
            continue
        unit = match.group(2).lower().rstrip("s")
        unit_stem = _DURATION_TELUGU_STEMS[unit]
        translated_unit = re.compile(rf"(?:{unit_stem})")
        digit_before_unit = re.compile(rf"(?<!\d){value}(?=\s*{unit_stem})")
        translated_text, converted = digit_before_unit.subn(word, translated_text, count=1)
        if not converted and not re.search(rf"{re.escape(word)}\s*{unit_stem}", translated_text):
            raise TranslationApiError(
                "The translation service did not preserve and translate a report duration clearly. No Telugu result was shown.",
                category="duration_preservation",
                stage="response_validation",
            )
        # If the provider left a source-language duration unit behind, do not
        # silently present that phrase as reader-friendly Telugu.
        if re.search(rf"\b{re.escape(match.group(2))}\b", translated_text, re.IGNORECASE):
            raise TranslationApiError(
                "The translation service left a report duration untranslated. No Telugu result was shown.",
                category="duration_untranslated",
                stage="response_validation",
            )
    return translated_text


def _split_text(text: str, limit: int = GOOGLE_MAX_CHUNK_CHARS) -> list[tuple[str, str]]:
    """Split at whitespace near the limit and retain the original separator."""
    result: list[tuple[str, str]] = []
    start = 0
    while len(text) - start > limit:
        end = start + limit
        cut = max(text.rfind("\n", start, end), text.rfind(" ", start, end))
        if cut <= start:
            cut = end
            separator = ""
        else:
            separator = text[cut] if cut < len(text) else ""
        result.append((text[start:cut], separator))
        start = cut + len(separator)
    if start < len(text):
        result.append((text[start:], ""))
    return result


def _translate_chunk(text: str, api_key: str) -> str:
    body = json.dumps(
        {"q": text, "source": "en", "target": "te", "format": "text"},
        ensure_ascii=False,
    ).encode("utf-8")
    request = Request(
        GOOGLE_TRANSLATE_URL,
        data=body,
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "X-Goog-Api-Key": api_key,
            "User-Agent": "CareLingo-College-Demo",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=20) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise TranslationApiError(
            "Google Cloud Translation could not complete the request. Check the API setup, network, and quota, then try again."
        ) from None
    try:
        translated = payload["data"]["translations"][0]["translatedText"]
    except (KeyError, IndexError, TypeError):
        raise TranslationApiError(
            "The translation provider returned an unreadable response. No Telugu result was shown."
        ) from None
    if not isinstance(translated, str) or not translated.strip():
        raise TranslationApiError("The translation provider returned empty text. No Telugu result was shown.")
    return translated


def translate_with_google(text: str) -> str:
    """Translate English text via Google only after the caller checks consent."""
    settings = get_translation_settings()
    if settings["provider"] != "google_v2":
        raise TranslationApiError("Google translation is not the selected provider.")
    api_key = os.environ.get("GOOGLE_CLOUD_TRANSLATE_API_KEY", "").strip()
    if not api_key:
        raise TranslationApiError(
            "Google Cloud Translation is selected but no API key is configured. Set GOOGLE_CLOUD_TRANSLATE_API_KEY in this PowerShell session."
        )
    if not text.strip():
        raise TranslationApiError("There is no readable English text to translate.")
    if len(text) > MAX_REPORT_CHARS:
        raise TranslationApiError("This report is too long for the local demo's translation limit.")

    protected_text, protected_values = _protect_report_values(text)
    pieces = _split_text(protected_text)
    translated = []
    for chunk, separator in pieces:
        if not chunk.strip():
            translated.append(chunk + separator)
            continue
        translated.append(_translate_chunk(chunk, api_key) + separator)

    result = "".join(translated)
    for marker, original in protected_values.items():
        number = int(re.search(r"\d+", marker).group(0))
        marker_pattern = re.compile(
            rf"ZXQ\s*CARE\s*VAL\s*0*{number}\s*QXZ", re.IGNORECASE
        )
        result, count = marker_pattern.subn(lambda _match: original, result)
        if count != 1:
            raise TranslationApiError(
                "The translation service did not preserve every protected medical value or medicine name. The result was withheld."
            )
    result = _localize_duration_numbers(text, result)
    if not any("\u0c00" <= char <= "\u0c7f" for char in result):
        raise TranslationApiError("The translation provider did not return Telugu script. No result was shown.")
    return result.strip()


def _normalize_gemini_model_name(name: str | None) -> str:
    if not name:
        return ""
    return name.removeprefix("models/").strip()


def _supported_free_gemini_models(client, api_key: str) -> set[str]:
    """Return the API-key's approved models, cached briefly to avoid repeat calls."""
    cache_key = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    now = time.monotonic()
    with _gemini_model_cache_lock:
        cached = _gemini_model_cache.get(cache_key)
        if cached and now - cached[0] < GEMINI_MODEL_CACHE_TTL_SECONDS:
            _translation_logger.info("Gemini model discovery cache hit")
            return set(cached[1])

        started = time.perf_counter()
        try:
            available = set()
            for model in client.models.list():
                name = _normalize_gemini_model_name(getattr(model, "name", None))
                actions = getattr(model, "supported_actions", None) or []
                normalized_actions = {str(action).lower() for action in actions}
                if name in GEMINI_FREE_TIER_MODELS and "generatecontent" in normalized_actions:
                    available.add(name)
        except Exception as error:
            category, diagnostic = _classify_gemini_error(error)
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            _translation_logger.warning(
                "Gemini request failed stage=model_discovery category=%s %s elapsed_ms=%d",
                category,
                diagnostic,
                elapsed_ms,
            )
            raise TranslationApiError(
                "The external translation service could not check model availability.",
                category=category,
                stage="model_discovery",
                diagnostic=diagnostic,
            ) from error

        _gemini_model_cache[cache_key] = (now, frozenset(available))
        expired = [key for key, (created, _models) in _gemini_model_cache.items()
                   if now - created >= GEMINI_MODEL_CACHE_TTL_SECONDS]
        for key in expired:
            _gemini_model_cache.pop(key, None)
        while len(_gemini_model_cache) > 16:
            oldest_key = min(_gemini_model_cache, key=lambda key: _gemini_model_cache[key][0])
            _gemini_model_cache.pop(oldest_key, None)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        _translation_logger.info(
            "Gemini model discovery completed elapsed_ms=%d approved_model_count=%d cache=miss",
            elapsed_ms,
            len(available),
        )
        return available


def list_available_free_gemini_models() -> list[str]:
    """Live-check known free-tier text models without revealing the API key."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise TranslationApiError(
            "GEMINI_API_KEY is not configured in this process environment.",
            category="missing_credentials",
            stage="configuration",
        )
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        raise TranslationApiError(
            "The Gemini SDK is missing. Activate .venv-stage3 and run: python -m pip install -r requirements.txt",
            category="sdk_missing",
            stage="client_init",
        ) from None
    try:
        client = genai.Client(api_key=api_key, http_options=_gemini_http_options(types))
    except Exception as error:
        category, diagnostic = _classify_gemini_error(error)
        raise TranslationApiError(
            "The external translation service client could not be initialized.",
            category=category,
            stage="client_init",
            diagnostic=diagnostic,
        ) from error
    try:
        return sorted(_supported_free_gemini_models(client, api_key))
    finally:
        client.close()


def translate_with_gemini(text: str) -> tuple[str, str]:
    """Translate fictional/consented English text using a free-tier model only."""
    settings = get_translation_settings()
    if settings["provider"] != "gemini":
        raise TranslationApiError("The external AI service is not the selected translation provider.", category="wrong_provider", stage="configuration")
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise TranslationApiError(
            "GEMINI_API_KEY is not configured in this process environment. Set it before starting Flask.",
            category="missing_credentials",
            stage="configuration",
        )
    if not settings["model_allowed"]:
        raise TranslationApiError(
            "The selected model is not on CareLingo's verified free-tier allowlist. No API request was sent.",
            category="model_not_allowed",
            stage="configuration",
        )
    if not text.strip():
        raise TranslationApiError("There is no readable English text to translate.", category="empty_input", stage="preprocessing")
    if len(text) > MAX_REPORT_CHARS:
        raise TranslationApiError("This report is too long for the demo's translation limit.", category="input_too_long", stage="preprocessing")

    preprocessing_started = time.perf_counter()
    protected_text, protected_values = _protect_report_values(text)
    chunks = _split_text(protected_text, limit=GOOGLE_MAX_CHUNK_CHARS)
    if len(chunks) > GEMINI_MAX_REPORT_CHUNKS:
        raise TranslationApiError(
            "This report is longer than the demo can translate reliably in one request. No text was omitted; please use a shorter fictional report.",
            category="report_too_long",
            stage="preprocessing",
        )
    _translation_logger.info(
        "Gemini preprocessing complete elapsed_ms=%d characters=%d protected_values=%d chunks=%d",
        int((time.perf_counter() - preprocessing_started) * 1000),
        len(text),
        len(protected_values),
        len(chunks),
    )

    try:
        from google import genai
        from google.genai import types
    except ImportError:
        raise TranslationApiError(
            "The Gemini SDK is missing. Activate .venv-stage3 and run: python -m pip install -r requirements.txt",
            category="sdk_missing",
            stage="client_init",
        ) from None

    model_name = str(settings["model"])
    try:
        client = genai.Client(api_key=api_key, http_options=_gemini_http_options(types))
    except Exception as error:
        category, diagnostic = _classify_gemini_error(error)
        raise TranslationApiError(
            "The external translation service client could not be initialized.",
            category=category,
            stage="client_init",
            diagnostic=diagnostic,
        ) from error
    try:
        available = _supported_free_gemini_models(client, api_key)
        if model_name not in available:
            raise TranslationApiError(
                "The selected model is not currently available for this API key. No paid model will be selected automatically.",
                category="model_unavailable",
                stage="model_discovery",
            )

        output_parts = []
        for chunk_index, (chunk, separator) in enumerate(chunks, start=1):
            if not chunk.strip():
                output_parts.append(chunk + separator)
                continue
            prompt = f"{GEMINI_TRANSLATION_INSTRUCTIONS}\n\nENGLISH SOURCE CHUNK:\n{chunk}"
            request_started = time.perf_counter()
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0,
                        max_output_tokens=4096,
                    ),
                )
            except Exception as error:
                category, diagnostic = _classify_gemini_error(error)
                elapsed_ms = int((time.perf_counter() - request_started) * 1000)
                _translation_logger.warning(
                    "Gemini request failed stage=generate_content category=%s %s chunk=%d/%d characters=%d elapsed_ms=%d",
                    category,
                    diagnostic,
                    chunk_index,
                    len(chunks),
                    len(chunk),
                    elapsed_ms,
                )
                raise TranslationApiError(
                    "The external translation service request failed.",
                    category=category,
                    stage="generate_content",
                    diagnostic=diagnostic,
                ) from error
            elapsed_ms = int((time.perf_counter() - request_started) * 1000)
            _translation_logger.info(
                "Gemini request completed stage=generate_content chunk=%d/%d characters=%d elapsed_ms=%d",
                chunk_index,
                len(chunks),
                len(chunk),
                elapsed_ms,
            )
            translated = getattr(response, "text", None)
            if not isinstance(translated, str) or not translated.strip():
                raise TranslationApiError(
                    "The external translation service returned an empty result.",
                    category="empty_response",
                    stage="response_validation",
                )
            candidates = getattr(response, "candidates", None) or []
            finish_reason = getattr(candidates[0], "finish_reason", None) if candidates else None
            if finish_reason is not None and "MAX_TOKENS" in str(finish_reason).upper():
                raise TranslationApiError(
                    "The external translation response was incomplete. The partial result was withheld.",
                    category="response_truncated",
                    stage="response_validation",
                )
            output_parts.append(translated.strip() + separator)

        result = "".join(output_parts)
        for marker, original in protected_values.items():
            number = int(re.search(r"\d+", marker).group(0))
            marker_pattern = re.compile(rf"ZXQ\s*CARE\s*VAL\s*0*{number}\s*QXZ", re.IGNORECASE)
            result, count = marker_pattern.subn(lambda _match: original, result)
            if count != 1:
                raise TranslationApiError(
                    "The external translation service did not preserve every protected medical value or medicine name. The result was withheld.",
                    category="value_preservation",
                    stage="response_validation",
                )
        result = _localize_duration_numbers(text, result)
        if not any("\u0c00" <= char <= "\u0c7f" for char in result):
            raise TranslationApiError(
                "The external translation service did not return Telugu script. No translation was shown.",
                category="invalid_response",
                stage="response_validation",
            )
        return result.strip(), model_name
    finally:
        client.close()


def translate_with_gemini_blocks(blocks: list[dict]) -> tuple[list[dict], str]:
    """Translate coordinate-mapped PDF text blocks with one request per safe batch.

    IDs and block order are validated before any output is returned. This lets
    the PDF exporter replace source text in place without trying to guess which
    translated paragraph belongs in which original location.
    """
    settings = get_translation_settings()
    if settings["provider"] != "gemini":
        raise TranslationApiError("The external AI service is not the selected translation provider.", category="wrong_provider", stage="configuration")
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise TranslationApiError(
            "GEMINI_API_KEY is not configured in this process environment. Set it before starting Flask.",
            category="missing_credentials",
            stage="configuration",
        )
    if not settings["model_allowed"]:
        raise TranslationApiError(
            "The selected model is not on CareLingo's verified free-tier allowlist. No API request was sent.",
            category="model_not_allowed",
            stage="configuration",
        )
    if not isinstance(blocks, list) or not blocks:
        raise TranslationApiError("There are no translatable PDF text sections.", category="empty_input", stage="preprocessing")

    batches: list[list[dict]] = []
    current: list[dict] = []
    current_size = 0
    total_size = 0
    for item in blocks:
        source = item.get("text") if isinstance(item, dict) else None
        block_id = item.get("id") if isinstance(item, dict) else None
        if not isinstance(source, str) or not source.strip() or not isinstance(block_id, str):
            raise TranslationApiError("The PDF contains a text section that cannot be mapped safely.", category="invalid_layout", stage="preprocessing")
        if len(source) > GOOGLE_MAX_CHUNK_CHARS - 500:
            raise TranslationApiError("One PDF section is too long to translate while preserving its original position. No text was omitted.", category="report_too_long", stage="preprocessing")
        safe, protected = _protect_report_values(source)
        current_item = {"id": block_id, "source": source, "safe": safe, "protected": protected}
        item_size = len(safe) + len(block_id) + 40
        total_size += len(source)
        if current and current_size + item_size > GOOGLE_MAX_CHUNK_CHARS:
            batches.append(current)
            current = []
            current_size = 0
        current.append(current_item)
        current_size += item_size
    if current:
        batches.append(current)
    if total_size > MAX_REPORT_CHARS or len(batches) > GEMINI_MAX_REPORT_CHUNKS:
        raise TranslationApiError(
            "This report is too long to translate while preserving page layout. No report text was omitted.",
            category="report_too_long",
            stage="preprocessing",
        )

    try:
        from google import genai
        from google.genai import types
    except ImportError:
        raise TranslationApiError(
            "The Gemini SDK is missing. Activate .venv-stage3 and run: python -m pip install -r requirements.txt",
            category="sdk_missing",
            stage="client_init",
        ) from None
    model_name = str(settings["model"])
    try:
        client = genai.Client(api_key=api_key, http_options=_gemini_http_options(types))
    except Exception as error:
        category, diagnostic = _classify_gemini_error(error)
        raise TranslationApiError("The external translation service client could not be initialized.", category=category, stage="client_init", diagnostic=diagnostic) from error

    translated_by_id: dict[str, str] = {}
    try:
        available = _supported_free_gemini_models(client, api_key)
        if model_name not in available:
            raise TranslationApiError(
                "The selected model is not currently available for this API key. No paid model will be selected automatically.",
                category="model_unavailable",
                stage="model_discovery",
            )
        for batch_number, batch in enumerate(batches, start=1):
            prompt_data = {"blocks": [{"id": item["id"], "text": item["safe"]} for item in batch]}
            layout_rules = (
                "Translate each text value independently while using the neighboring report sections as context. "
                "Return only a JSON object with a blocks array. Keep every id exactly unchanged, include each input id exactly once and in input order, "
                "and put only that block's complete Telugu translation in its text value. Do not merge, omit, split, or add blocks. "
                "Preserve the source meaning, all negation and uncertainty, and every ZXQCAREVAL placeholder exactly."
            )
            language_rules = GEMINI_TRANSLATION_INSTRUCTIONS.rsplit("Return only the Telugu translation.", 1)[0]
            prompt = f"{language_rules}\n\nPDF LAYOUT RULES\n{layout_rules}\n\nENGLISH BLOCKS JSON\n{json.dumps(prompt_data, ensure_ascii=False)}"
            request_started = time.perf_counter()
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0,
                        max_output_tokens=4096,
                        response_mime_type="application/json",
                    ),
                )
            except Exception as error:
                category, diagnostic = _classify_gemini_error(error)
                elapsed_ms = int((time.perf_counter() - request_started) * 1000)
                _translation_logger.warning(
                    "Gemini layout request failed stage=generate_content category=%s %s batch=%d/%d blocks=%d elapsed_ms=%d",
                    category, diagnostic, batch_number, len(batches), len(batch), elapsed_ms,
                )
                raise TranslationApiError("The external translation service request failed.", category=category, stage="generate_content", diagnostic=diagnostic) from error
            elapsed_ms = int((time.perf_counter() - request_started) * 1000)
            _translation_logger.info(
                "Gemini layout request completed batch=%d/%d blocks=%d characters=%d elapsed_ms=%d",
                batch_number, len(batches), len(batch), sum(len(item["source"]) for item in batch), elapsed_ms,
            )
            response_text = getattr(response, "text", None)
            candidates = getattr(response, "candidates", None) or []
            finish_reason = getattr(candidates[0], "finish_reason", None) if candidates else None
            if not isinstance(response_text, str) or not response_text.strip() or (finish_reason is not None and "MAX_TOKENS" in str(finish_reason).upper()):
                raise TranslationApiError("The external translation response was incomplete. The partial result was withheld.", category="response_truncated", stage="response_validation")
            try:
                response_data = json.loads(response_text)
                output_blocks = response_data["blocks"]
                returned_ids = [block["id"] for block in output_blocks]
                expected_ids = [item["id"] for item in batch]
            except (json.JSONDecodeError, KeyError, TypeError):
                raise TranslationApiError("The external translation service returned an unreadable layout response.", category="invalid_response", stage="response_validation") from None
            if returned_ids != expected_ids or any(not isinstance(block.get("text"), str) or not block["text"].strip() for block in output_blocks):
                raise TranslationApiError("The external translation service did not preserve the report sections. No Telugu result was shown.", category="layout_mismatch", stage="response_validation")

            for item, output in zip(batch, output_blocks):
                value = output["text"]
                for marker, original in item["protected"].items():
                    number = int(re.search(r"\d+", marker).group(0))
                    pattern = re.compile(rf"ZXQ\s*CARE\s*VAL\s*0*{number}\s*QXZ", re.IGNORECASE)
                    value, count = pattern.subn(lambda _match: original, value)
                    if count != 1:
                        raise TranslationApiError("The translation service did not preserve every protected medical value. No result was shown.", category="value_preservation", stage="response_validation")
                value = _localize_duration_numbers(item["source"], value)
                translated_by_id[item["id"]] = value.strip()
    finally:
        client.close()

    result = []
    for item in blocks:
        value = translated_by_id.get(item["id"], "")
        result.append({**item, "text": value})
    if not any("\u0c00" <= char <= "\u0c7f" for item in result for char in item["text"]):
        raise TranslationApiError("The external translation service did not return Telugu script. No translation was shown.", category="invalid_response", stage="response_validation")
    return result, model_name
