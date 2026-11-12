"""Local IndicTrans2 ONNX translation with cautious report handling.

The model bundle is downloaded separately by scripts/download_indictrans_onnx.py.
No user report text is sent to a network service by this module.
"""

from __future__ import annotations

import ctypes
import gc
import json
import os
import re
import threading
from pathlib import Path


MODEL_REPOSITORY = "hari31416/indictrans2-en-indic-dist-200M-ONNX-int8"
DEFAULT_MODEL_DIR = Path(__file__).parent / "models" / "indictrans2-en-indic-dist-200M-ONNX-int8"
MIN_FREE_MEMORY_BYTES = 700 * 1024 * 1024
MIN_MEMORY_BEFORE_TRANSLATION = 300 * 1024 * 1024
SOURCE_MAX_TOKENS = 250
MAX_OUTPUT_TOKENS = 256
MAX_CHUNK_CHARS = 360

_MODEL = None
_MODEL_LOCK = threading.Lock()


class TranslationError(RuntimeError):
    """A safe message that can be shown to the local user."""


def model_directory() -> Path:
    configured = os.environ.get("CARELINGO_INDIC_TRANS2_MODEL_DIR")
    return Path(configured).expanduser() if configured else DEFAULT_MODEL_DIR


def available_memory_bytes() -> int | None:
    """Return available RAM on Windows (or POSIX) without another dependency."""
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullAvailPhys)
        return None
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        return None


def normalize_report_text(text: str) -> str:
    """Tidy spacing while keeping meaningful report line and paragraph breaks."""
    clean_lines = [re.sub(r"[\t \u00a0]+", " ", line).strip() for line in text.splitlines()]
    result = []
    for line in clean_lines:
        if line or (result and result[-1]):
            result.append(line)
    return "\n".join(result).strip()


def _split_report(text: str) -> list[tuple[str, str]]:
    """Split report into paragraph/sentence chunks without dropping source text."""
    chunks: list[tuple[str, str]] = []
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if not paragraphs:
        paragraphs = [text.strip()]

    for paragraph in paragraphs:
        sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", paragraph) if part.strip()]
        pieces: list[str] = []
        current = ""
        for sentence in sentences:
            words = sentence.split()
            subparts: list[str] = []
            subpart = ""
            for word in words:
                candidate = f"{subpart} {word}".strip()
                if len(candidate) > MAX_CHUNK_CHARS and subpart:
                    subparts.append(subpart)
                    subpart = word
                else:
                    subpart = candidate
            if subpart:
                subparts.append(subpart)

            for part in subparts:
                candidate = f"{current} {part}".strip()
                if len(candidate) > MAX_CHUNK_CHARS and current:
                    pieces.append(current)
                    current = part
                else:
                    current = candidate
        if current:
            pieces.append(current)
        chunks.extend((piece, "\n\n" if index == len(pieces) - 1 else " ") for index, piece in enumerate(pieces))
    return chunks


class _IndicTransOnnx:
    """Small CPU-only runner based on the reviewed public ONNX model format."""

    def __init__(self, bundle: Path):
        required_files = (
            "encoder_model.onnx",
            "decoder_model.onnx",
            "decoder_with_past_model.onnx",
            "tokenizer_src.json",
            "tokenizer_tgt.json",
            "tokenizer_meta.json",
        )
        missing = [name for name in required_files if not (bundle / name).is_file()]
        if missing:
            raise TranslationError(
                "The local IndicTrans2 model is not installed correctly. "
                "Run: python scripts/download_indictrans_onnx.py"
            )

        try:
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer
            from sacremoses import MosesPunctNormalizer, MosesTokenizer
            from indic_transliteration import sanscript
            from indic_transliteration.sanscript import transliterate
        except ImportError as error:
            raise TranslationError(
                "Translation packages are missing. Activate .venv-stage3 and run: "
                "python -m pip install -r requirements.txt"
            ) from error

        self.np = np
        self.ort = ort
        self.sanscript = sanscript
        self.transliterate_script = transliterate
        self.punctuation = MosesPunctNormalizer(lang="en")
        self.moses = MosesTokenizer(lang="en")
        try:
            self.source_tokenizer = Tokenizer.from_file(str(bundle / "tokenizer_src.json"))
            self.target_tokenizer = Tokenizer.from_file(str(bundle / "tokenizer_tgt.json"))
            self.metadata = json.loads((bundle / "tokenizer_meta.json").read_text(encoding="utf-8"))
            generation_path = bundle / "generation_config.json"
            generation = json.loads(generation_path.read_text(encoding="utf-8")) if generation_path.exists() else {}
            options = ort.SessionOptions()
            options.intra_op_num_threads = max(1, min(2, os.cpu_count() or 1))
            options.inter_op_num_threads = 1
            self.encoder = ort.InferenceSession(
                str(bundle / "encoder_model.onnx"), sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            remaining = available_memory_bytes()
            if remaining is not None and remaining < MIN_MEMORY_BEFORE_TRANSLATION:
                raise TranslationError("Model loading paused because free memory became too low.")
            self.decoder = ort.InferenceSession(
                str(bundle / "decoder_model.onnx"), sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            remaining = available_memory_bytes()
            if remaining is not None and remaining < MIN_MEMORY_BEFORE_TRANSLATION:
                raise TranslationError("Model loading paused because free memory became too low.")
            self.decoder_past = ort.InferenceSession(
                str(bundle / "decoder_with_past_model.onnx"), sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            remaining = available_memory_bytes()
            if remaining is not None and remaining < MIN_MEMORY_BEFORE_TRANSLATION:
                raise TranslationError("Model loading paused because free memory became too low.")
        except TranslationError:
            raise
        except Exception as error:
            raise TranslationError(
                "The local model could not load. Close other programs and try again; "
                "if it still fails, this computer may not have enough free memory."
            ) from error

        self.decoder_start_id = int(generation.get("decoder_start_token_id", 2))
        self.eos_id = int(generation.get("eos_token_id", 2))
        self.layer_count = (len(self.decoder.get_outputs()) - 1) // 4
        self.unknown_id = int(self.metadata.get("unk_id", 1))
        self.source_vocab_size = int(self.metadata.get("src_dict_size", 0))
        self.target_vocab_size = int(self.metadata.get("tgt_dict_size", 0))
        self.source_vocab = self.source_tokenizer.get_vocab()

    def _make_value_safe(self, text: str) -> tuple[str, dict[str, str]]:
        """Protect report values and common medication labels with model markers."""
        number_or_unit = re.compile(
            r"(?<![A-Za-z0-9])(?:"
            r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
            r"\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]{3,9}\s+\d{2,4}|"
            r"[A-Za-z]{3,9}\s+\d{1,2}(?:st|nd|rd|th)?[,]?\s+\d{2,4}|"
            r"\d+(?:\.\d+)?(?:\s*(?:[-–/]|to)\s*\d+(?:\.\d+)?)?"
            r"(?:\s*(?:%|°?\s?[CF]|mg\s*/\s*dL|mmol\s*/\s*L|"
            r"g\s*/\s*dL|mEq\s*/\s*L|bpm|mmHg|mcg|μg|mg|grams?|kg|ml|mL|L|units?|days?|weeks?|months?|years?))?"
            r")(?![A-Za-z0-9])",
            re.IGNORECASE,
        )
        protected: dict[str, str] = {}

        def replace_match(match: re.Match) -> str:
            original = match.group(0)
            if not re.search(r"\d", original):
                return original
            marker = f"<ID{len(protected) + 1}>"
            protected[marker] = original
            return marker

        safe_text = number_or_unit.sub(replace_match, text)
        # Protect the first named item following common prescription labels.
        medicine_label = re.compile(
            r"(?im)(\b(?:medicine|medication|drug|prescription|rx)\s*:\s*)"
            r"(?!take\b|continue\b|start\b|stop\b)([A-Za-z][A-Za-z0-9-]{2,})"
        )

        def replace_medicine(match: re.Match) -> str:
            marker = f"<ID{len(protected) + 1}>"
            protected[marker] = match.group(2)
            return match.group(1) + marker

        safe_text = medicine_label.sub(replace_medicine, safe_text)
        return safe_text, protected

    @staticmethod
    def _restore_values(output: str, protected: dict[str, str]) -> str:
        for marker, original in protected.items():
            marker_number = re.search(r"\d+", marker).group(0)
            pattern = re.compile(rf"(?:<\s*ID\s*{marker_number}\s*>|\[\s*ID\s*{marker_number}\s*\])", re.IGNORECASE)
            output, count = pattern.subn(lambda _match: original, output)
            if count == 0:
                raise TranslationError(
                    "The model did not preserve a protected report value, so this result was not shown. "
                    "Please try a shorter report or check the English text manually."
                )
        return output

    def _translate_chunk(self, text: str) -> str:
        safe_text, protected = self._make_value_safe(text)
        normalized = self.punctuation.normalize(safe_text.strip())
        tokenized = " ".join(self.moses.tokenize(normalized, escape=False))
        prepared = f"eng_Latn tel_Telu {tokenized}"
        encoded = self.source_tokenizer.encode(prepared)
        if len(encoded.ids) > SOURCE_MAX_TOKENS:
            raise TranslationError(
                "One part of this report is too long for the local model. Please try a shorter PDF."
            )

        ids = self.np.array(
            [[item if item < self.source_vocab_size else self.unknown_id for item in encoded.ids]],
            dtype=self.np.int64,
        )
        attention = self.np.array([encoded.attention_mask], dtype=self.np.int64)
        encoder_output = self.encoder.run(
            ["last_hidden_state"], {"input_ids": ids, "attention_mask": attention}
        )[0]
        decoder_ids = self.np.array([[self.decoder_start_id]], dtype=self.np.int64)
        output_ids = [self.decoder_start_id]
        past_outputs = None
        for step in range(MAX_OUTPUT_TOKENS):
            if step == 0:
                output = self.decoder.run(
                    None,
                    {
                        "input_ids": decoder_ids,
                        "encoder_hidden_states": encoder_output,
                        "encoder_attention_mask": attention,
                    },
                )
            else:
                feed = {}
                for layer in range(self.layer_count):
                    offset = layer * 4
                    feed[f"past_key_values.{layer}.decoder.key"] = past_outputs[offset]
                    feed[f"past_key_values.{layer}.decoder.value"] = past_outputs[offset + 1]
                    feed[f"past_key_values.{layer}.encoder.key"] = past_outputs[offset + 2]
                    feed[f"past_key_values.{layer}.encoder.value"] = past_outputs[offset + 3]
                output = self.decoder_past.run(
                    None,
                    {"input_ids": decoder_ids, "encoder_attention_mask": attention, **feed},
                )
            past_outputs = list(output[1:])
            next_id = int(self.np.argmax(output[0][0, -1, :]))
            output_ids.append(next_id)
            if next_id == self.eos_id:
                break
            decoder_ids = self.np.array([[next_id]], dtype=self.np.int64)

        safe_ids = [item if item < self.target_vocab_size else self.unknown_id for item in output_ids]
        decoded = self.target_tokenizer.decode(safe_ids, skip_special_tokens=True)
        # IndicTrans2 decodes a shared Indic representation; return it in Telugu script.
        telugu_script = self.transliterate_script(
            decoded, self.sanscript.DEVANAGARI, self.sanscript.TELUGU
        )
        telugu_script = re.sub(r"\s+([,.;:!?])", r"\1", telugu_script)
        telugu_script = re.sub(r"([([{])\s+", r"\1", telugu_script)
        telugu_script = re.sub(r"\s+([)\]}])", r"\1", telugu_script)
        return self._restore_values(telugu_script, protected).strip()

    def translate(self, text: str) -> str:
        pieces = _split_report(text)
        if not pieces:
            raise TranslationError("There is no readable text to translate.")
        translated = []
        for source, separator in pieces:
            available = available_memory_bytes()
            if available is not None and available < MIN_MEMORY_BEFORE_TRANSLATION:
                raise TranslationError(
                    "The computer is low on free memory. Close other programs and restart the translation."
                )
            translated_piece = self._translate_chunk(source)
            if not translated_piece or not any("\u0c00" <= char <= "\u0c7f" for char in translated_piece):
                raise TranslationError("The model did not produce readable Telugu for part of this report.")
            translated.append(translated_piece + separator)
        return "".join(translated).strip()


def _load_model() -> _IndicTransOnnx:
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    with _MODEL_LOCK:
        if _MODEL is not None:
            return _MODEL
        memory = available_memory_bytes()
        if memory is not None and memory < MIN_FREE_MEMORY_BYTES:
            raise TranslationError(
                "There is not enough free memory to safely load the local translation model. "
                "Close other programs and try again; the model needs about 700 MiB free before loading."
            )
        try:
            _MODEL = _IndicTransOnnx(model_directory())
        except TranslationError:
            gc.collect()
            raise
        except Exception as error:
            gc.collect()
            raise TranslationError(
                "The local translation model could not start. Check the model files and available memory."
            ) from error
        return _MODEL


def translate_report(text: str) -> str:
    """Normalize and translate English report text in memory using local CPU inference."""
    normalized = normalize_report_text(text)
    if not normalized:
        raise TranslationError("The report does not contain English text to translate.")
    if len(normalized) > 50000:
        raise TranslationError("This report is too long for the local college-project demo.")
    return _load_model().translate(normalized)
