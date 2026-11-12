"""Run one offline, CPU-only IndicTrans2 pilot translation.

This script is intentionally separate from the Flask app. It only accepts an
already-downloaded local model directory and uses one synthetic sentence. It
never downloads a model and does not currently trust repository-provided code.
If the gated model snapshot requires custom code, loading stops safely until
that exact code has been reviewed and this script is deliberately updated.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path


SOURCE_LANGUAGE = "eng_Latn"
TARGET_LANGUAGE = "tel_Telu"
SYNTHETIC_SENTENCE = (
    "The sample glucose measurement is 95 mg/dL on 14 March 2025."
)
MIN_AVAILABLE_MEMORY_GIB = 3.0


def available_memory_gib() -> float | None:
    """Return available physical memory on Windows, without extra packages."""
    if sys.platform != "win32":
        return None

    import ctypes
    from ctypes import wintypes

    class MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD),
            ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MemoryStatusEx()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status.ullAvailPhys / (1024**3)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Translate one synthetic English sentence with an existing local "
            "IndicTrans2 model snapshot. This script never downloads files."
        )
    )
    parser.add_argument(
        "--model-dir",
        required=True,
        type=Path,
        help="Path to an already downloaded local IndicTrans2 model folder.",
    )
    args = parser.parse_args()

    model_dir = args.model_dir.expanduser().resolve()
    if not model_dir.is_dir():
        print(
            "Model folder not found. This pilot is offline-only; download is "
            "intentionally not performed by this script.",
            file=sys.stderr,
        )
        return 2

    if not (model_dir / "config.json").is_file():
        print("That folder does not look like a model snapshot (config.json is missing).", file=sys.stderr)
        return 2
    if not (model_dir / "model.safetensors").is_file():
        print(
            "The safe-tensors checkpoint is missing. This script will not load "
            "a pickle-based pytorch_model.bin file.",
            file=sys.stderr,
        )
        return 2

    free_memory = available_memory_gib()
    if free_memory is not None:
        print(f"Available physical memory: {free_memory:.1f} GiB")
        if free_memory < MIN_AVAILABLE_MEMORY_GIB:
            print(
                f"Stopping before model load: this pilot requires at least "
                f"{MIN_AVAILABLE_MEMORY_GIB:.1f} GiB free RAM. Close other apps "
                "and retry only if enough memory becomes available.",
                file=sys.stderr,
            )
            return 3

    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        from IndicTransToolkit.processor import IndicProcessor
    except ImportError as error:
        print(
            f"A pilot dependency is missing ({error.name}). No package was "
            "installed automatically. Install the reviewed pilot dependencies "
            "in the project environment before running this script.",
            file=sys.stderr,
        )
        return 4

    # CPU is selected explicitly, and local_files_only prevents any Hub access.
    # Remote repository code remains disabled until its exact gated snapshot
    # has been reviewed.
    load_options = {
        "local_files_only": True,
        "trust_remote_code": False,
    }
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    processor = IndicProcessor(inference=True)

    try:
        started = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(model_dir, **load_options)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_dir,
            use_safetensors=True,
            torch_dtype=torch.float32,
            **load_options,
        ).to(torch.device("cpu"))
        model.eval()
        load_seconds = time.perf_counter() - started

        prepared = processor.preprocess_batch(
            [SYNTHETIC_SENTENCE],
            src_lang=SOURCE_LANGUAGE,
            tgt_lang=TARGET_LANGUAGE,
        )
        model_inputs = tokenizer(
            prepared,
            padding=True,
            return_tensors="pt",
        )
        with torch.inference_mode():
            generated = model.generate(
                **model_inputs,
                num_beams=1,
                do_sample=False,
                max_new_tokens=128,
            )
        raw_output = tokenizer.batch_decode(
            generated,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )
        translated = processor.postprocess_batch(raw_output, lang=TARGET_LANGUAGE)
    except Exception as error:
        message = str(error)
        print(
            f"Pilot stopped safely ({type(error).__name__}). No translation was "
            "produced. If the message says custom code or trust_remote_code is "
            "required, stop here; review the gated snapshot's code before "
            "changing the script.",
            file=sys.stderr,
        )
        if message:
            print(message[:800], file=sys.stderr)
        return 5

    print(f"Model load time: {load_seconds:.1f} seconds")
    print(f"English (synthetic): {SYNTHETIC_SENTENCE}")
    print(f"Telugu model output: {translated[0]}")
    print("This is a model pilot result, not a clinically validated translation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
