"""Download only public model/tokenizer files for the local CPU demo.

This script does not download or execute model-provided Python code and does
not access the gated upstream Hugging Face checkpoint.
"""

from pathlib import Path
import sys

from huggingface_hub import snapshot_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from translation_service import MODEL_REPOSITORY, model_directory


ALLOW_PATTERNS = [
    "encoder_model.onnx",
    "encoder_model.onnx.data",
    "decoder_model.onnx",
    "decoder_with_past_model.onnx",
    "decoder_shared.onnx.data",
    "tokenizer_src.json",
    "tokenizer_tgt.json",
    "tokenizer_meta.json",
    "generation_config.json",
]


def main() -> None:
    destination: Path = model_directory()
    destination.mkdir(parents=True, exist_ok=True)
    print(f"Downloading the public INT8 ONNX bundle to: {destination}")
    print("The current bundle is about 318 MB. No remote Python code will be executed.")
    snapshot_download(
        repo_id=MODEL_REPOSITORY,
        revision="1eaa43a",
        local_dir=str(destination),
        allow_patterns=ALLOW_PATTERNS,
    )
    print("Download finished. You can now run scripts/translate_synthetic_smoke_test.py.")


if __name__ == "__main__":
    main()
