"""Run one local IndicTrans2 test using a non-sensitive synthetic sentence."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from translation_service import TranslationError, translate_report


def main() -> None:
    sentence = "This is a synthetic test. The patient has a temperature of 38 degrees Celsius."
    print("Synthetic English:")
    print(sentence)
    print("\nLocal Telugu model output:")
    try:
        print(translate_report(sentence))
    except TranslationError as error:
        print(f"Local translation could not run: {error}")
        raise SystemExit(2) from error


if __name__ == "__main__":
    main()
