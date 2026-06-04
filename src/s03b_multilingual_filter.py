"""
STEP 3B — Multilingual Language Filter
========================================
Soket AI's core mission = India + Global South AI access.
This means their pre-training data MUST include:
- Hindi (hi)     — 600M+ speakers
- Tamil (ta)     — 80M+ speakers
- Telugu (te)    — 80M+ speakers
- Bengali (bn)   — 230M+ speakers
- Marathi (mr)   — 80M+ speakers
- Kannada (kn)   — 60M+ speakers

Why multilingual pre-training data matters:
- Monolingual English models fail on Indian languages
- Multilingual models need balanced, clean per-language corpora
- Script diversity (Devanagari, Tamil, Telugu scripts) needs special handling

This module:
1. Detects language using langdetect
2. Routes documents to per-language output files
3. Applies language-specific quality filters
4. Generates per-language corpus statistics
"""

import json
from pathlib import Path
from tqdm import tqdm
from langdetect import detect, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException
import sys

sys.path.append(str(Path(__file__).parent.parent))
from configs.config import OUTPUT_DIR, LANG_CONFIDENCE, LOG_EVERY

DetectorFactory.seed = 42

FILTERED_DIR   = Path(OUTPUT_DIR) / "filtered"
MULTILANG_DIR  = Path(OUTPUT_DIR) / "multilingual"
MULTILANG_DIR.mkdir(parents=True, exist_ok=True)

# Target languages — English + major Indian languages
# ISO 639-1 codes
TARGET_LANGS = {
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu",
    "bn": "Bengali",
    "mr": "Marathi",
    "kn": "Kannada",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "ml": "Malayalam",
}

# Language-specific minimum word counts
# Indian language scripts are denser — lower threshold
LANG_MIN_WORDS = {
    "en": 40,
    "hi": 50,
    "ta": 40,
    "te": 40,
    "bn": 50,
    "mr": 50,
    "kn": 40,
    "gu": 40,
    "pa": 40,
    "ml": 40,
}

# Unicode script ranges for validation
# Prevents mislabeled documents (e.g., Latin text labeled as Hindi)
SCRIPT_RANGES = {
    "hi": (0x0900, 0x097F),   # Devanagari
    "mr": (0x0900, 0x097F),   # Devanagari
    "ta": (0x0B80, 0x0BFF),   # Tamil
    "te": (0x0C00, 0x0C7F),   # Telugu
    "bn": (0x0980, 0x09FF),   # Bengali
    "kn": (0x0C80, 0x0CFF),   # Kannada
    "gu": (0x0A80, 0x0AFF),   # Gujarati
    "pa": (0x0A00, 0x0A7F),   # Gurmukhi
    "ml": (0x0D00, 0x0D7F),   # Malayalam
}


def detect_language(text: str) -> str | None:
    """
    Detect language of a document.
    Returns ISO 639-1 code or None if not in target languages.
    """
    try:
        # Use first 1000 chars for speed
        lang = detect(text[:1000])
        if lang in TARGET_LANGS:
            return lang
        return None
    except LangDetectException:
        return None


def validate_script(text: str, lang: str) -> bool:
    """
    For Indian languages, validate that the text actually contains
    the expected Unicode script characters.
    Prevents mislabeled documents.

    English doesn't need script validation (ASCII is universal).
    """
    if lang == "en":
        return True

    if lang not in SCRIPT_RANGES:
        return True

    start, end = SCRIPT_RANGES[lang]
    script_chars = sum(1 for c in text if start <= ord(c) <= end)
    total_chars  = max(len(text.strip()), 1)
    script_ratio = script_chars / total_chars

    # At least 20% of chars should be in expected script
    return script_ratio >= 0.20


def language_specific_filter(text: str, lang: str) -> tuple[bool, str]:
    """
    Apply language-specific quality filters.
    """
    words     = text.split()
    min_words = LANG_MIN_WORDS.get(lang, 50)

    if len(words) < min_words:
        return False, f"too_short_for_{lang}"

    if not validate_script(text, lang):
        return False, f"wrong_script_for_{lang}"

    return True, "passed"


def route_by_language(input_files: list[Path]) -> dict:
    """
    Read filtered JSONL files and route each document to
    its language-specific output file.
    """
    print(f"\n  Target languages: {', '.join(TARGET_LANGS.values())}")

    # Open one output file per language
    out_files = {}
    for lang, name in TARGET_LANGS.items():
        lang_dir = MULTILANG_DIR / lang
        lang_dir.mkdir(exist_ok=True)
        out_files[lang] = open(lang_dir / "corpus.jsonl", "w", encoding="utf-8")

    stats = {lang: 0 for lang in TARGET_LANGS}
    stats["total"]        = 0
    stats["not_targeted"] = 0
    stats["script_fail"]  = 0

    for input_path in tqdm(input_files, desc="Language routing"):
        print(f"\n  Processing: {input_path.name}")

        with open(input_path, encoding="utf-8") as f:
            for line in f:
                stats["total"] += 1
                try:
                    doc  = json.loads(line)
                    text = doc.get("text", "")
                    if not text:
                        continue

                    lang = detect_language(text)
                    if lang is None:
                        stats["not_targeted"] += 1
                        continue

                    ok, reason = language_specific_filter(text, lang)
                    if not ok:
                        if "script" in reason:
                            stats["script_fail"] += 1
                        continue

                    # Add language metadata
                    doc["language"] = lang
                    doc["language_name"] = TARGET_LANGS[lang]
                    out_files[lang].write(json.dumps(doc, ensure_ascii=False) + "\n")
                    stats[lang] += 1

                except (json.JSONDecodeError, Exception):
                    continue

                if stats["total"] % LOG_EVERY == 0:
                    print(f"    [{stats['total']:,} processed]")

    for f in out_files.values():
        f.close()

    return stats


def multilingual_filter_all():
    """Main entry point for multilingual routing."""
    print("\n" + "=" * 60)
    print("  STEP 3B: Multilingual Language Filter & Router")
    print("=" * 60)
    print("  Focus: India + Global South (Soket AI mission)")

    filtered_files = sorted(FILTERED_DIR.glob("*_filtered.jsonl"))
    if not filtered_files:
        print("[ERROR] No filtered files. Run 03_quality_filter.py first!")
        return

    stats = route_by_language(filtered_files)

    print("\n" + "─" * 50)
    print("  MULTILINGUAL CORPUS STATISTICS")
    print("─" * 50)
    total = max(stats["total"], 1)
    for lang, name in TARGET_LANGS.items():
        count = stats.get(lang, 0)
        bar   = "█" * min(int(count / max(total, 1) * 200), 30)
        print(f"  {name:<12} ({lang}): {count:>8,} docs  {bar}")
    print(f"\n  Not targeted : {stats['not_targeted']:,}")
    print(f"  Script fail  : {stats['script_fail']:,}")
    print(f"\n  Output: {MULTILANG_DIR}/<lang>/corpus.jsonl")


if __name__ == "__main__":
    multilingual_filter_all()
