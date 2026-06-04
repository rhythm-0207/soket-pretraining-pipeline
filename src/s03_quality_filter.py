"""
STEP 3 — Quality Filtering Pipeline
=====================================
Yeh pipeline ka sabse important step hai.
Raw web data bahut ganda hota hai — spam, ads, gibberish, adult content, etc.

Hum yahan exactly wahi filters use kar rahe hain jo real LLMs ne use kiye:
- C4 (Google T5 ka dataset) ke filters
- RefinedWeb (Falcon LLM) ke filters  
- DCLM (Apple) ke filters

Filter categories:
1. Language Detection  — sirf English (ya target language) rakho
2. Length Filters      — bahut chhota ya bahut bada text hatao
3. Content Filters     — spam, symbols, digits ratio check
4. Line Quality        — bullet spam, short lines, etc.
5. Stop Word Filter    — gibberish text hatao (real English mein stop words hote hain)

100TB scale pe: yeh filters ~40-60% data reject karte hain.
Jo bachta hai woh clean, high-quality pre-training data hota hai.
"""

import json
import re
from pathlib import Path
from tqdm import tqdm
import sys

sys.path.append(str(Path(__file__).parent.parent))
from configs.config import (
    OUTPUT_DIR,
    TARGET_LANGUAGES, LANG_CONFIDENCE,
    MIN_WORDS, MAX_WORDS, MIN_LINES, MIN_AVG_LINE_LEN,
    MAX_SYMBOL_RATIO, MAX_DIGIT_RATIO, MAX_BULLET_RATIO,
    STOP_WORDS_MIN, LOG_EVERY
)

# langdetect — fastText se slower but no binary needed
from langdetect import detect, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException
DetectorFactory.seed = 42  # Reproducibility ke liye

EXTRACTED_DIR = Path(OUTPUT_DIR) / "extracted"
FILTERED_DIR  = Path(OUTPUT_DIR) / "filtered"
FILTERED_DIR.mkdir(parents=True, exist_ok=True)

# English stop words (simple set — real pipelines mein larger list hoti hai)
EN_STOP_WORDS = {
    "the", "be", "to", "of", "and", "a", "in", "that", "have",
    "it", "for", "not", "on", "with", "he", "as", "you", "do",
    "at", "this", "but", "his", "by", "from", "they", "we", "or",
    "an", "will", "my", "one", "all", "would", "there", "their"
}

# Bullet/list line patterns
BULLET_PATTERN = re.compile(r"^[\s]*[-•*●▪◦‣⁃]\s+|^\d+\.\s+|^[a-zA-Z]\)\s+")


# ── Individual Filter Functions ───────────────────────────────────────────────

def filter_language(text: str) -> bool:
    """
    Sirf target language documents rakho.
    langdetect use karta hai character n-gram profiles.
    Production mein fastText ID model faster hota hai.
    """
    try:
        lang = detect(text[:500])  # Pehle 500 chars kaafi hain detect ke liye
        return lang in TARGET_LANGUAGES
    except LangDetectException:
        return False


def filter_length(text: str) -> tuple[bool, str]:
    """
    Text length check:
    - Bahut chhota = not useful for training
    - Bahut bada = likely a data dump / code file
    """
    words = text.split()
    num_words = len(words)

    if num_words < MIN_WORDS:
        return False, f"too_short ({num_words} words)"
    if num_words > MAX_WORDS:
        return False, f"too_long ({num_words} words)"

    lines = [l for l in text.split("\n") if l.strip()]
    if len(lines) < MIN_LINES:
        return False, f"too_few_lines ({len(lines)})"

    avg_line_len = sum(len(l) for l in lines) / len(lines)
    if avg_line_len < MIN_AVG_LINE_LEN:
        return False, f"short_avg_line ({avg_line_len:.1f})"

    return True, "ok"


def filter_content(text: str) -> tuple[bool, str]:
    """
    Content quality checks:
    - Symbol ratio: bahut saare #@$% = spam
    - Digit ratio: bahut saare numbers = data dump / financial spam
    - Bullet ratio: almost all bullets = scraped list page, not natural text
    """
    words = text.split()
    chars = list(text)

    if not words:
        return False, "empty"

    # Symbol ratio
    symbols = sum(1 for c in chars if not c.isalnum() and not c.isspace() and c not in ".,!?;:'\"-()[]")
    symbol_ratio = symbols / max(len(chars), 1)
    if symbol_ratio > MAX_SYMBOL_RATIO:
        return False, f"high_symbol_ratio ({symbol_ratio:.2f})"

    # Digit ratio
    digits = sum(1 for c in chars if c.isdigit())
    digit_ratio = digits / max(len(chars), 1)
    if digit_ratio > MAX_DIGIT_RATIO:
        return False, f"high_digit_ratio ({digit_ratio:.2f})"

    # Bullet/list line ratio
    lines = [l for l in text.split("\n") if l.strip()]
    bullet_lines = sum(1 for l in lines if BULLET_PATTERN.match(l))
    bullet_ratio = bullet_lines / max(len(lines), 1)
    if bullet_ratio > MAX_BULLET_RATIO:
        return False, f"high_bullet_ratio ({bullet_ratio:.2f})"

    return True, "ok"


def filter_stop_words(text: str) -> bool:
    """
    Real English text mein stop words hote hain.
    Agar stop words nahi hain = gibberish / foreign / code dump.
    """
    words = set(text.lower().split())
    overlap = words & EN_STOP_WORDS
    return len(overlap) >= STOP_WORDS_MIN


def filter_document(doc: dict) -> tuple[bool, str]:
    """
    Ek document pe saare filters lagao.
    Koi bhi fail kare = reject.
    """
    text = doc.get("text", "")
    if not text:
        return False, "empty_text"

    # Language
    if not filter_language(text):
        return False, "wrong_language"

    # Length
    ok, reason = filter_length(text)
    if not ok:
        return False, reason

    # Content
    ok, reason = filter_content(text)
    if not ok:
        return False, reason

    # Stop words
    if not filter_stop_words(text):
        return False, "no_stop_words"

    return True, "passed"


# ── Main Pipeline ─────────────────────────────────────────────────────────────

def filter_file(input_path: Path, output_path: Path) -> dict:
    """Ek extracted JSONL file ko filter karo."""
    stats = {
        "total": 0, "passed": 0,
        "wrong_language": 0, "too_short": 0, "too_long": 0,
        "too_few_lines": 0, "short_avg_line": 0,
        "high_symbol_ratio": 0, "high_digit_ratio": 0,
        "high_bullet_ratio": 0, "no_stop_words": 0,
        "empty_text": 0, "other": 0
    }

    with open(input_path, encoding="utf-8") as in_f, \
         open(output_path, "w", encoding="utf-8") as out_f:

        for line in in_f:
            stats["total"] += 1
            try:
                doc = json.loads(line)
                passed, reason = filter_document(doc)

                if passed:
                    stats["passed"] += 1
                    out_f.write(json.dumps(doc, ensure_ascii=False) + "\n")
                else:
                    # Reason ke pehle word se bucket match karo
                    bucket = reason.split("(")[0].strip()
                    if bucket in stats:
                        stats[bucket] += 1
                    else:
                        stats["other"] += 1

            except json.JSONDecodeError:
                stats["other"] += 1

            if stats["total"] % LOG_EVERY == 0:
                pct = stats["passed"] / stats["total"] * 100
                print(f"    [{stats['total']:,} processed] Pass rate: {pct:.1f}%")

    return stats


def filter_all():
    """Saare extracted files filter karo."""
    print("\n" + "=" * 60)
    print("  STEP 3: Quality Filtering Pipeline")
    print("=" * 60)
    print("  Filters: Language | Length | Content | Stop Words")
    print("  Based on: C4, RefinedWeb, DCLM methodologies")

    jsonl_files = sorted(EXTRACTED_DIR.glob("*_extracted.jsonl"))
    if not jsonl_files:
        print("[ERROR] No extracted files found. Run 02_extractor.py first!")
        return

    print(f"  Found {len(jsonl_files)} files to filter\n")
    total_stats = {}

    for input_path in tqdm(jsonl_files, desc="Filtering files"):
        out_name    = input_path.name.replace("_extracted", "_filtered")
        output_path = FILTERED_DIR / out_name

        print(f"\n  Filtering: {input_path.name}")
        stats = filter_file(input_path, output_path)

        # Accumulate
        for k, v in stats.items():
            total_stats[k] = total_stats.get(k, 0) + v

        pass_rate = stats["passed"] / max(stats["total"], 1) * 100
        print(f"    Total    : {stats['total']:,}")
        print(f"    Passed   : {stats['passed']:,} ({pass_rate:.1f}%)")
        print(f"    Rejected : {stats['total'] - stats['passed']:,}")

    # Summary
    print("\n" + "─" * 50)
    print("  FILTER SUMMARY")
    print("─" * 50)
    total = total_stats.get("total", 1)
    passed = total_stats.get("passed", 0)
    print(f"  Total documents    : {total:,}")
    print(f"  Passed             : {passed:,} ({passed/total*100:.1f}%)")
    print(f"  Rejection reasons:")
    for k, v in sorted(total_stats.items(), key=lambda x: -x[1]):
        if k not in ("total", "passed") and v > 0:
            print(f"    {k:<25} : {v:,} ({v/total*100:.1f}%)")
    print(f"\n  Filtered data saved to: {FILTERED_DIR}")


if __name__ == "__main__":
    filter_all()
