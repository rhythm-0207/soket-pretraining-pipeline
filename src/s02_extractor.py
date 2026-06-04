"""
STEP 2 — WET File Text Extractor
==================================
WET files WARC format mein hote hain.
Har WET file mein lakho web pages ka plain text hota hai.

Is script mein:
- WET files ko stream karte hain (ek baar mein puri file RAM mein nahi laate)
- Har WARC record se text + metadata extract karte hain
- Basic cleaning karte hain (encoding fix, whitespace normalize)
- JSONL format mein save karte hain (streaming-friendly)

Yahi approach LLaMA, Falcon, C4 datasets ne use ki thi.
"""

import gzip
import json
import chardet
from pathlib import Path
from tqdm import tqdm
from warcio.archiveiterator import ArchiveIterator
import sys

sys.path.append(str(Path(__file__).parent.parent))
from configs.config import OUTPUT_DIR

RAW_DIR      = Path(OUTPUT_DIR) / "raw_wet"
EXTRACTED_DIR = Path(OUTPUT_DIR) / "extracted"
EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)


def fix_encoding(raw_bytes: bytes) -> str:
    """
    Web pages kai alag encodings mein hoti hain — UTF-8, latin-1, etc.
    chardet se detect karo, phir decode karo.
    """
    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        detected = chardet.detect(raw_bytes)
        enc = detected.get("encoding") or "utf-8"
        return raw_bytes.decode(enc, errors="replace")


def clean_text(text: str) -> str:
    """
    Basic text normalization:
    - Multiple blank lines hatao
    - Tabs ko spaces se replace karo
    - Leading/trailing whitespace hatao
    """
    lines = text.split("\n")
    cleaned = []
    prev_blank = False
    for line in lines:
        line = line.replace("\t", " ").strip()
        if not line:
            if not prev_blank:
                cleaned.append("")
            prev_blank = True
        else:
            cleaned.append(line)
            prev_blank = False
    return "\n".join(cleaned).strip()


def extract_wet_file(wet_path: Path, output_path: Path) -> dict:
    """
    Ek WET file se saare documents extract karo.

    WET file structure:
    - WARC/1.0 header
    - WARC-Type: conversion (text extract)
    - WARC-Target-URI: original URL
    - Content — actual plain text

    Returns stats dict.
    """
    stats = {"total": 0, "extracted": 0, "skipped_empty": 0, "skipped_encoding": 0}

    with gzip.open(wet_path, "rb") as stream, \
         open(output_path, "w", encoding="utf-8") as out_f:

        for record in ArchiveIterator(stream):
            # Sirf 'conversion' type records mein text hota hai
            if record.rec_type != "conversion":
                continue

            stats["total"] += 1

            try:
                raw = record.content_stream().read()
                if not raw or len(raw) < 100:
                    stats["skipped_empty"] += 1
                    continue

                text = fix_encoding(raw)
                text = clean_text(text)

                if len(text.split()) < 20:  # very short, skip
                    stats["skipped_empty"] += 1
                    continue

                # Metadata extract karo
                url    = record.rec_headers.get_header("WARC-Target-URI", "")
                date   = record.rec_headers.get_header("WARC-Date", "")
                length = record.rec_headers.get_header("Content-Length", "0")

                doc = {
                    "text"   : text,
                    "url"    : url,
                    "date"   : date,
                    "length" : int(length) if length.isdigit() else 0,
                    "source" : "common_crawl",
                }

                out_f.write(json.dumps(doc, ensure_ascii=False) + "\n")
                stats["extracted"] += 1

            except Exception:
                stats["skipped_encoding"] += 1
                continue

    return stats


def extract_all() -> list[Path]:
    """Saari downloaded WET files ko extract karo."""
    print("\n" + "=" * 60)
    print("  STEP 2: WET File Text Extractor")
    print("=" * 60)

    wet_files = sorted(RAW_DIR.glob("*.gz"))
    if not wet_files:
        print("[ERROR] No WET files found. Run 01_downloader.py first!")
        return []

    print(f"  Found {len(wet_files)} WET files to extract")
    output_paths = []
    total_stats  = {"total": 0, "extracted": 0, "skipped_empty": 0, "skipped_encoding": 0}

    for wet_path in tqdm(wet_files, desc="Extracting WET files"):
        out_path = EXTRACTED_DIR / (wet_path.stem.replace(".warc.wet", "") + "_extracted.jsonl")
        print(f"\n  Processing: {wet_path.name}")

        stats = extract_wet_file(wet_path, out_path)

        for k in total_stats:
            total_stats[k] += stats[k]

        print(f"    Records   : {stats['total']:,}")
        print(f"    Extracted : {stats['extracted']:,}")
        print(f"    Skipped   : {stats['skipped_empty'] + stats['skipped_encoding']:,}")
        output_paths.append(out_path)

    print(f"\n[Extractor] Done!")
    print(f"  Total records   : {total_stats['total']:,}")
    print(f"  Total extracted : {total_stats['extracted']:,}")
    print(f"  Saved to        : {EXTRACTED_DIR}")
    return output_paths


if __name__ == "__main__":
    extract_all()
