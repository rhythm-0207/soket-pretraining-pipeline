"""
STEP 1 — Common Crawl WET File Downloader
==========================================
Common Crawl kya hai?
- World's largest open web crawl dataset
- Petabytes of web data (100TB+ per monthly dump)
- Used by: LLaMA, Falcon, GPT, PaLM, Mistral — every frontier model

WET files kya hote hain?
- WARC = raw HTML (heavy)
- WET  = extracted plain text only (lighter, perfect for LLM training)

Is script mein:
- CC ke latest dump se WET paths download karte hain
- Phir actual WET files download karte hain
- Streaming mein read karte hain (RAM efficient — 100TB bhi handle hoga)
"""

import os
import gzip
import requests
from pathlib import Path
from tqdm import tqdm
import sys

sys.path.append(str(Path(__file__).parent.parent))
from configs.config import (
    BASE_CC_URL, WET_PATHS_URL, NUM_WET_FILES, OUTPUT_DIR
)

RAW_DIR = Path(OUTPUT_DIR) / "raw_wet"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def get_wet_paths(n: int = NUM_WET_FILES) -> list[str]:
    """
    Common Crawl ke server se WET file paths ki list download karo.
    Full scale pe: ~90,000 paths = entire 100TB dump
    Hum sirf pehle N paths lenge demo ke liye.
    """
    print(f"\n[Downloader] Fetching WET paths list from Common Crawl...")
    print(f"  URL: {WET_PATHS_URL}")

    response = requests.get(WET_PATHS_URL, stream=True, timeout=60)
    response.raise_for_status()

    # File gzip compressed hai, decompress karo
    paths = []
    content = gzip.decompress(response.content).decode("utf-8")
    for line in content.strip().split("\n"):
        line = line.strip()
        if line:
            paths.append(line)
        if len(paths) >= n:
            break

    print(f"  Found {len(paths)} WET paths (using first {n} for demo)")
    print(f"  Full dump has ~90,000 files = ~100TB of text data")
    return paths


def download_wet_file(path: str, idx: int) -> Path | None:
    """
    Ek WET file download karo Common Crawl se.
    WET files ~200-300 MB each hoti hain compressed.
    """
    url = f"{BASE_CC_URL}/{path}"
    filename = RAW_DIR / f"wet_{idx:04d}.warc.wet.gz"

    if filename.exists():
        print(f"  [Skip] {filename.name} already exists")
        return filename

    print(f"\n[Downloader] Downloading WET file {idx+1}/{NUM_WET_FILES}")
    print(f"  URL: {url}")

    try:
        response = requests.get(url, stream=True, timeout=120)
        response.raise_for_status()

        total = int(response.headers.get("content-length", 0))
        with open(filename, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True,
            desc=f"  wet_{idx:04d}.warc.wet.gz"
        ) as bar:
            for chunk in response.iter_content(chunk_size=1024 * 1024):  # 1MB chunks
                f.write(chunk)
                bar.update(len(chunk))

        print(f"  Saved: {filename} ({filename.stat().st_size / 1e6:.1f} MB)")
        return filename

    except Exception as e:
        print(f"  [ERROR] Failed to download {path}: {e}")
        return None


def download_all() -> list[Path]:
    """Main function — sab WET files download karo."""
    print("=" * 60)
    print("  STEP 1: Common Crawl WET File Downloader")
    print("=" * 60)
    print(f"  Dump     : {WET_PATHS_URL.split('/')[4]}")
    print(f"  Files    : {NUM_WET_FILES} (demo) — scale to 90,000 for 100TB")
    print(f"  Save dir : {RAW_DIR}")

    wet_paths = get_wet_paths(NUM_WET_FILES)
    downloaded = []

    for i, path in enumerate(wet_paths):
        f = download_wet_file(path, i)
        if f:
            downloaded.append(f)

    print(f"\n[Downloader] Done! Downloaded {len(downloaded)} WET files.")
    print(f"  Location: {RAW_DIR}")
    return downloaded


if __name__ == "__main__":
    download_all()
