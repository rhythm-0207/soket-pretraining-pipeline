"""
STEP 4 — MinHash LSH Deduplication
=====================================
Web data mein bahut duplication hota hai:
- Same article multiple sites pe
- Boilerplate copy-paste content
- Near-duplicate pages with minor changes

Deduplication kyun zaroori hai LLM training ke liye?
- Duplicate data = model memorizes instead of learning
- Training tokens waste hote hain
- Benchmark contamination hoti hai (model test data dekh leta hai training mein)

LLaMA, Falcon, MPT — sabne MinHash LSH use kiya.

MinHash kaise kaam karta hai:
1. Document ko word n-grams (shingles) mein todho
2. Har n-gram ka hash compute karo
3. MinHash signature banao (128 random hash functions ka minimum)
4. LSH (Locality Sensitive Hashing) se similar signatures cluster karo
5. Ek cluster mein se sirf ek document rakho

100TB scale pe: Apache Spark pe distributed run hota hai.
Hum yahan single-machine multiprocessing use karenge demo ke liye.
Architecture same hai — sirf scale alag hai.
"""

import json
import hashlib
from pathlib import Path
from tqdm import tqdm
from datasketch import MinHash, MinHashLSH
import sys

sys.path.append(str(Path(__file__).parent.parent))
from configs.config import (
    OUTPUT_DIR, MINHASH_PERMS, MINHASH_THRESHOLD, NGRAM_SIZE, LOG_EVERY
)

FILTERED_DIR = Path(OUTPUT_DIR) / "filtered"
DEDUP_DIR    = Path(OUTPUT_DIR) / "deduplicated"
DEDUP_DIR.mkdir(parents=True, exist_ok=True)


def get_ngrams(text: str, n: int = NGRAM_SIZE) -> set[str]:
    """
    Text ko word n-grams mein convert karo.
    Yeh 'shingles' hote hain — MinHash ka input.

    Example (n=3):
    "the cat sat on mat"
    → {"the cat sat", "cat sat on", "sat on mat"}
    """
    words = text.lower().split()
    if len(words) < n:
        return set(words)  # Short text ke liye unigrams
    return {" ".join(words[i:i+n]) for i in range(len(words) - n + 1)}


def compute_minhash(text: str) -> MinHash:
    """
    Document ka MinHash signature compute karo.
    128 permutations = good balance of accuracy vs speed.
    Production mein 256 use karte hain.
    """
    m = MinHash(num_perm=MINHASH_PERMS)
    shingles = get_ngrams(text)
    for shingle in shingles:
        m.update(shingle.encode("utf-8"))
    return m


def exact_hash(text: str) -> str:
    """
    Exact duplicates ke liye simple MD5 hash.
    MinHash se pehle yeh run karo — faster aur 100% accurate for exact copies.
    """
    return hashlib.md5(text.strip().encode("utf-8")).hexdigest()


def deduplicate_files(input_files: list[Path]) -> dict:
    """
    Saare filtered files pe deduplication run karo.

    2-stage approach:
    1. Exact dedup (MD5 hash) — O(n) time
    2. Near-dedup (MinHash LSH) — O(n log n) approximately

    Production pe: Stage 2 Apache Spark pe run hota hai distributed.
    """
    print("\n  Building MinHash LSH index...")
    lsh = MinHashLSH(threshold=MINHASH_THRESHOLD, num_perm=MINHASH_PERMS)

    stats = {
        "total": 0,
        "exact_duplicates": 0,
        "near_duplicates": 0,
        "kept": 0,
    }

    exact_seen = set()   # MD5 hashes of seen documents
    doc_counter = 0      # Unique key for LSH index

    # Open all output files
    out_files = {}
    for inp in input_files:
        out_name = inp.name.replace("_filtered", "_deduped")
        out_files[inp] = open(DEDUP_DIR / out_name, "w", encoding="utf-8")

    try:
        for input_path in tqdm(input_files, desc="Deduplicating"):
            print(f"\n  Processing: {input_path.name}")

            with open(input_path, encoding="utf-8") as f:
                for line in f:
                    stats["total"] += 1

                    try:
                        doc  = json.loads(line)
                        text = doc.get("text", "")
                        if not text:
                            continue

                        # ── Stage 1: Exact Dedup ──────────────────────────
                        h = exact_hash(text)
                        if h in exact_seen:
                            stats["exact_duplicates"] += 1
                            continue
                        exact_seen.add(h)

                        # ── Stage 2: Near-Dedup (MinHash LSH) ────────────
                        mh  = compute_minhash(text)
                        key = f"doc_{doc_counter}"

                        neighbors = lsh.query(mh)
                        if neighbors:
                            # Near-duplicate found — skip this doc
                            stats["near_duplicates"] += 1
                            continue

                        # No duplicate found — add to index and keep
                        lsh.insert(key, mh)
                        doc_counter += 1
                        stats["kept"] += 1

                        # Write to output
                        out_files[input_path].write(
                            json.dumps(doc, ensure_ascii=False) + "\n"
                        )

                    except (json.JSONDecodeError, Exception):
                        continue

                    if stats["total"] % LOG_EVERY == 0:
                        kept_pct = stats["kept"] / stats["total"] * 100
                        print(f"    [{stats['total']:,} processed] "
                              f"Kept: {stats['kept']:,} ({kept_pct:.1f}%)")

    finally:
        for f in out_files.values():
            f.close()

    return stats


def deduplicate_all():
    """Main entry point."""
    print("\n" + "=" * 60)
    print("  STEP 4: MinHash LSH Deduplication")
    print("=" * 60)
    print(f"  MinHash perms    : {MINHASH_PERMS}")
    print(f"  LSH threshold    : {MINHASH_THRESHOLD} (Jaccard similarity)")
    print(f"  N-gram size      : {NGRAM_SIZE}")
    print(f"  Stage 1          : Exact dedup (MD5)")
    print(f"  Stage 2          : Near-dedup (MinHash LSH)")
    print(f"  Production scale : Apache Spark distributed mode")

    filtered_files = sorted(FILTERED_DIR.glob("*_filtered.jsonl"))
    if not filtered_files:
        print("[ERROR] No filtered files found. Run 03_quality_filter.py first!")
        return

    print(f"\n  Found {len(filtered_files)} files to deduplicate")
    stats = deduplicate_files(filtered_files)

    total = max(stats["total"], 1)
    print("\n" + "─" * 50)
    print("  DEDUPLICATION SUMMARY")
    print("─" * 50)
    print(f"  Total documents     : {stats['total']:,}")
    print(f"  Exact duplicates    : {stats['exact_duplicates']:,} "
          f"({stats['exact_duplicates']/total*100:.1f}%)")
    print(f"  Near duplicates     : {stats['near_duplicates']:,} "
          f"({stats['near_duplicates']/total*100:.1f}%)")
    print(f"  Kept (unique)       : {stats['kept']:,} "
          f"({stats['kept']/total*100:.1f}%)")
    print(f"\n  Clean data saved to : {DEDUP_DIR}")


if __name__ == "__main__":
    deduplicate_all()
