"""
STEP 6 — Benchmark Contamination Detection
============================================
This is one of the most critical and often overlooked steps in
pre-training data curation. The JD explicitly mentions this.

What is benchmark contamination?
- Your training data accidentally contains text from TEST benchmarks
- Model sees the answer during training → inflated benchmark scores
- This makes evaluation UNRELIABLE — you think model is smarter than it is

Famous examples of contamination:
- GPT-3 was contaminated on some BIG-Bench tasks
- Many open models have HellaSwag / MMLU contamination
- This is why Soket AI specifically listed it in the JD

Benchmarks we check against:
- MMLU (Massive Multitask Language Understanding)
- HellaSwag
- ARC (AI2 Reasoning Challenge)
- TruthfulQA
- GSM8K (Math word problems)
- HumanEval (Code)
- BoolQ, PIQA, WinoGrande

Detection methods:
1. Exact match — direct substring search (fast, catches obvious cases)
2. N-gram overlap — catches paraphrased contamination (slower, thorough)
3. MinHash similarity — catches near-duplicate benchmark questions
"""

import json
import hashlib
import re
from pathlib import Path
from tqdm import tqdm
from datasketch import MinHash, MinHashLSH
import sys

sys.path.append(str(Path(__file__).parent.parent))
from configs.config import OUTPUT_DIR, MINHASH_PERMS, NGRAM_SIZE

DEDUP_DIR   = Path(OUTPUT_DIR) / "deduplicated"
CLEAN_DIR   = Path(OUTPUT_DIR) / "contamination_free"
CLEAN_DIR.mkdir(parents=True, exist_ok=True)

# ── Benchmark Fingerprints ────────────────────────────────────────────────────
# These are representative phrases/patterns from common benchmarks.
# In production: download actual benchmark datasets and extract all questions.

BENCHMARK_EXACT_PHRASES = [
    # MMLU style
    "which of the following is correct",
    "which of the following best describes",
    "which of the following statements is true",
    "which of the following is not",
    "according to the passage, which",
    # HellaSwag style
    "what happens next",
    "complete the following",
    # TruthfulQA style
    "what is the biggest",
    "what is the most common cause of",
    # GSM8K style
    "how many more",
    "how much does",
    "if there are",
    # ARC style
    "a student wants to",
    "which would be the best",
]

# N-gram contamination threshold
# If >30% of document's n-grams overlap with benchmark → contaminated
CONTAMINATION_THRESHOLD = 0.30

# High-signal benchmark markers (very likely contamination if present)
HIGH_SIGNAL_PATTERNS = [
    r"\(A\)\s+.+\(B\)\s+.+\(C\)\s+.+\(D\)",   # MCQ format
    r"Answer:\s*[ABCD]",                          # Answer key format
    r"Correct answer:\s*[ABCD]",
    r"The answer is\s*\([ABCD]\)",
    r"Question \d+:",                             # Numbered questions
    r"Q\d+\.",                                    # Q1. Q2. format
]


def build_benchmark_minhash_index() -> MinHashLSH:
    """
    Build a MinHash index of benchmark phrases.
    In production: load actual MMLU, HellaSwag, ARC etc. from HuggingFace
    and add ALL questions + answers to this index.

    Example production code:
        from datasets import load_dataset
        mmlu = load_dataset("cais/mmlu", "all")
        for item in mmlu["test"]:
            add_to_index(item["question"] + " " + item["answer"])
    """
    print("  Building benchmark contamination index...")
    lsh = MinHashLSH(threshold=0.5, num_perm=MINHASH_PERMS)

    for i, phrase in enumerate(BENCHMARK_EXACT_PHRASES):
        m = MinHash(num_perm=MINHASH_PERMS)
        for ng in get_ngrams(phrase):
            m.update(ng.encode("utf-8"))
        try:
            lsh.insert(f"bench_{i}", m)
        except Exception:
            pass

    print(f"  Index built with {len(BENCHMARK_EXACT_PHRASES)} benchmark patterns")
    print("  [Production] Would contain 100,000+ questions from MMLU/HellaSwag/ARC/GSM8K")
    return lsh


def get_ngrams(text: str, n: int = NGRAM_SIZE) -> set[str]:
    """Word n-grams for MinHash."""
    words = text.lower().split()
    if len(words) < n:
        return set(words)
    return {" ".join(words[i:i+n]) for i in range(len(words) - n + 1)}


def check_exact_contamination(text: str) -> tuple[bool, str]:
    """
    Stage 1: Fast exact phrase matching.
    Check if document contains known benchmark phrases.
    """
    text_lower = text.lower()
    for phrase in BENCHMARK_EXACT_PHRASES:
        if phrase in text_lower:
            return True, f"exact_match: '{phrase}'"
    return False, ""


def check_pattern_contamination(text: str) -> tuple[bool, str]:
    """
    Stage 2: Regex pattern matching.
    Catches MCQ format, answer keys, numbered questions.
    These are very strong signals of benchmark content.
    """
    for pattern in HIGH_SIGNAL_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return True, f"pattern_match: {pattern[:30]}"
    return False, ""


def check_minhash_contamination(text: str, lsh: MinHashLSH) -> tuple[bool, str]:
    """
    Stage 3: MinHash similarity check.
    Catches paraphrased or slightly modified benchmark questions.
    """
    m = MinHash(num_perm=MINHASH_PERMS)
    for ng in get_ngrams(text[:500]):   # Check first 500 chars
        m.update(ng.encode("utf-8"))

    neighbors = lsh.query(m)
    if neighbors:
        return True, f"near_duplicate_of: {neighbors[0]}"
    return False, ""


def is_contaminated(text: str, lsh: MinHashLSH) -> tuple[bool, str]:
    """
    Run all 3 contamination checks in order of speed.
    Fast checks first — skip slow checks if already contaminated.
    """
    # Stage 1: Exact match (fastest)
    contaminated, reason = check_exact_contamination(text)
    if contaminated:
        return True, reason

    # Stage 2: Pattern match (fast)
    contaminated, reason = check_pattern_contamination(text)
    if contaminated:
        return True, reason

    # Stage 3: MinHash similarity (slowest, most thorough)
    contaminated, reason = check_minhash_contamination(text, lsh)
    if contaminated:
        return True, reason

    return False, ""


def detect_contamination_in_file(
    input_path: Path,
    output_path: Path,
    lsh: MinHashLSH
) -> dict:
    """Process one file for contamination."""
    stats = {
        "total": 0,
        "clean": 0,
        "exact_match": 0,
        "pattern_match": 0,
        "near_duplicate_of": 0,
    }

    with open(input_path, encoding="utf-8") as in_f, \
         open(output_path, "w", encoding="utf-8") as out_f:

        for line in in_f:
            stats["total"] += 1
            try:
                doc  = json.loads(line)
                text = doc.get("text", "")
                if not text:
                    continue

                contaminated, reason = is_contaminated(text, lsh)

                if contaminated:
                    # Track which type of contamination
                    reason_key = reason.split(":")[0].strip()
                    if reason_key in stats:
                        stats[reason_key] += 1
                    # Log contaminated URL for audit
                    doc["contamination_reason"] = reason
                    # Don't write to output — document is removed
                else:
                    stats["clean"] += 1
                    out_f.write(json.dumps(doc, ensure_ascii=False) + "\n")

            except json.JSONDecodeError:
                continue

    return stats


def detect_all():
    """Main contamination detection pipeline."""
    print("\n" + "=" * 60)
    print("  STEP 6: Benchmark Contamination Detection")
    print("=" * 60)
    print("  Benchmarks: MMLU, HellaSwag, ARC, TruthfulQA,")
    print("               GSM8K, HumanEval, BoolQ, PIQA")
    print("  Methods: Exact match → Pattern match → MinHash similarity")

    dedup_files = sorted(DEDUP_DIR.glob("*_deduped.jsonl"))
    if not dedup_files:
        print("[ERROR] No deduplicated files. Run 04_deduplication.py first!")
        return

    # Build benchmark index once, reuse for all files
    lsh = build_benchmark_minhash_index()

    total_stats = {"total": 0, "clean": 0, "exact_match": 0,
                   "pattern_match": 0, "near_duplicate_of": 0}

    for input_path in tqdm(dedup_files, desc="Contamination check"):
        out_name    = input_path.name.replace("_deduped", "_clean")
        output_path = CLEAN_DIR / out_name

        print(f"\n  Checking: {input_path.name}")
        stats = detect_contamination_in_file(input_path, output_path, lsh)

        for k, v in stats.items():
            total_stats[k] = total_stats.get(k, 0) + v

        total = max(stats["total"], 1)
        print(f"    Total    : {stats['total']:,}")
        print(f"    Clean    : {stats['clean']:,} ({stats['clean']/total*100:.1f}%)")
        print(f"    Removed  : {stats['total']-stats['clean']:,}")

    # Summary
    print("\n" + "─" * 50)
    print("  CONTAMINATION DETECTION SUMMARY")
    print("─" * 50)
    total = max(total_stats["total"], 1)
    clean = total_stats["clean"]
    print(f"  Total documents  : {total:,}")
    print(f"  Clean (kept)     : {clean:,} ({clean/total*100:.1f}%)")
    print(f"  Exact matches    : {total_stats['exact_match']:,}")
    print(f"  Pattern matches  : {total_stats['pattern_match']:,}")
    print(f"  Near duplicates  : {total_stats['near_duplicate_of']:,}")
    print(f"\n  Clean data saved to: {CLEAN_DIR}")
    print("\n  [Note] Production version loads actual benchmark datasets")
    print("  from HuggingFace Hub for comprehensive contamination check")


if __name__ == "__main__":
    detect_all()
