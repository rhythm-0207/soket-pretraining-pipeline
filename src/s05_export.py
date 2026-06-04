"""
STEP 5 — Export to Parquet Shards + Dataset Card
==================================================
Final step — clean data ko training-ready format mein export karo.

Kyun Parquet?
- Columnar storage = fast reads for ML training
- Compressed = 3-5x smaller than JSONL
- Apache Arrow compatible = fast loading in PyTorch/JAX dataloaders
- HuggingFace Datasets directly Parquet read karta hai
- 100TB data = thousands of Parquet shards (distributed training ke liye)

HuggingFace Hub pe upload karne ke baad:
    from datasets import load_dataset
    ds = load_dataset("your_username/soket-pretraining-data")

Yahi format Soket AI, TII (Falcon), Meta (LLaMA) use karte hain.
"""

import json
import math
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm
import sys

sys.path.append(str(Path(__file__).parent.parent))
from configs.config import OUTPUT_DIR, SHARD_SIZE

DEDUP_DIR  = Path(OUTPUT_DIR) / "deduplicated"
EXPORT_DIR = Path(OUTPUT_DIR) / "final_dataset"
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

# Parquet schema — consistent across all shards
SCHEMA = pa.schema([
    pa.field("text",   pa.string()),
    pa.field("url",    pa.string()),
    pa.field("date",   pa.string()),
    pa.field("length", pa.int64()),
    pa.field("source", pa.string()),
    pa.field("word_count", pa.int32()),
    pa.field("shard_id",   pa.int32()),
])


def compute_stats(text: str) -> dict:
    """Per-document statistics add karo (useful for downstream filtering)."""
    words = text.split()
    return {
        "word_count": len(words),
    }


def export_to_parquet(input_files: list[Path]) -> dict:
    """
    Deduplicated JSONL files ko Parquet shards mein export karo.
    SHARD_SIZE documents per file — distributed training ke liye convenient.
    """
    print("\n  Reading deduplicated documents...")

    all_docs   = []
    total_read = 0

    for input_path in tqdm(input_files, desc="Reading files"):
        with open(input_path, encoding="utf-8") as f:
            for line in f:
                try:
                    doc = json.loads(line)
                    text = doc.get("text", "")
                    if not text:
                        continue
                    doc.update(compute_stats(text))
                    all_docs.append(doc)
                    total_read += 1
                except json.JSONDecodeError:
                    continue

    print(f"  Total documents to export: {total_read:,}")

    if not all_docs:
        print("[ERROR] No documents to export!")
        return {}

    # Split into shards
    num_shards = math.ceil(len(all_docs) / SHARD_SIZE)
    print(f"  Splitting into {num_shards} shards ({SHARD_SIZE:,} docs each)")

    shard_paths = []
    for shard_idx in tqdm(range(num_shards), desc="Writing Parquet shards"):
        start = shard_idx * SHARD_SIZE
        end   = min(start + SHARD_SIZE, len(all_docs))
        shard = all_docs[start:end]

        # Add shard_id to each doc
        for doc in shard:
            doc["shard_id"] = shard_idx

        # Convert to PyArrow table
        df    = pd.DataFrame(shard)

        # Ensure all schema columns exist
        for col in ["text", "url", "date", "length", "source", "word_count", "shard_id"]:
            if col not in df.columns:
                df[col] = None

        df = df[["text", "url", "date", "length", "source", "word_count", "shard_id"]]
        table = pa.Table.from_pandas(df, schema=SCHEMA, preserve_index=False)

        shard_path = EXPORT_DIR / f"shard_{shard_idx:05d}.parquet"
        pq.write_table(table, shard_path, compression="snappy")
        shard_paths.append(shard_path)

    # ── Dataset Statistics ────────────────────────────────────────────────────
    df_all = pd.DataFrame(all_docs)
    stats  = {
        "total_documents"    : len(all_docs),
        "total_shards"       : num_shards,
        "shard_size"         : SHARD_SIZE,
        "total_words"        : int(df_all["word_count"].sum()),
        "avg_words_per_doc"  : round(df_all["word_count"].mean(), 1),
        "median_words"       : round(df_all["word_count"].median(), 1),
        "total_size_mb"      : round(sum(p.stat().st_size for p in shard_paths) / 1e6, 2),
        "sources"            : df_all["source"].value_counts().to_dict(),
        "pipeline_version"   : "1.0.0",
        "created_at"         : datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
        "designed_for_scale" : "100TB+ (Common Crawl full dump)",
        "demo_scale"         : f"{num_shards} shards from {NUM_WET_DEMO} WET files",
    }

    return stats, shard_paths


def write_dataset_card(stats: dict):
    """HuggingFace style dataset card (README.md) likhna."""
    card = f"""---
language:
- en
license: cc0-1.0
task_categories:
- text-generation
pretty_name: Soket Pre-Training Dataset (Demo)
size_categories:
- 10K<n<100K
---

# Pre-Training Web Corpus — Common Crawl Pipeline

**Author:** Rhythm | Bennett University, 2026  
**Built for:** Soket AI — AI Data Curator Role  
**Pipeline version:** {stats['pipeline_version']}  
**Created:** {stats['created_at']}

---

## Dataset Summary

A clean, deduplicated English web corpus extracted from Common Crawl,
processed through a production-grade pre-training data pipeline.

This demo processes **{stats['total_documents']:,} documents** from
**{stats['total_shards']} Parquet shards**.

The same pipeline architecture scales to **100TB+** (full Common Crawl dump)
with Apache Spark for distributed processing.

---

## Pipeline Stages

| Stage | Method | Purpose |
|---|---|---|
| Acquisition | Common Crawl WET files | 100TB+ web text |
| Extraction | warcio WARC iterator | Stream parse, encoding fix |
| Language filter | langdetect | Keep target language only |
| Length filter | Word/line count heuristics | Remove stubs & dumps |
| Content filter | Symbol/digit/bullet ratios | Remove spam & junk |
| Exact dedup | MD5 hashing | Remove exact copies |
| Near dedup | MinHash LSH (datasketch) | Remove near-duplicates |
| Export | Apache Parquet (snappy) | Training-ready shards |

---

## Statistics

| Metric | Value |
|---|---|
| Total documents | {stats['total_documents']:,} |
| Total words | {stats['total_words']:,} |
| Avg words/doc | {stats['avg_words_per_doc']} |
| Median words/doc | {stats['median_words']} |
| Total shards | {stats['total_shards']} |
| Dataset size | {stats['total_size_mb']} MB (demo) |
| Designed scale | {stats['designed_for_scale']} |

---

## Usage

```python
from datasets import load_dataset

ds = load_dataset("your_username/soket-pretraining-demo", split="train")
print(ds[0]["text"][:500])
```

---

## Inspired By

- C4 (Raffel et al., 2020)
- The Pile (Gao et al., 2021)
- RefinedWeb / Falcon (Penedo et al., 2023)
- DCLM (Li et al., 2024)
- LLaMA pre-training data pipeline (Touvron et al., 2023)
"""
    card_path = EXPORT_DIR / "README.md"
    card_path.write_text(card, encoding="utf-8")
    print(f"  Dataset card saved: {card_path}")


NUM_WET_DEMO = 2  # from config, for card


def export_all():
    """Main export function."""
    print("\n" + "=" * 60)
    print("  STEP 5: Export to Parquet + Dataset Card")
    print("=" * 60)
    print(f"  Shard size : {SHARD_SIZE:,} documents")
    print(f"  Format     : Apache Parquet (snappy compressed)")
    print(f"  Compatible : HuggingFace Datasets, PyTorch DataLoader")

    dedup_files = sorted(DEDUP_DIR.glob("*_deduped.jsonl"))
    if not dedup_files:
        print("[ERROR] No deduplicated files found. Run 04_deduplication.py first!")
        return

    print(f"  Found {len(dedup_files)} deduplicated files\n")
    stats, shard_paths = export_to_parquet(dedup_files)

    write_dataset_card(stats)

    # Save stats JSON
    import json as _json
    stats_path = EXPORT_DIR / "pipeline_stats.json"
    with open(stats_path, "w") as f:
        _json.dump(stats, f, indent=2)

    print("\n" + "─" * 50)
    print("  EXPORT SUMMARY")
    print("─" * 50)
    print(f"  Documents exported : {stats['total_documents']:,}")
    print(f"  Total words        : {stats['total_words']:,}")
    print(f"  Avg words/doc      : {stats['avg_words_per_doc']}")
    print(f"  Parquet shards     : {stats['total_shards']}")
    print(f"  Dataset size       : {stats['total_size_mb']} MB")
    print(f"  Saved to           : {EXPORT_DIR}")
    print(f"\n  Upload to HuggingFace Hub:")
    print(f"    huggingface-cli upload your_username/soket-pretraining-demo {EXPORT_DIR}")
    print("\n  Pipeline Complete! ✓")


if __name__ == "__main__":
    export_all()
