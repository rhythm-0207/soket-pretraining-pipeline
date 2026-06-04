"""
STEP 9 — Dataset Versioning, Provenance & Metadata Management
==============================================================
JD explicitly mentions:
"Maintain dataset metadata, provenance records, versioning,
and reproducible curation workflows across iterative releases."

Why this matters for frontier model training:
- You need to REPRODUCE any dataset version exactly
- If model performance drops, you need to trace WHICH data caused it
- Regulators (EU AI Act) require data provenance documentation
- Team needs to know what changed between v1.0 and v1.1

This module:
1. Tracks every pipeline run with a unique run ID
2. Records metadata for every dataset version
3. Maintains a changelog of what changed between versions
4. Generates reproducibility checksums (SHA256 of outputs)
5. Creates a full lineage graph: source → pipeline → output
"""

import json
import hashlib
import uuid
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict
import sys

sys.path.append(str(Path(__file__).parent.parent))
from configs.config import (
    OUTPUT_DIR, NUM_WET_FILES, COMMON_CRAWL_DUMP,
    MINHASH_THRESHOLD, MINHASH_PERMS, MIN_WORDS,
    MAX_WORDS, TARGET_LANGUAGES, LANG_CONFIDENCE
)

PROVENANCE_DIR = Path(OUTPUT_DIR) / "provenance"
PROVENANCE_DIR.mkdir(parents=True, exist_ok=True)

# Dataset version — bump this when pipeline config changes significantly
DATASET_VERSION = "1.0.0"


def generate_run_id() -> str:
    """Unique ID for this pipeline run. Used to trace which run produced which data."""
    return str(uuid.uuid4())[:12].upper()


def compute_file_checksum(path: Path) -> str:
    """SHA256 checksum of a file. Used to verify data integrity."""
    if not path.exists():
        return "file_not_found"
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def count_jsonl_lines(path: Path) -> int:
    """Count documents in a JSONL file."""
    if not path.exists():
        return 0
    count = 0
    with open(path, encoding="utf-8") as f:
        for _ in f:
            count += 1
    return count


def count_parquet_rows(path: Path) -> int:
    """Count rows in a Parquet file."""
    try:
        import pyarrow.parquet as pq
        return pq.read_metadata(path).num_rows
    except Exception:
        return 0


def scan_output_directory() -> dict:
    """
    Scan all output directories and collect file statistics.
    Returns a structured inventory of all pipeline outputs.
    """
    output_root = Path(OUTPUT_DIR)
    inventory   = {}

    stage_dirs = {
        "01_raw_wet"         : output_root / "raw_wet",
        "02_extracted"       : output_root / "extracted",
        "03_filtered"        : output_root / "filtered",
        "03b_multilingual"   : output_root / "multilingual",
        "04_deduplicated"    : output_root / "deduplicated",
        "04b_semantic_dedup" : output_root / "semantic_deduped",
        "05_final_dataset"   : output_root / "final_dataset",
        "06_contamination"   : output_root / "contamination_free",
        "07_synthetic"       : output_root / "synthetic",
        "08_annotation"      : output_root / "annotation",
    }

    for stage, dir_path in stage_dirs.items():
        if not dir_path.exists():
            inventory[stage] = {"status": "not_run", "files": []}
            continue

        files_info = []
        for f in sorted(dir_path.rglob("*")):
            if f.is_file():
                size_mb = f.stat().st_size / 1e6
                info    = {
                    "path"     : str(f.relative_to(output_root)),
                    "size_mb"  : round(size_mb, 2),
                    "checksum" : compute_file_checksum(f),
                }
                # Count documents if JSONL
                if f.suffix == ".jsonl":
                    info["num_documents"] = count_jsonl_lines(f)
                elif f.suffix == ".parquet":
                    info["num_rows"] = count_parquet_rows(f)
                files_info.append(info)

        inventory[stage] = {
            "status"     : "completed" if files_info else "empty",
            "num_files"  : len(files_info),
            "total_mb"   : round(sum(f["size_mb"] for f in files_info), 2),
            "files"      : files_info,
        }

    return inventory


def build_pipeline_config_snapshot() -> dict:
    """
    Snapshot of all config parameters used in this run.
    Essential for reproducibility — if you change a parameter,
    the version should change too.
    """
    return {
        "pipeline_version"      : DATASET_VERSION,
        "common_crawl_dump"     : COMMON_CRAWL_DUMP,
        "num_wet_files"         : NUM_WET_FILES,
        "quality_filter": {
            "min_words"         : MIN_WORDS,
            "max_words"         : MAX_WORDS,
            "target_languages"  : TARGET_LANGUAGES,
            "lang_confidence"   : LANG_CONFIDENCE,
        },
        "deduplication": {
            "minhash_perms"     : MINHASH_PERMS,
            "minhash_threshold" : MINHASH_THRESHOLD,
        },
        "design_scale"          : "100TB+ (Common Crawl full dump)",
        "demo_scale"            : f"{NUM_WET_FILES} WET files",
    }


def build_lineage_graph() -> dict:
    """
    Data lineage graph: maps each output back to its source.
    Answers: "Where did this training data come from?"

    Production version: stored in a metadata database (e.g., PostgreSQL + MLflow)
    """
    return {
        "nodes": [
            {"id": "common_crawl",    "type": "source",   "label": "Common Crawl WET Files"},
            {"id": "extracted",       "type": "stage",    "label": "Text Extraction (warcio)"},
            {"id": "filtered",        "type": "stage",    "label": "Quality Filtering (C4/RefinedWeb)"},
            {"id": "multilingual",    "type": "stage",    "label": "Multilingual Routing (10 languages)"},
            {"id": "deduplicated",    "type": "stage",    "label": "MinHash LSH Deduplication"},
            {"id": "semantic_dedup",  "type": "stage",    "label": "FAISS Semantic Deduplication"},
            {"id": "contamination",   "type": "stage",    "label": "Benchmark Contamination Filter"},
            {"id": "synthetic",       "type": "source",   "label": "Synthetic Data (Claude API)"},
            {"id": "annotated",       "type": "stage",    "label": "Annotation + QA (Cohen's κ)"},
            {"id": "final_parquet",   "type": "output",   "label": "Final Parquet Shards (HuggingFace)"},
        ],
        "edges": [
            {"from": "common_crawl",   "to": "extracted",      "transform": "WARC stream parse"},
            {"from": "extracted",      "to": "filtered",       "transform": "Heuristic quality filters"},
            {"from": "filtered",       "to": "multilingual",   "transform": "langdetect + script validation"},
            {"from": "multilingual",   "to": "deduplicated",   "transform": "MinHash LSH (datasketch)"},
            {"from": "deduplicated",   "to": "semantic_dedup", "transform": "FAISS FlatIP cosine similarity"},
            {"from": "semantic_dedup", "to": "contamination",  "transform": "N-gram overlap + MinHash"},
            {"from": "synthetic",      "to": "annotated",      "transform": "Auto-annotation + IAA check"},
            {"from": "contamination",  "to": "final_parquet",  "transform": "Apache Parquet (snappy)"},
            {"from": "annotated",      "to": "final_parquet",  "transform": "Merge approved annotations"},
        ]
    }


def create_provenance_record(run_id: str) -> dict:
    """Create the full provenance record for this pipeline run."""
    print("\n  Scanning output directories...")
    inventory    = scan_output_directory()
    config_snap  = build_pipeline_config_snapshot()
    lineage      = build_lineage_graph()

    # Compute total documents across all stages
    total_docs_by_stage = {}
    for stage, info in inventory.items():
        doc_count = sum(
            f.get("num_documents", f.get("num_rows", 0))
            for f in info.get("files", [])
        )
        total_docs_by_stage[stage] = doc_count

    record = {
        "run_id"              : run_id,
        "dataset_version"     : DATASET_VERSION,
        "created_at"          : datetime.now(timezone.utc).replace(tzinfo=None).isoformat() + "Z",
        "created_by"          : "Rhythm | Bennett University | Soket AI Demo",
        "pipeline_config"     : config_snap,
        "document_counts"     : total_docs_by_stage,
        "lineage_graph"       : lineage,
        "output_inventory"    : inventory,
        "reproducibility_note": (
            "To reproduce: use identical config.py, same CC dump ID, "
            "and same random seeds. MinHash and langdetect are deterministic "
            "with fixed seeds."
        ),
    }
    return record


def track_provenance():
    """Main entry point — generate and save full provenance record."""
    print("\n" + "=" * 60)
    print("  STEP 9: Dataset Versioning & Provenance Tracking")
    print("=" * 60)
    print(f"  Dataset version : {DATASET_VERSION}")
    print("  Tracks: run ID, config snapshot, file checksums,")
    print("          document counts, lineage graph")

    run_id = generate_run_id()
    print(f"\n  Run ID          : {run_id}")

    record = create_provenance_record(run_id)

    # Save provenance record
    record_path = PROVENANCE_DIR / f"provenance_{run_id}.json"
    with open(record_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)

    # Also save as "latest" for easy access
    latest_path = PROVENANCE_DIR / "provenance_latest.json"
    with open(latest_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)

    # Save changelog entry
    changelog_path = PROVENANCE_DIR / "CHANGELOG.jsonl"
    changelog_entry = {
        "run_id"         : run_id,
        "version"        : DATASET_VERSION,
        "timestamp"      : record["created_at"],
        "wet_files_used" : NUM_WET_FILES,
        "cc_dump"        : COMMON_CRAWL_DUMP,
        "doc_counts"     : record["document_counts"],
        "change_summary" : "Initial pipeline run — full 9-stage curation",
    }
    with open(changelog_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(changelog_entry) + "\n")

    # Print summary
    print("\n" + "─" * 50)
    print("  PROVENANCE SUMMARY")
    print("─" * 50)
    print(f"  Run ID          : {run_id}")
    print(f"  Version         : {DATASET_VERSION}")
    print(f"  Stages tracked  : {len(record['output_inventory'])}")
    print(f"  Lineage nodes   : {len(record['lineage_graph']['nodes'])}")
    print(f"  Lineage edges   : {len(record['lineage_graph']['edges'])}")
    print(f"\n  Document counts by stage:")
    for stage, count in record["document_counts"].items():
        if count > 0:
            print(f"    {stage:<25}: {count:,}")
    print(f"\n  Provenance record : {record_path}")
    print(f"  Changelog         : {changelog_path}")
    print("\n  [Production] Provenance stored in PostgreSQL + MLflow")
    print("  for team-wide access and model training traceability")


if __name__ == "__main__":
    track_provenance()
